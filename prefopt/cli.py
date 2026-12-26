"""Run the replication stage by stage. Finished stages and runs are skipped.

  python -m prefopt.cli all --config configs/local_gpt2.yaml --out runs/local
  python -m prefopt.cli dpo --config configs/a100_gpt2_large.yaml --out runs/large
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch loads

import torch
import yaml

from . import data, evaluate as ev, train
from .modeling import ScalarModel, disable_dropout, pick_device

STAGES = ["sft", "prefs", "rm", "base", "dpo", "ppo", "ppo_gt", "unlikelihood", "preferred_ft"]


class Run:
    def __init__(self, cfg, out):
        self.cfg, self.out, self.device = cfg, Path(out), pick_device()
        self.results = self.out / "results"
        self.results.mkdir(parents=True, exist_ok=True)
        (self.out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(cfg["model"])
        self.pad = self.tok.eos_token_id
        self._reward = self._tokens = self._ref = None

    # Loaded once, on first use.
    @property
    def reward(self):
        if self._reward is None:
            self._reward = data.SentimentReward(self.cfg["reward_model"], self.tok, self.device)
        return self._reward

    def tokens(self, split):
        if self._tokens is None or self._tokens[0] != split:
            texts = data.load_reviews(split)
            self._tokens = (split, self.tok(texts, truncation=True, max_length=1024)["input_ids"])
        return self._tokens[1]

    def eval_prompts(self):
        path = self.out / "eval_prompts.pt"
        if not path.exists():
            torch.save(data.make_prompts(self.tokens("test"), self.pad, self.cfg["eval_prompts"], seed=1), path)
        return torch.load(path)

    def lm(self, path):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
        return disable_dropout(model).to(self.device)

    def sft_model(self):
        return self.lm(self.out / "sft")

    @property
    def ref(self):
        if self._ref is None:
            self._ref = train.freeze(self.sft_model())
        return self._ref

    def scalar(self, path):
        from transformers import AutoModel
        body = AutoModel.from_pretrained(path, dtype=torch.float32)
        return disable_dropout(ScalarModel(body)).to(self.device)

    def prefs(self):
        return torch.load(self.out / "prefs.pt")

    # Stages.
    def sft(self):
        if (self.out / "sft" / "config.json").exists():
            return print("sft: done")
        c = self.cfg["sft"]
        blocks = data.sft_blocks(self.tokens("train"), c["block"], c["limit"])
        print(f"sft: {len(blocks)} blocks of {c['block']} tokens")
        model = train.train_sft(self.lm(self.cfg["model"]), blocks, c["lr"], c["batch"], c["epochs"])
        model.save_pretrained(self.out / "sft")

    def make_prefs(self):
        if (self.out / "prefs.pt").exists():
            return print("prefs: done")
        c = self.cfg["prefs"]
        prompts, mask = data.make_prompts(self.tokens("train"), self.pad, c["prompts"])
        prefs = train.build_preferences(self.ref, self.reward, prompts, mask, self.cfg["completion"],
                                        c["per_prompt"], c["batch"])
        torch.save(prefs, self.out / "prefs.pt")
        print(f"prefs: mean reward {prefs['scores'].mean():.3f}")

    def rm(self):
        if (self.out / "rm.pt").exists():
            return print("rm: done")
        c = self.cfg["rm"]
        rm, history = train.train_reward_model(self.scalar(self.cfg["model"]), self.prefs(),
                                               c["lr"], c["batch"], c["epochs"])
        torch.save(rm.state_dict(), self.out / "rm.pt")
        (self.results / "rm.json").write_text(json.dumps({"val_pair_accuracy": history}))

    def learned_rm(self):
        rm = self.scalar(self.cfg["model"])
        rm.load_state_dict(torch.load(self.out / "rm.pt", map_location=self.device))
        return train.freeze(rm)

    def base(self):
        """The SFT model itself, and best-of-n sampling ranked by the learned reward."""
        path = self.results / "base.json"
        if path.exists():
            return print("base: done")
        prompts, mask = self.eval_prompts()
        T, ns = self.cfg["completion"], self.cfg["best_of_n"]
        point, comps = ev.evaluate(self.ref, self.ref, self.reward, prompts, mask, T, self.cfg["eval_batch"])
        rm, M = self.learned_rm(), max(ns)
        gen, true, proxy = torch.Generator().manual_seed(99), [], []
        with torch.no_grad():
            for i in range(0, len(prompts), 16):
                p = prompts[i:i + 16].to(self.device).repeat_interleave(M, 0)
                m = mask[i:i + 16].to(self.device).repeat_interleave(M, 0)
                c = train.sample(self.ref, p, m, T, gen)
                true.append(self.reward(p, m, c).view(-1, M).cpu())
                proxy.append(rm.score(p, m, c).view(-1, M).cpu())
        true, proxy = torch.cat(true), torch.cat(proxy)
        bon = []
        for n in ns:
            r = ev.best_of_n(true, proxy, n)
            bon.append({"n": n, "reward": r.mean().item(), "reward_se": (r.std() / len(r) ** 0.5).item(),
                        "kl": ev.best_of_n_kl(n)})
        path.write_text(json.dumps({"sft": point, "best_of_n": bon}, indent=1))
        self.save_samples("sft", prompts, mask, comps)
        print("base:", point)

    def save_samples(self, tag, prompts, mask, comps, k=8):
        rows = self.reward.texts(prompts[:k], mask[:k], comps[:k])
        (self.results / f"{tag}.samples.json").write_text(json.dumps(rows, indent=1))

    def sweep(self, method):
        c = self.cfg[method]
        for value in c["sweep"]:
            self.one(method, value, c)

    def one(self, method, value, c):
        tag = f"{method}_{value}"
        path, done = self.results / f"{tag}.jsonl", self.results / f"{tag}.done"
        if done.exists():
            return print(f"{tag}: done")
        path.write_text("")  # an interrupted run starts over
        prompts, mask = self.eval_prompts()
        T, policy = self.cfg["completion"], self.sft_model()
        last = {}

        def on_eval(step, info):
            point, comps = ev.evaluate(policy, self.ref, self.reward, prompts, mask, T, self.cfg["eval_batch"])
            row = {"method": method, "value": value, "step": step, **point, **info}
            with path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            last["comps"] = comps
            print(f"{tag} step {step}: reward {point['reward']:.3f} +/- {point['reward_se']:.3f}, "
                  f"KL {point['kl']:.2f}", flush=True)

        common = dict(lr=c["lr"], steps=c["steps"], warmup=c["warmup"], eval_every=c["eval_every"], on_eval=on_eval)
        prefs = self.prefs()
        if method in ("ppo", "ppo_gt"):
            if method == "ppo":
                rm = self.learned_rm()
                score = rm.score
            else:
                score = self.reward
            train.train_ppo(policy, self.ref, self.scalar(self.out / "sft"), score, prefs["prompts"], prefs["mask"],
                            T, target_kl=value, critic_lr=c["critic_lr"], rollout=c["rollout"],
                            minibatch=c["minibatch"], epochs=c["epochs"], micro=c.get("micro"), **common)
        else:
            seed = value if method == "preferred_ft" else 0
            train.train_offline(policy, prefs, method, value, batch=c["batch"], seed=seed, **common)
        self.save_samples(tag, prompts, mask, last["comps"])
        if self.cfg.get("save_policies"):
            policy.save_pretrained(self.out / "policies" / tag)
        done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        del policy
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def stage(self, name):
        t = time.time()
        {"sft": self.sft, "prefs": self.make_prefs, "rm": self.rm, "base": self.base}.get(
            name, lambda: self.sweep(name))()
        print(f"[{name}] {(time.time() - t) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES + ["all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    run = Run(yaml.safe_load(Path(a.config).read_text()), a.out)
    for name in STAGES if a.stage == "all" else [a.stage]:
        if name in STAGES[:4] or name in run.cfg:
            run.stage(name)


if __name__ == "__main__":
    main()
