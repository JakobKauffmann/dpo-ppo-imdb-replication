"""Draw the reward-KL frontier and write the results table.

  python -m prefopt.plot --run runs/local --out results/local_gpt2
"""

import argparse
import json
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = {  # label, color, marker. Shape repeats the identity that color carries.
    "dpo": ("DPO", "#257de0", "o"),
    "ppo": ("PPO, learned reward", "#f47230", "s"),
    "ppo_gt": ("PPO-GT, true reward", "#00b894", "^"),
    "unlikelihood": ("Unlikelihood", "#f2a600", "D"),
    "preferred_ft": ("Preferred-FT", "#ee7fac", "v"),
}


def load(run):
    results = Path(run) / "results"
    rows = [json.loads(line) for f in sorted(results.glob("*.jsonl"))
            if f.with_suffix(".done").exists() for line in f.read_text().splitlines()]
    base = results / "base.json"
    return rows, json.loads(base.read_text()) if base.exists() else None


def unfinished(run):
    """Sweep settings in the run's config that have no completed result."""
    path = Path(run) / "config.yaml"
    if not path.exists():
        return []
    cfg = yaml.safe_load(path.read_text())
    tags = [f"{m}_{v}" for m in STYLE if m in cfg for v in cfg[m]["sweep"]]
    return [t for t in tags if not (Path(run) / "results" / f"{t}.done").exists()]


def final_rows(rows):
    last = {}
    for r in rows:
        key = (r["method"], r["value"])
        if key not in last or r["step"] > last[key]["step"]:
            last[key] = r
    return list(last.values())


def reward_at_kl(rows, budgets):
    """Best mean reward each method reaches at or below a KL budget, over all evals."""
    out = {}
    for m in STYLE:
        mine = [r for r in rows if r["method"] == m]
        if mine:
            out[m] = [max((r["reward"] for r in mine if r["kl"] <= b), default=None) for b in budgets]
    return out


def draw(rows, base, path, title, max_kl=None):
    """max_kl crops the KL axis. The figure says how many evaluations that leaves out."""
    cut = [r for r in rows if max_kl and r["kl"] > max_kl]
    rows = [r for r in rows if r not in cut]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    for m, (label, color, marker) in STYLE.items():
        mine = [r for r in rows if r["method"] == m]
        if not mine:
            continue
        ax.errorbar([r["kl"] for r in mine], [r["reward"] for r in mine],
                    yerr=[1.96 * r["reward_se"] for r in mine], fmt=marker, color=color, ms=6,
                    mec="white", mew=0.8, elinewidth=0.7, ecolor=color + "66", label=label, zorder=3)
    if base:
        b = base["best_of_n"]
        ax.plot([r["kl"] for r in b], [r["reward"] for r in b], "--", color="#666666", lw=1.5,
                label="Best of n, learned reward", zorder=2)
        ax.plot(0, base["sft"]["reward"], "*", color="#191919", ms=11, label="SFT reference", zorder=4)
    ax.set_xlabel("KL(policy || SFT reference), nats per sequence", color="#666666")
    ax.set_ylabel("Mean true reward, p(positive)", color="#666666")
    ax.set_title(title, loc="left", fontsize=11, color="#191919")
    ax.set_xlim(left=-0.3, right=max_kl)
    if cut:
        counts = {STYLE[m][0]: sum(r["method"] == m for r in cut) for m in STYLE}
        ax.text(0.99, 0.02, f"Not shown, KL above {max_kl:g}: " + ", ".join(f"{k} ({n})" for k, n in counts.items() if n),
                transform=ax.transAxes, ha="right", fontsize=7, color="#666666")
    ax.grid(color="#e8e8e8", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5), labelcolor="#191919")
    fig.savefig(path, bbox_inches="tight")


def table(rows, base):
    lines = ["| Method | Setting | Steps | Reward (95% CI) | KL |", "|---|---|---:|---:|---:|"]
    if base:
        s = base["sft"]
        lines.append(f"| SFT reference | | | {s['reward']:.3f} ± {1.96 * s['reward_se']:.3f} | 0 |")
    names = {"dpo": "β", "ppo": "target KL", "ppo_gt": "target KL", "unlikelihood": "α", "preferred_ft": "seed"}
    for r in sorted(final_rows(rows), key=lambda r: (list(STYLE).index(r["method"]), r["value"])):
        lines.append(f"| {STYLE[r['method']][0]} | {names[r['method']]} = {r['value']} | {r['step']} | "
                     f"{r['reward']:.3f} ± {1.96 * r['reward_se']:.3f} | {r['kl']:.2f} |")
    if base:
        for b in base["best_of_n"]:
            if b["n"] > 1:
                lines.append(f"| Best of n | n = {b['n']} | | {b['reward']:.3f} ± {1.96 * b['reward_se']:.3f} | "
                             f"≤ {b['kl']:.2f} |")
    budgets = [1, 2, 4, 8]
    lines += ["", "Best reward at or below a KL budget, over every evaluation of every run:", "",
              "| Method | " + " | ".join(f"KL ≤ {b}" for b in budgets) + " |", "|---|" + "---:|" * len(budgets)]
    for m, vals in reward_at_kl(rows, budgets).items():
        lines.append(f"| {STYLE[m][0]} | " + " | ".join("none" if v is None else f"{v:.3f}" for v in vals) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="IMDb sentiment: true reward against KL from the reference")
    ap.add_argument("--max-kl", type=float, help="crop the KL axis of the figure")
    a = ap.parse_args()
    rows, base = load(a.run)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    draw(rows, base, out / "frontier.png", a.title, a.max_kl)
    (out / "table.md").write_text(table(rows, base))
    (out / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(table(rows, base))
    if missing := unfinished(a.run):
        print("NOT FINISHED, missing above:", ", ".join(missing))


if __name__ == "__main__":
    main()
