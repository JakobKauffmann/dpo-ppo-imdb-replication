"""Every config must have the keys the command line reads."""

from pathlib import Path

import pytest
import yaml

PATHS = sorted((Path(__file__).parent.parent / "configs").glob("*.yaml"))
TOP = {"model", "reward_model", "completion", "eval_prompts", "eval_batch", "best_of_n", "sft", "prefs", "rm"}
OFFLINE = {"sweep", "lr", "batch", "steps", "warmup", "eval_every"}
PPO = {"sweep", "lr", "critic_lr", "rollout", "minibatch", "epochs", "steps", "warmup", "eval_every"}


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.stem)
def test_config(path):
    c = yaml.safe_load(path.read_text())
    assert TOP <= set(c)
    assert set(c["sft"]) == {"block", "limit", "batch", "lr", "epochs"}
    assert set(c["prefs"]) == {"prompts", "per_prompt", "batch"}
    assert set(c["rm"]) == {"lr", "batch", "epochs"}
    for name, keys in dict(dpo=OFFLINE, unlikelihood=OFFLINE, preferred_ft=OFFLINE, ppo=PPO, ppo_gt=PPO).items():
        if name in c:
            assert set(c[name]) - {"micro"} == keys
            if "micro" in c[name]:
                assert c[name]["minibatch"] % c[name]["micro"] == 0
            assert isinstance(c[name]["lr"], float)
    assert all(max(c["best_of_n"]) % n == 0 for n in c["best_of_n"])
    assert c["prefs"]["prompts"] <= 25000
