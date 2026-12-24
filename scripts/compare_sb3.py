"""Train CartPole on several seeds here and with Stable-Baselines3, and compare what is learned.

    uv pip install --no-deps --target <folder> stable-baselines3 pandas python-dateutil six
    PYTHONPATH=<folder> uv run --no-sync scripts/compare_sb3.py

The library goes in its own folder without its dependencies, so that both use the same PyTorch.

Both use the settings of the `cartpole` preset, the same number of steps, and 100 whole episodes
with the most likely actions at each point of comparison. The number of seeds can follow, or is 5.
"""

import importlib
import statistics
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from worldlearner.runs.presets import PRESETS

EPISODES, POINTS = 100, 5
CONFIG = PRESETS["cartpole"]
EVERY = CONFIG["steps"] // POINTS


def ours(seed: int) -> list[float]:
    import torch

    from worldlearner.runs import launch

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as root:
        run = launch.new(Path(root), "cartpole", CONFIG | {"checkpoint_every": EVERY}, seed)
        launch.train(run)
        return [
            statistics.fmean(launch.evaluate(run, c, episodes=EPISODES)["returns"]["agent"])
            for c in run.checkpoints()[1:]
        ]


def falling(start: float) -> Callable[[float], float]:
    def value(left: float) -> float:
        return start * left

    return value


def theirs(seed: int) -> list[float]:
    with tempfile.TemporaryDirectory() as folder:
        return _theirs(seed, folder)


def _theirs(seed: int, folder: str) -> list[float]:
    import torch

    # Not a dependency of this project, so it is looked up only here.
    sb3: Any = importlib.import_module("stable_baselines3")
    make_vec: Any = importlib.import_module("stable_baselines3.common.env_util").make_vec_env
    callbacks: Any = importlib.import_module("stable_baselines3.common.callbacks")
    torch.set_num_threads(1)
    ppo, place = CONFIG["ppo"], CONFIG["environment"]
    name, worlds = place["settings"]["id"], place["worlds"]
    check = callbacks.EvalCallback(
        make_vec(name, 1, seed=1000 + seed),
        n_eval_episodes=EPISODES,
        eval_freq=EVERY // worlds,
        log_path=folder,  # without one it does not keep the results
        verbose=0,
    )
    model = sb3.PPO(
        "MlpPolicy",
        make_vec(name, worlds, seed=seed),
        n_steps=ppo["ticks"],
        batch_size=ppo["ticks"] * worlds // ppo["batches"],
        n_epochs=ppo["epochs"],
        gamma=ppo["discount"],
        gae_lambda=ppo["smoothing"],
        learning_rate=falling(ppo["rate"]),
        clip_range=falling(ppo["clip"]),
        ent_coef=0.0,
        seed=seed,
        device="cpu",
    )
    model.learn(CONFIG["steps"], callback=check)
    if len(check.evaluations_results) != POINTS:
        raise RuntimeError(f"expected {POINTS} evaluations, got {len(check.evaluations_results)}")
    return [statistics.fmean(map(float, row)) for row in check.evaluations_results]


def main() -> int:
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
    # Fresh processes, because Windows has no other kind.
    with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as pool:
        results = {
            name: list(pool.map(work, seeds))
            for name, work in (("worldlearner", ours), ("stable-baselines3", theirs))
        }
    print(
        f"{'average return after':<22}" + "".join(f"{EVERY * (i + 1):>9,}" for i in range(POINTS))
    )
    for name, curves in results.items():
        for seed, curve in zip(seeds, curves, strict=True):
            print(f"{name + f' {seed}':<22}" + "".join(f"{value:>9.1f}" for value in curve))
        means = [statistics.fmean(column) for column in zip(*curves, strict=True)]
        print(f"{name + ' mean':<22}" + "".join(f"{value:>9.1f}" for value in means))
    return int(min(curve[-1] for curve in results["worldlearner"]) < 475)


if __name__ == "__main__":
    sys.exit(main())
