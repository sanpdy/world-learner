"""Complete settings that are known to work, by the name `wl train` takes."""

from typing import Any

PRESETS: dict[str, dict[str, Any]] = {
    # The PPO settings are the tuned ones for CartPole-v1 from RL Baselines3 Zoo.
    "cartpole": {
        "environment": {
            "name": "worldlearner.adapters.gymnasium:gym",
            "worlds": 8,
            "settings": {"id": "CartPole-v1"},
        },
        "steps": 100_000,
        "checkpoint_every": 20_000,
        "ppo": {
            "ticks": 32,
            "epochs": 20,
            "batches": 1,
            "rate": 1e-3,
            "discount": 0.98,
            "smoothing": 0.8,
            "clip": 0.2,
        },
    },
}
