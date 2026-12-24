# WorldLearner

Train AI agents in simulated worlds, and watch them learn.

WorldLearner is a reinforcement learning framework in Python with its own desktop Studio. Start a training, drag along the timeline to see how the agent played at any point, change a setting, and branch off from there.

![The Studio training an agent to balance a pole, with the simulation in the middle, settings on the right and learning curves below](.github/studio.png)

> **Early development.** The training engine and the Studio work, and CartPole is the first world. Tools for making your own worlds come next.

## What it does

- **Watch learning happen.** Every checkpoint comes with a recorded episode you can play, pause and step through.
- **Branch and compare.** Fork any checkpoint with new settings and see both learning curves side by side.
- **Measure fairly.** Evaluations use starting positions that were never used in training, the same ones for every checkpoint.
- **Lose nothing.** Each run keeps its settings, seed and checkpoints. Training continues when the Studio closes, and can be resumed after a crash.
- **Use it your way.** Windows and Linux, CPU or NVIDIA GPU, Studio or command line.

## Get started

You need [Git](https://git-scm.com), [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org) 22.12 or newer. uv installs Python for you.

```sh
git clone https://github.com/sanpdy/world-learner.git
cd world-learner
uv sync --extra cpu --extra gym --extra studio
npm --prefix studio ci
npm --prefix studio run build
uv run wl studio
```

The Studio opens in your browser. Press **Start Run**, and the agent appears within seconds.

With an NVIDIA GPU, use `--extra cuda` instead of `--extra cpu`. CartPole is so small that it trains faster on the CPU.

## Command line

Everything in the Studio also works from a terminal:

| Command | What it does |
| --- | --- |
| `uv run wl train cartpole` | Train a new run |
| `uv run wl runs` | List your runs |
| `uv run wl evaluate last` | Measure the newest run over 100 episodes |
| `uv run wl fork last --set ppo.rate=0.0005` | Branch off with a changed setting |
| `uv run wl resume last` | Continue a run that was stopped |
| `uv run wl doctor` | Show what your computer can do |

Add `--help` to any command for its options.

## Where things are

| Folder | Contents |
| --- | --- |
| `src/worldlearner/core` | What a world must provide, and the checks for it |
| `src/worldlearner/learn` | The learning algorithm (PPO) |
| `src/worldlearner/runs` | Runs, checkpoints and evaluations |
| `src/worldlearner/scene` | What a world shows, and replays |
| `src/worldlearner/adapters` | Worlds from other libraries, such as Gymnasium |
| `src/worldlearner/server` | The local server behind the Studio |
| `studio` | The Studio's interface and Windows app |

## Contributing

Run `uv run scripts/check.py` before you open a pull request. It checks formatting, types and tests.

## License

[Apache 2.0](LICENSE)
