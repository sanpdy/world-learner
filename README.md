# WorldLearner

Train AI agents in simulated worlds, and watch them learn.

WorldLearner is a reinforcement learning framework in Python with its own desktop Studio. Start a training, drag along the timeline to see how the agent played at any point, change a setting, and branch off from there.

![The Studio: a two-legged robot walking to a flag in the middle, runs on the left, settings on the right and learning curves below](.github/studio.png)

> **Early development.** You can make your own 2D and 3D worlds today, and train agents that act alone, together or against each other. Larger societies come next.

## What it does

- **Make your own worlds.** Start from a small one that already trains: a jumping game, a walking robot, a fight, robot sumo, mini chess, a puzzle, a village or a map full of kingdoms. Edit its rules, and the Studio plays it again each time you save.
- **Try many things at once.** Type several values into a setting, and an experiment trains them all, ranks them and says whether the winner is certain.
- **Use your own 3D models.** Drop GLB files into the Studio and pick one for each creature or thing. People walk, robots move their limbs, and maps become landscapes with day and night. Your models stay on your computer.
- **Let an AI make it.** Connect the assistant you already use, describe a world or an experiment, and watch it appear in the Studio.
- **Watch learning happen.** Every checkpoint comes with a recorded episode you can play, pause and step through.
- **Step in.** Let a trained world run live, for as long as you like. Click on anyone to see who they are, whom they love and hate, the story of their life, and their family tree. See kingdoms rise and fall over time. Use powers on the map: raise land, call rain, start a war or a romance. Save the world, or just leave, and come back to the same families later.
- **Branch and compare.** Fork any checkpoint with new settings and see both learning curves side by side.
- **Measure fairly.** Evaluations use starting positions that were never used in training, the same ones for every checkpoint.
- **Let agents compete.** They learn by playing themselves and earlier versions of themselves. Then play any two against each other, or rate every checkpoint like chess players.
- **Lose nothing.** Each run keeps its settings, seed and checkpoints. Training continues when the Studio closes, and can be resumed after a crash.
- **Use it your way.** Windows and Linux, CPU or NVIDIA GPU, Studio or command line.

## Get started

You need [Git](https://git-scm.com), [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org) 22.12 or newer. uv installs Python for you.

```sh
git clone https://github.com/sanpdy/world-learner.git
cd world-learner
uv sync --extra cpu --extra physics --extra gym --extra studio
npm --prefix studio ci
npm --prefix studio run build
uv run wl studio
```

The Studio opens in your browser. Press **Start Run**, and the agent appears within seconds.

With an NVIDIA GPU, use `--extra cuda` instead of `--extra cpu`. CartPole is so small that it trains faster on the CPU.

## Make a world

```sh
uv run wl new my_world
uv run wl dev my_world
```

This makes a small game and opens it in the Studio. Everything about it is in one file, `my_world/world.py`: what the agent sees, what it can do, the rules and the rewards. Save a change and the game plays again within a second or so. If something is wrong, the Studio says what, and usually how to fix it.

Press **Start Run** to teach the agent.

There are eight worlds to start from. Choose one in the Studio, or with `wl new my_world --from walker`:

| Template | What it is |
| --- | --- |
| `runner` | 2D: one agent collects gems on ledges and avoids falling rocks |
| `walker` | 3D with real physics: a robot learns to walk to flags, on 2, 4, 6 or 8 legs |
| `duel` | 2D, one against one: two fighters strike, guard, throw and learn from each other |
| `sumo` | 3D with real physics, one against one: robots push each other out of a ring |
| `minichess` | Turn by turn: chess on a small board, learned by playing against itself |
| `crates` | A puzzle: push every crate onto a mark, in thousands of different levels |
| `village` | A society: farmers and woodcutters trade to survive, have children and grow old |
| `realm` | A living map in pixels. People are born strong, clever or fierce, learn trades, build and study. Rulers learn when to make war, peace and alliances. You send rain, meteors or new settlers |

On a strong NVIDIA GPU (measured on an RTX 5090), each trains in under four minutes. Without a GPU, the runner takes about a minute and the village about five on a fast processor, but the others can take an hour or more. You can watch, stop and continue at any time.

## Let an AI make it

WorldLearner is also a tool server ([MCP](https://modelcontextprotocol.io)) for AI assistants such as Claude Code or Codex. An assistant can make a world from your description, check, test and look at it, train agents and run experiments. In the Studio, choose **World → Use an AI assistant**, copy the line for your assistant and paste it into a terminal once. Then ask, for example:

> Make a world where three foxes hunt ten rabbits in tall grass. Rabbits hear foxes from far away, but see badly.

WorldLearner itself needs no account or key and contacts no AI service. The assistant can change your worlds, and running a world runs its code. Whatever it overwrites is kept in `runs/.before`.

## Command line

Everything in the Studio also works from a terminal:

| Command | What it does |
| --- | --- |
| `uv run wl new my_world` | Make a new world |
| `uv run wl check my_world` | Look for mistakes in it |
| `uv run wl test my_world` | Play it without training, to see whether its rules work |
| `uv run wl look my_world` | Describe an episode in words |
| `uv run wl guide` | Read how to make a world, on one page. Good for coding agents too |
| `uv run wl train my_world` | Train a new run, also with `cartpole` |
| `uv run wl try my_world --vary ppo.rate=0.001,0.0003 --seeds 2` | Train with every combination of some values, and rank them |
| `uv run wl tried last` | Show what the newest experiment found |
| `uv run wl runs` | List your runs |
| `uv run wl evaluate last` | Measure the newest run, next to an agent that acts at random |
| `uv run wl evaluate last --against expert` | Play matches against one of the world's own players, or `random`, or any other run |
| `uv run wl rate last` | Rate every checkpoint by letting them play each other |
| `uv run wl fork last --set ppo.rate=0.0005` | Branch off with a changed setting |
| `uv run wl resume last` | Continue a run that was stopped |
| `uv run wl doctor` | Show what your computer can do |

Add `--help` to any command for its options.

## Connect a Godot game

Agents can also learn in a game made with [Godot](https://godotengine.org), and see it through a camera. The game does not change. One script beside it says what the agent sees, can do and earns.

`examples/rover` is a complete example: a rover finds a lamp in a walled yard, and learns it in about a minute. Tested with Godot 4.8 on Windows with an NVIDIA GPU. Set the environment variable `GODOT` to the Godot program, then:

```sh
cd examples
uv run wl train rover
```

Many copies of a game run at once, but far fewer than of a world made here: a few thousand steps per second instead of hundreds of thousands. A world of your own is the better start, unless the game already exists. The Studio shows games in 3D only.

## Where things are

| Folder | Contents |
| --- | --- |
| `src/worldlearner/core` | What a world must provide, and the checks for it |
| `src/worldlearner/kit` | Building blocks and templates for new worlds |
| `src/worldlearner/learn` | The learning algorithm (PPO) |
| `src/worldlearner/runs` | Runs, checkpoints and evaluations |
| `src/worldlearner/scene` | What a world shows, and replays |
| `src/worldlearner/adapters` | Worlds from elsewhere: Gymnasium and Godot |
| `src/worldlearner/assist` | The tools for AI assistants |
| `examples` | A Godot game with an agent in it |
| `src/worldlearner/server` | The local server behind the Studio |
| `studio` | The Studio's interface and Windows app |

## Contributing

Run `uv run scripts/check.py` before you open a pull request. It checks formatting, types and tests.

## License

[Apache 2.0](LICENSE)
