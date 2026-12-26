"""Training, forking and evaluating Runs."""

import dataclasses
import math
import secrets
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import ModuleDict

from worldlearner.core import (
    DenseEnv,
    Discrete,
    EnvSpec,
    build,
    complete,
    find,
    limits,
    make,
    seeds,
)
from worldlearner.learn import (
    PPO,
    ActorCritic,
    Opponents,
    Played,
    Player,
    PPOConfig,
    aimless,
    learned,
    make_policies,
    play,
    policies_by_group,
    scripted,
    seated,
    watch,
)
from worldlearner.scene import Recording, SceneSource, scene_of

from . import files
from .checkpoints import Checkpoint, Damaged
from .live import Live
from .record import Run, Status, create

SAMPLE = "sample"
"""In the name of a replay that was recorded during training."""


@dataclasses.dataclass(frozen=True)
class Environment:
    name: str
    """A world folder, or `package.module:function` marked with `@environment`."""
    worlds: int = 8
    settings: dict[str, Any] = dataclasses.field(default_factory=dict[str, Any])


@dataclasses.dataclass(frozen=True)
class Training:
    """Everything that decides what a Run learns, apart from its seed."""

    environment: Environment
    steps: int
    """How many decisions to learn from."""
    checkpoint_every: int
    ppo: PPOConfig = dataclasses.field(default_factory=PPOConfig)
    reward_weights: dict[str, float] = dataclasses.field(default_factory=dict[str, float])
    """How much each reward term counts while learning. Those not named count once."""
    opponents: Opponents = dataclasses.field(default_factory=Opponents)
    """Whom rivals meet while they learn, besides themselves."""
    device: str | None = None
    """Where to learn, such as "cuda". By default where the environment runs."""
    sample_ticks: int = 1000
    """The longest sample episode to record with each Checkpoint, or 0 for none."""

    def __post_init__(self) -> None:
        if min(self.steps, self.checkpoint_every, self.environment.worlds) < 1:
            raise ValueError("steps, checkpoint_every and environment.worlds must be at least 1")


def complete_settings(config: Mapping[str, Any], within: Path) -> dict[str, Any]:
    """The settings of a Run made from `config`, with every default filled in."""
    return dataclasses.asdict(_completed(config, within))


def new(
    root: Path, name: str, config: Mapping[str, Any], seed: int, within: Path | None = None
) -> Run:
    """Record a Run that is ready to train. Settings that do not fit are refused here.

    World folders are looked for in `within`, by default the current folder.
    """
    within = within or Path.cwd()
    training = _completed(config, within)
    _try_out(training, within)
    settings = dataclasses.asdict(training)
    source, code = _code(training, within)
    return create(root, name, settings, seed=seed, source=source, code=code)


def fork(
    run: Run,
    checkpoint: Checkpoint,
    name: str,
    config: Mapping[str, Any],
    seed: int,
    within: Path | None = None,
) -> Run:
    """Record a Run that continues with the policy of `checkpoint` under changed settings.

    The rules are those that the world folder in `within` has now. Only if it is gone are they the
    ones that `run` was made with.
    """
    within = within or Path.cwd()
    if run.code and not (within / str(run.config["environment"]["name"])).is_dir():
        within = run.code
    training = _completed(config, within)
    if misfit := unfit(run, checkpoint, training, within):
        raise ValueError(f"the policy does not fit any more: {misfit}. Start a new Run instead")
    source, code = _code(training, within)
    return create(
        run.folder.parent,
        name,
        dataclasses.asdict(training),
        seed=seed,
        start=(run, checkpoint),
        source=source,
        code=code,
    )


def _completed(config: Mapping[str, Any], within: Path) -> Training:
    """The settings with every default filled in, also those of the world."""
    training = build(Training, config)
    place = training.environment
    settings = complete(find(place.name, within), place.settings)
    return dataclasses.replace(training, environment=dataclasses.replace(place, settings=settings))


def try_out(config: Mapping[str, Any], within: Path) -> None:
    """Refuse settings that do not fit, as `new` would, without recording a Run."""
    _try_out(_completed(config, within), within)


def _try_out(training: Training, within: Path) -> None:
    """Build the world and its networks once, so that what is wrong shows before a Run exists."""
    place = training.environment
    env = make(place.name, 1, place.settings, within)
    try:
        make_policies(env.spec, training.ppo)
    finally:
        env.close()


def _code(training: Training, within: Path) -> tuple[Path, Path | None]:
    """Where the code of the environment is, and the folder to copy if it is a world folder."""
    module, colon, _ = training.environment.name.partition(":")
    if not colon:
        return within / module, within / module
    return Path(sys.modules[module].__file__ or ".").parent, None


def unfit(run: Run, checkpoint: Checkpoint, training: Training, within: Path) -> str:
    """Why a policy cannot play a world as `within` defines it now, or "" if it can."""
    place = training.environment
    env = make(place.name, 1, place.settings, within)
    try:
        spec, policies = env.spec, make_policies(env.spec, training.ppo).state_dict()
    finally:
        env.close()
    if difference := unlike(run, spec):
        return difference
    saved = checkpoint.load().policy
    if {k: v.shape for k, v in saved.items()} != {k: v.shape for k, v in policies.items()}:
        return "the network has another size"
    return ""


def unlike(run: Run, spec: EnvSpec) -> str:
    """What agents see or do differently than in the world that `run` learned, or ""."""
    now, before = described(spec)["groups"], (run.world or {}).get("groups", {})
    if before and set(now) != set(before):
        return f"the groups were {', '.join(before)} and are {', '.join(now)}"
    for group in before:
        for part in ("observation", "action"):
            was = {k: _essence(v) for k, v in before[group][part].items()}
            has = {k: _essence(v) for k, v in now[group][part].items()}
            # The order counts too, because the network only sees one long row of numbers.
            if list(was.items()) != list(has.items()):
                return f"the {part} of {group} was {was} and is {has}"
    return ""


def _essence(part: Mapping[str, Any]) -> Any:
    """What a policy depends on in a described observation or action."""
    return part.get("options") or part.get("shape") or part.get("size") or 1


def train(
    run: Run,
    *,
    stop: Callable[[], bool] = lambda: False,
    report: Callable[[int, Mapping[str, float]], None] = lambda step, values: None,
) -> Status:
    """Train until the Run is complete, or `stop` says so between two updates.

    A Run that was interrupted continues from its last Checkpoint, with new episodes and new random
    numbers. So it learns the same task, but not number for number what it would have learned.
    """
    training = build(Training, run.config)
    with run.resume() as writer, _Sampler(run, training) as sampler:
        if run.parent and writer.start is None:
            raise Damaged(f"{run.id} is a Fork, and the policy it started from is damaged")
        place = training.environment
        env = make(place.name, place.worlds, place.settings, run.code)
        choices = limits(find(place.name, run.code))
        writer.world(described(env.spec) | {"limits": choices})
        live = Live(run.folder, scene_of(env))
        try:
            learner = PPO(
                env,
                training.ppo,
                steps=training.steps,
                seed=run.seed,
                reward_weights=training.reward_weights,
                device=training.device,
                attempt=writer.attempt,
                opponents=training.opponents,
                after_step=live.after_step,
            )
            if writer.start:
                learner.restore(*writer.start.load())
            else:
                writer.checkpoint(0, *learner.saved())
                sampler.record(0, learner.policies)
            saved = learner.step
            while learner.step < training.steps:
                if stop() or writer.asked_to_stop():
                    if learner.step > saved:
                        writer.checkpoint(learner.step, *learner.saved())
                        sampler.record(learner.step, learner.policies)
                    writer.end(Status.STOPPED)
                    return Status.STOPPED
                before, began = learner.step, time.perf_counter()
                live.before_update(learner.step)
                values = learner.advance()
                if learner.step == before:
                    raise RuntimeError(f"no agent acted during {training.ppo.ticks} ticks")
                values["steps_per_second"] = (learner.step - before) / (time.perf_counter() - began)
                # Counted from 0, so that resuming does not move the later Checkpoints.
                every = training.checkpoint_every
                due = learner.step // every > saved // every or learner.step >= training.steps
                if due or before == 0:
                    values |= _against_others(run, training, learner.policies)
                writer.metrics(learner.step, values)
                report(learner.step, values)
                if due:
                    writer.checkpoint(learner.step, *learner.saved())
                    sampler.record(learner.step, learner.policies)
                    saved = learner.step
        finally:
            live.close()
            env.close()
    return Status.FINISHED


def _against_others(run: Run, training: Training, policies: ModuleDict) -> dict[str, float]:
    """How often rivals win against players that stay the same. Among themselves they break even.

    1 means always, and a draw counts as half a win.
    """
    place, games = training.environment, 32
    probe = make(place.name, 1, place.settings, run.code)
    spec = probe.spec
    probe.close()
    names = ["random", *spec.scripted]
    if not has_rivals(spec):
        return {}
    env = make(place.name, games * len(names), place.settings, run.code)
    try:
        # The networks may be on another device than so few worlds.
        device = next(policies.parameters()).device
        draws = [
            torch.Generator(device).manual_seed(int(seeds(run.seed, what, 1)[0]))
            for what in ("progress", "progress of the others")
        ]
        own = policies_by_group(policies)
        against = [aimless(env, own, draws[1]), *(scripted(env, name) for name in spec.scripted)]
        blocks = torch.arange(env.num_worlds, device=env.device)[:, None] // games
        which = {k: blocks.expand(-1, group.slots) for k, group in spec.groups.items()}
        starts = seeds(run.seed, "progress worlds", games).repeat(len(names))
        played = play(env, own, starts, random=draws[0], others=seated(against, which))
        found: dict[str, float] = {}
        for group, scores in played.scores.items():
            for index, name in enumerate(names):
                seats = zip(played.seats[group], scores, strict=True)
                if mine := [score for (world, _), score in seats if world // games == index]:
                    found[f"{group}/score_against_{name}"] = statistics.fmean(mine)
        return found
    finally:
        env.close()


def has_rivals(spec: EnvSpec) -> bool:
    return bool(spec.rivals)


def described(spec: EnvSpec) -> dict[str, Any]:
    """The parts of a specification that help a person, as plain values."""
    groups: dict[str, Any] = {}
    for name, group in spec.groups.items():
        actions = {
            part: {"options": list(space.options)}
            if isinstance(space, Discrete)
            else {"size": space.size, "low": space.low, "high": space.high}
            for part, space in group.action.items()
        }
        groups[name] = {
            "slots": group.slots,
            "observation": {
                part: {"shape": list(field.shape), "meaning": field.meaning}
                for part, field in group.observation.items()
            },
            "action": actions,
            "reward_terms": list(group.reward_terms),
            "rivals": group.rivals,
            "sides": list(group.side) if group.rivals else [],
        }
    return {
        "name": spec.name,
        "max_ticks": spec.max_ticks,
        "groups": groups,
        "sides": spec.sides,
        "scripted": list(spec.scripted),
    }


type Rival = tuple[Run, Checkpoint]


def evaluate(
    run: Run,
    checkpoint: Checkpoint,
    *,
    episodes: int,
    seed: int = 0,
    sample: bool | None = None,
    record: int = 0,
    compare: bool = False,
    against: str | Rival = "",
) -> dict[str, Any]:
    """Play whole episodes with a Checkpoint and keep the result with the Run.

    The seeds are not those of training. With the same `seed`, every Checkpoint and every Fork meets
    the same starts. `sample` draws actions as in training instead of taking the most likely one,
    which is the default only for rivals: to be hard to predict is a part of what they learn.
    The first `record` episodes are kept as replays. `compare` also plays the same starts with the
    other way to choose, and at random: a return means little without knowing what doing nothing
    useful earns.

    `against` makes it a match, with "random", a scripted player, or a Checkpoint of any Run whose
    agents see and do the same. Every start is then played once from each side, and only the
    Checkpoint itself is counted.
    """
    training = build(Training, run.config)
    env = make(training.environment.name, episodes, training.environment.settings, run.code)
    try:
        if sample is None:
            sample = has_rivals(env.spec)
        device = training.device or env.device
        watching = _loaded(checkpoint, training, env, device)

        def draw(what: str = "evaluation actions") -> torch.Generator:
            random = torch.Generator(device)
            return random.manual_seed(int(seeds(seed, what, 1)[0]))

        def other() -> Player | None:
            if not against:
                return None
            random = draw("evaluation opponent")
            return opponent(against, env, watching, device, random, sample=sample)

        random, rival = draw() if sample else None, other()
        most = max(group.slots for group in env.spec.groups.values())
        sides = (env.spec.sides or most) if rival else 1
        starts = seeds(seed, "evaluation worlds", math.ceil(episodes / sides))
        starts = starts.repeat_interleave(sides)[:episodes]
        if record:
            source = scene_of(env)
            if source is None:
                raise LookupError(f"{env.spec.name} has no scene, so it cannot be recorded")
            about = {"seed": seed, "digest": checkpoint.digest}
            recorded = range(min(record, episodes))
            label = secrets.token_hex(3)
            with _Recorder(run, checkpoint.step, label, source, recorded, about) as recorder:
                played = play(
                    env, watching, starts, random=random, after_step=recorder.keep, others=rival
                )
            replays = recorder.saved
        else:
            played = play(env, watching, starts, random=random, others=rival)
            replays = list[str]()
        compared: dict[str, Any] = {}
        if compare:
            turned = play(env, watching, starts, random=None if sample else draw(), others=other())
            compared["most likely" if sample else "sampled"] = summary(turned._asdict())
        if compare and not against:
            if has_rivals(env.spec):
                for name in ("random", *env.spec.scripted):
                    player = opponent(name, env, watching, device, draw("evaluation opponent"))
                    met = play(env, watching, starts, random=random, others=player)
                    compared[f"against {name}"] = summary(met._asdict())
            for policy in watching.values():
                policy.forget()
            compared["random"] = summary(play(env, watching, starts, random=draw())._asdict())
    finally:
        env.close()
    results = {"episodes": episodes, "seed": seed, "sample": sample, **played._asdict()}
    del results["seats"]
    results |= {"replays": replays, "compared": compared, "against": _named(against)}
    return run.add_evaluation(checkpoint, results)


def _named(player: str | Rival) -> str:
    if isinstance(player, str):
        return player
    run, checkpoint = player
    return f"{run.name} at {checkpoint.step:,}"


def _loaded(
    checkpoint: Checkpoint, training: Training, env: DenseEnv, device: torch.device | str
) -> dict[str, ActorCritic]:
    policies = make_policies(env.spec, training.ppo)
    policies.load_state_dict(checkpoint.load().policy)
    return policies_by_group(policies.to(device))


def opponent(
    who: str | Rival,
    env: DenseEnv,
    policies: Mapping[str, ActorCritic],
    device: torch.device | str,
    random: torch.Generator,
    *,
    sample: bool = True,
) -> Player:
    """Anybody who can play in `env`. `policies` only say how to act at random there."""
    if who == "random":
        return aimless(env, policies, random)
    if isinstance(who, str):
        return scripted(env, who)
    run, checkpoint = who
    if difference := unlike(run, env.spec):
        raise ValueError(f"{run.name} cannot play in this world: {difference}")
    theirs = _loaded(checkpoint, build(Training, run.config), env, device)
    return learned(env, theirs, random if sample else None)


def test(
    name: str, config: Mapping[str, Any], *, episodes: int = 100, within: Path | None = None
) -> dict[str, Any]:
    """Play a world without any training: at random, and with the players that come with it.

    This shows whether the rules work before anybody learns them. For each player it returns what
    `play` measures, and for games of two sides also how often each of them beats each other.
    """
    within = within or Path.cwd()
    training = _completed(
        {**config, "environment": {**config["environment"], "name": name}}, within
    )
    place = training.environment
    env = make(place.name, episodes, place.settings, within)
    try:
        spec = env.spec
        blank = policies_by_group(make_policies(spec, training.ppo).to(env.device))
        names = ["random", *spec.scripted]
        starts = seeds(0, "test worlds", episodes)

        def player(who: str) -> Player:
            draws = torch.Generator(env.device)
            draws.manual_seed(int(seeds(0, "test actions", 1)[0]))
            return opponent(who, env, blank, env.device, draws)

        found = {who: watch(env, player(who), starts) for who in names}
        results: dict[str, Any] = {
            "episodes": episodes,
            "max_ticks": spec.max_ticks,
            "players": {
                who: {
                    "groups": summary(played._asdict()),
                    "events": played.events,
                    "course": played.course,
                    "failed_worlds": played.failed_worlds,
                }
                for who, played in found.items()
            },
        }
    finally:
        env.close()
    if spec.sides == 2 and len(names) > 1:
        pairs = [(a, b) for a in range(len(names)) for b in range(a)]
        half = max(1, episodes // 2)
        env = make(place.name, len(pairs) * 2 * half, place.settings, within)
        try:
            won = _tournament(env, [player(who) for who in names], pairs, half, 0)
        finally:
            env.close()
        results["won"] = {
            names[a]: {names[b]: float(won[a, b]) / (2 * half) for b in range(len(names)) if b != a}
            for a in range(len(names))
        }
    return results


def _tournament(
    env: DenseEnv,
    players: Sequence[Player],
    pairs: Sequence[tuple[int, int]],
    half: int,
    seed: int,
) -> Tensor:
    """`won[a, b]`: how much a scored against b. Every pair plays `half` starts from each side, so
    `env` needs `len(pairs) * 2 * half` worlds."""
    spec = env.spec
    # Every start twice, with the sides swapped.
    seats = [pair for a, b in pairs for _ in range(half) for pair in ((a, b), (b, a))]
    # Whoever takes no side goes with the first one.
    side = {k: g.side if g.rivals else (0,) * g.slots for k, g in spec.groups.items()}
    who = {k: torch.tensor(seats, device=env.device)[:, list(v)] for k, v in side.items()}
    starts = seeds(seed, "rating worlds", half).repeat_interleave(2).repeat(len(pairs))
    played = watch(env, seated(players, who), starts)
    won = torch.zeros(len(players), len(players), dtype=torch.float64)
    for (world, which), score in team_scores(spec, played).items():
        won[seats[world][which], seats[world][1 - which]] += score
    return won


def rate(
    run: Run, *, games: int = 40, versions: int = 8, others: Sequence[Rival] = (), seed: int = 0
) -> dict[str, Any]:
    """Let the Checkpoints of a Run play everybody else and each other, and rate them all.

    Every pair plays `games` games, half of them from each side. As in chess, 200 points more mean
    winning about three times out of four. Acting at random is 0.
    """
    training = build(Training, run.config)
    saved = run.checkpoints()
    if not saved:
        raise LookupError(f"{run.id} has no intact Checkpoint")
    # Spread out from the first to the last.
    chosen = sorted({round(i * (len(saved) - 1) / max(1, versions - 1)) for i in range(versions)})
    place = training.environment
    probe = make(place.name, 1, place.settings, run.code)
    spec = probe.spec
    probe.close()
    if spec.sides != 2:
        raise ValueError(f"{spec.name} is not a game of two sides, so nobody can be rated")
    versus: list[str | Rival] = ["random", *spec.scripted, *((run, saved[i]) for i in chosen)]
    versus += others
    pairs = [(a, b) for a in range(len(versus)) for b in range(a)]
    half = max(1, games // 2)
    env = make(place.name, len(pairs) * 2 * half, place.settings, run.code)
    try:
        device = training.device or env.device
        random = torch.Generator(device).manual_seed(int(seeds(seed, "rating actions", 1)[0]))
        blank = policies_by_group(make_policies(spec, training.ppo).to(device))
        players = [opponent(who, env, blank, device, random) for who in versus]
        won = _tournament(env, players, pairs, half, seed)
    finally:
        env.close()
    table = [
        {
            "name": _named(who),
            "run": None if isinstance(who, str) else who[0].id,
            "step": None if isinstance(who, str) else who[1].step,
            "rating": rating,
        }
        for who, rating in zip(versus, ratings(won), strict=True)
    ]
    return run.add_ratings({"games": 2 * half, "seed": seed, "players": table, "won": won.tolist()})


def team_scores(spec: EnvSpec, played: Played) -> dict[tuple[int, int], float]:
    """Who won, by world and side. A side has won if more of its agents did than lost: somebody who
    was out early may not know how it ended."""
    margin: dict[tuple[int, int], float] = {}
    for name, group in spec.rivals.items():
        for (world, slot), score in zip(played.seats[name], played.scores[name], strict=True):
            place = world, group.side[slot]
            margin[place] = margin.get(place, 0.0) + score - 0.5
    return {place: 0.5 + (more > 0) / 2 - (more < 0) / 2 for place, more in margin.items()}


def ratings(won: Tensor) -> list[float]:
    """Elo ratings, relative to the first player. `won[a, b]` holds what a scored against b.

    The most likely ones, if everybody had also drawn once with everybody else. Without that, a
    player who never lost would be infinitely strong.
    """
    count = len(won)
    won = won + 0.5 * (1 - torch.eye(count, dtype=won.dtype))
    games = won + won.T
    strength = torch.ones(count, dtype=won.dtype)
    for _ in range(10_000):
        expected = (games / (strength[:, None] + strength)).sum(1)
        better = won.sum(1) / expected
        better = better / better[0]
        done = bool((better / strength - 1).abs().max() < 1e-9)
        strength = better
        if done:
            break
    return cast("list[float]", (400 * strength.log10()).tolist())


def summary(played: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """What the agents of each group earned and how long they lasted, from an evaluation."""
    return {
        group: {
            "return": statistics.fmean(returns),
            "spread": statistics.pstdev(returns),
            "lowest": min(returns),
            "ticks": statistics.fmean(played["lengths"][group]),
            "terms": played["terms"][group],
            **(
                {"score": statistics.fmean(scores)}
                if (scores := played["scores"].get(group))
                else {}
            ),
        }
        for group, returns in played["returns"].items()
        if returns
    }


class _Sampler:
    """Records one episode with every Checkpoint, so that a Run can be watched as it learns.

    All of them start alike, in a world of their own, so that training goes on as if nobody watched.
    They take the most likely actions, to show only what the policy learned. Rivals draw theirs, or
    two copies of the same policy would do the same all the time.
    """

    def __init__(self, run: Run, training: Training) -> None:
        self._run, self._training = run, training
        self._env = self._source = None
        if training.sample_ticks > 0:
            place = training.environment
            self._env = make(place.name, 1, place.settings, run.code)
            self._source = scene_of(self._env)

    def record(self, step: int, policies: ModuleDict) -> None:
        if self._env is None or self._source is None:
            return
        start = seeds(self._run.seed, "sample", 1)
        about = {"environment": self._env.spec.name}
        with _Recorder(self._run, step, SAMPLE, self._source, range(1), about) as recorder:
            random = None
            if has_rivals(self._env.spec):
                random = torch.Generator(next(policies.parameters()).device).manual_seed(0)
            play(
                self._env,
                policies_by_group(policies),
                start,
                random=random,
                limit=self._training.sample_ticks,
                after_step=recorder.keep,
            )

    def __enter__(self) -> "_Sampler":
        return self

    def __exit__(self, *_: object) -> None:
        if self._env is not None:
            self._env.close()


class _Recorder:
    """Records the first episode of some worlds into the folder of a Run."""

    def __init__(
        self,
        run: Run,
        step: int,
        label: str,
        source: SceneSource,
        worlds: range,
        about: Mapping[str, Any],
    ) -> None:
        self.saved: list[str] = []
        self._source, self._folder = source, run.folder / "replays"
        self._folder.mkdir(exist_ok=True)
        self._names = {w: f"{step:012d}-{label}-{w:04d}.wlreplay" for w in worlds}
        about = {**about, "run": run.id, "step": step}
        self._open = {
            world: Recording(self._partial(world), source.description, {**about, "world": world})
            for world in worlds
        }
        source.watch(worlds)

    def _partial(self, world: int) -> Path:
        return self._folder / (files.PARTIAL + self._names[world])

    def keep(self) -> None:
        for world, frame in self._source.frames():
            if recording := self._open.get(world):
                recording.add(frame)
                if frame.final:
                    self._finish(world)

    def _finish(self, world: int) -> None:
        self._open.pop(world).close()
        files.sync(self._partial(world))
        files.commit(self._partial(world), self._folder / self._names[world])
        self.saved.append(self._names[world])
        self._source.watch(list(self._open))

    def __enter__(self) -> "_Recorder":
        return self

    def __exit__(self, kind: type[BaseException] | None, *_: object) -> None:
        for world in list(self._open):
            if kind is None:  # the world failed or was cut off, and what there is may explain it
                self._finish(world)
            else:
                self._open.pop(world).close()
                self._partial(world).unlink()
        self.saved.sort()
