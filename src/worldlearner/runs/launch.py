"""Training, forking and evaluating Runs."""

import dataclasses
import secrets
import statistics
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch.nn import ModuleDict

from worldlearner.core import Discrete, EnvSpec, build, complete, find, make, seeds
from worldlearner.learn import PPO, PPOConfig, make_policies, play, policies_by_group
from worldlearner.scene import Recording, SceneSource, scene_of

from . import files
from .checkpoints import Checkpoint, Damaged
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
        now, before = described(env.spec)["groups"], (run.world or {}).get("groups", {})
        policies = make_policies(env.spec, training.ppo).state_dict()
    finally:
        env.close()
    if before and set(now) != set(before):
        return f"the groups were {', '.join(before)} and are {', '.join(now)}"
    for group in before:
        for part in ("observation", "action"):
            was = {k: _essence(v) for k, v in before[group][part].items()}
            has = {k: _essence(v) for k, v in now[group][part].items()}
            # The order counts too, because the network only sees one long row of numbers.
            if list(was.items()) != list(has.items()):
                return f"the {part} of {group} was {was} and is {has}"
    saved = checkpoint.load().policy
    if {k: v.shape for k, v in saved.items()} != {k: v.shape for k, v in policies.items()}:
        return "the network has another size"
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
        writer.world(described(env.spec))
        try:
            learner = PPO(
                env,
                training.ppo,
                steps=training.steps,
                seed=run.seed,
                reward_weights=training.reward_weights,
                device=training.device,
                attempt=writer.attempt,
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
                values = learner.advance()
                if learner.step == before:
                    raise RuntimeError(f"no agent acted during {training.ppo.ticks} ticks")
                values["steps_per_second"] = (learner.step - before) / (time.perf_counter() - began)
                # Counted from 0, so that resuming does not move the later Checkpoints.
                every = training.checkpoint_every
                due = learner.step // every > saved // every or learner.step >= training.steps
                if due or before == 0:
                    values |= _against_random(run, training, learner.policies)
                writer.metrics(learner.step, values)
                report(learner.step, values)
                if due:
                    writer.checkpoint(learner.step, *learner.saved())
                    sampler.record(learner.step, learner.policies)
                    saved = learner.step
        finally:
            env.close()
    return Status.FINISHED


def _against_random(run: Run, training: Training, policies: ModuleDict) -> dict[str, float]:
    """How rivals do against others that act at random. Among themselves they always break even."""
    place = training.environment
    env = make(place.name, 32, place.settings, run.code)
    try:
        rivals = [name for name, group in env.spec.groups.items() if group.rivals]
        if not rivals:
            return {}
        device = next(policies.parameters()).device  # maybe not where so few worlds run
        draws = [
            torch.Generator(device).manual_seed(int(seeds(run.seed, what, 1)[0]))
            for what in ("progress", "progress of the others")
        ]
        starts = seeds(run.seed, "progress worlds", env.num_worlds)
        played = play(env, policies_by_group(policies), starts, random=draws[0], others=draws[1])
        return {
            f"{name}/against_random": statistics.fmean(played.returns[name])
            for name in rivals
            if played.returns[name]
        }
    finally:
        env.close()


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
        }
    return {"name": spec.name, "max_ticks": spec.max_ticks, "groups": groups}


def evaluate(
    run: Run,
    checkpoint: Checkpoint,
    *,
    episodes: int,
    seed: int = 0,
    sample: bool = False,
    record: int = 0,
    compare: bool = False,
) -> dict[str, Any]:
    """Play whole episodes with a Checkpoint and keep the result with the Run.

    The seeds are not those of training. With the same `seed`, every Checkpoint and every Fork meets
    the same starts. `sample` draws actions as in training instead of taking the most likely one.
    The first `record` episodes are kept as replays. `compare` also plays the same starts with the
    other way to choose, and at random: a return means little without knowing what doing nothing
    useful earns.
    """
    training = build(Training, run.config)
    env = make(training.environment.name, episodes, training.environment.settings, run.code)
    try:
        policies = make_policies(env.spec, training.ppo)
        policies.load_state_dict(checkpoint.load().policy)
        policies.to(training.device or env.device)

        def draw() -> torch.Generator:
            random = torch.Generator(training.device or env.device)
            return random.manual_seed(int(seeds(seed, "evaluation actions", 1)[0]))

        random = draw() if sample else None
        starts = seeds(seed, "evaluation worlds", episodes)
        watching = policies_by_group(policies)
        if record:
            source = scene_of(env)
            if source is None:
                raise LookupError(f"{env.spec.name} has no scene, so it cannot be recorded")
            about = {"seed": seed, "digest": checkpoint.digest}
            recorded = range(min(record, episodes))
            label = secrets.token_hex(3)
            with _Recorder(run, checkpoint.step, label, source, recorded, about) as recorder:
                played = play(env, watching, starts, random=random, after_step=recorder.keep)
            replays = recorder.saved
        else:
            played, replays = play(env, watching, starts, random=random), list[str]()
        compared: dict[str, Any] = {}
        if compare:
            other = play(env, watching, starts, random=None if sample else draw())
            compared["most likely" if sample else "sampled"] = summary(other._asdict())
            if any(group.rivals for group in env.spec.groups.values()):
                against = play(env, watching, starts, random=random, others=draw())
                compared["against random"] = summary(against._asdict())
            for policy in watching.values():
                policy.forget()
            compared["random"] = summary(play(env, watching, starts, random=draw())._asdict())
    finally:
        env.close()
    results = {"episodes": episodes, "seed": seed, "sample": sample, **played._asdict()}
    results |= {"replays": replays, "compared": compared}
    return run.add_evaluation(checkpoint, results)


def summary(played: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """What the agents of each group earned and how long they lasted, from an evaluation."""
    return {
        group: {
            "return": statistics.fmean(returns),
            "spread": statistics.pstdev(returns),
            "lowest": min(returns),
            "ticks": statistics.fmean(played["lengths"][group]),
            "terms": played["terms"][group],
        }
        for group, returns in played["returns"].items()
        if returns
    }


class _Sampler:
    """Records one episode with every Checkpoint, so that a Run can be watched as it learns.

    All of them start alike and take the most likely actions, in a world of their own. So they show
    only what the policy learned, and training goes on as if nobody watched.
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
            play(
                self._env,
                policies_by_group(policies),
                start,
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
