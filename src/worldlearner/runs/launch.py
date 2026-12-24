"""Training, forking and evaluating Runs."""

import dataclasses
import importlib.util
import secrets
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch

from worldlearner.core import build, make, seeds
from worldlearner.learn import PPO, PPOConfig, make_policies, play, policies_by_group
from worldlearner.scene import Recording, SceneSource, scene_of

from . import files
from .checkpoints import Checkpoint, Damaged
from .record import Run, Status, create


@dataclasses.dataclass(frozen=True)
class Environment:
    name: str
    """`package.module:function`, marked with `@environment`."""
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

    def __post_init__(self) -> None:
        if min(self.steps, self.checkpoint_every, self.environment.worlds) < 1:
            raise ValueError("steps, checkpoint_every and environment.worlds must be at least 1")


def new(root: Path, name: str, config: Mapping[str, Any], seed: int) -> Run:
    """Record a Run that is ready to train. Settings that do not fit are refused here."""
    training = build(Training, config)
    return create(root, name, dataclasses.asdict(training), seed=seed, source=_source(training))


def fork(run: Run, checkpoint: Checkpoint, name: str, config: Mapping[str, Any], seed: int) -> Run:
    """Record a Run that continues with the policy of `checkpoint` under changed settings."""
    training = build(Training, config)
    return create(
        run.folder.parent,
        name,
        dataclasses.asdict(training),
        seed=seed,
        source=_source(training),
        start=(run, checkpoint),
    )


def _source(training: Training) -> Path:
    """The folder with the code of the environment."""
    found = importlib.util.find_spec(training.environment.name.partition(":")[0])
    if found is None or found.origin is None:
        raise LookupError(f"cannot find {training.environment.name}")
    return Path(found.origin).parent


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
    with run.resume() as writer:
        if run.parent and writer.start is None:
            raise Damaged(f"{run.id} is a Fork, and the policy it started from is damaged")
        place = training.environment
        env = make(place.name, place.worlds, place.settings)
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
            saved = learner.step
            while learner.step < training.steps:
                if stop():
                    if learner.step > saved:
                        writer.checkpoint(learner.step, *learner.saved())
                    writer.end(Status.STOPPED)
                    return Status.STOPPED
                before, began = learner.step, time.perf_counter()
                values = learner.advance()
                if learner.step == before:
                    raise RuntimeError(f"no agent acted during {training.ppo.ticks} ticks")
                values["steps_per_second"] = (learner.step - before) / (time.perf_counter() - began)
                writer.metrics(learner.step, values)
                report(learner.step, values)
                # Counted from 0, so that resuming does not move the later Checkpoints.
                every = training.checkpoint_every
                if learner.step // every > saved // every or learner.step >= training.steps:
                    writer.checkpoint(learner.step, *learner.saved())
                    saved = learner.step
        finally:
            env.close()
    return Status.FINISHED


def evaluate(
    run: Run,
    checkpoint: Checkpoint,
    *,
    episodes: int,
    seed: int = 0,
    sample: bool = False,
    record: int = 0,
) -> dict[str, Any]:
    """Play whole episodes with a Checkpoint and keep the result with the Run.

    The seeds are not those of training. With the same `seed`, every Checkpoint and every Fork meets
    the same starts. `sample` draws actions as in training instead of taking the most likely one.
    The first `record` episodes are kept as replays.
    """
    training = build(Training, run.config)
    env = make(training.environment.name, episodes, training.environment.settings)
    try:
        policies = make_policies(env.spec, training.ppo)
        policies.load_state_dict(checkpoint.load().policy)
        policies.to(training.device or env.device)
        random = None
        if sample:
            random = torch.Generator(training.device or env.device)
            random.manual_seed(int(seeds(seed, "evaluation actions", 1)[0]))
        starts = seeds(seed, "evaluation worlds", episodes)
        watching = policies_by_group(policies)
        if record:
            source = scene_of(env)
            if source is None:
                raise LookupError(f"{env.spec.name} has no scene, so it cannot be recorded")
            about = {
                "environment": env.spec.name,
                "run": run.id,
                "step": checkpoint.step,
                "digest": checkpoint.digest,
                "seed": seed,
            }
            with _Recorder(run, source, range(min(record, episodes)), about) as recorder:
                played = play(env, watching, starts, random=random, after_step=recorder.keep)
            replays = recorder.saved
        else:
            played, replays = play(env, watching, starts, random=random), list[str]()
    finally:
        env.close()
    results = {"episodes": episodes, "seed": seed, "sample": sample, **played._asdict()}
    results["replays"] = replays
    return run.add_evaluation(checkpoint, results)


class _Recorder:
    """Records the first episode of some worlds into the folder of a Run."""

    def __init__(
        self, run: Run, source: SceneSource, worlds: range, about: Mapping[str, Any]
    ) -> None:
        self.saved: list[str] = []
        self._source, self._folder = source, run.folder / "replays"
        self._folder.mkdir(exist_ok=True)
        group = secrets.token_hex(3)
        self._names = {w: f"{about['step']:012d}-{group}-{w:04d}.wlreplay" for w in worlds}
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
