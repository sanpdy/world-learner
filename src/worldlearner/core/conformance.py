"""Checks that an environment keeps the contract, by running it with random actions."""

import dataclasses
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import torch
from torch import Tensor

from .dense import DenseEnv, Lasting, Ready, Step
from .events import Decision, EventEnv, Events, Reply
from .registry import blame
from .spec import EMPTY, Continuous, Discrete, EnvSpec, GroupSpec, Tensors, places


@dataclasses.dataclass(frozen=True)
class Problem:
    tick: int
    where: str
    message: str

    @property
    def fix(self) -> str:
        """What usually helps, or "" if nobody knows."""
        return next((fix for part, fix in _FIXES.items() if part in self.message), "")

    def __str__(self) -> str:
        return f"tick {self.tick}, {self.where}: {self.message}"


_FIXES = {
    "expected shape": "add or remove a dimension: every tensor is [worlds, slots, ...]",
    "expected torch.": "convert the tensor, for example with .float(), .long() or .bool()",
    "expected device": "create tensors on the device of the environment",
    "expected groups": "return an entry for every group in the EnvSpec, and no others",
    "not a finite number": "look for a division by zero, or a value that grows without end",
    "outside ": "scale or clamp the value, or widen low and high of its Field",
    "no legal option": "leave at least one option allowed for everyone who must act",
    "a second run": "draw every random number from `dice`, or from the seeds that reset is given",
    "a saved world": "keep everything that the world remembers in its state, and nothing in self",
    "a run with fewer worlds": "one world affects another: look for a sum, mean or max over "
    "the first dimension, or for random numbers that all worlds share",
    "still running at max_ticks": "end the world at max_ticks, or raise it in the EnvSpec",
    "read after the reset": "compute the successor before the next episode is started",
    "differs from the next observation": "compute both from the same state",
    "do not add up": "make the reward the sum of its terms",
    "has not ended": "set world_ended when nobody is left",
    "is_first": "set is_first exactly for agents that have not acted before",
    "identity": "give every new agent a number that was never used before in this world",
    "not set for a new agent": "set is_first exactly for agents that have not acted before",
    "set for an agent that was already here": "clear is_first after an agent's first step",
    "this agent has no ending": "set terminated or truncated for everyone when a world ends",
    "a truncated agent has no successor": "set successor_valid wherever truncated is set",
    "not 0 after the world ended": "report elapsed_ticks from after the reset",
}


@dataclasses.dataclass(frozen=True)
class Report:
    problems: tuple[Problem, ...]
    seen: Mapping[str, int]
    """How often each situation came up. A rule about one that never did was not tested."""

    @property
    def ok(self) -> bool:
        return not self.problems


REPEATED = 300
"""Ticks after which a repetition has shown enough, if an episode ended until then."""
KEPT_AT, WENT_ON = 100, 50
"""When to save a world, and for how many ticks to compare it with one that never stopped."""


class _Notes:
    """Collects problems, keeping only the first of each kind."""

    def __init__(self) -> None:
        self.problems: dict[tuple[str, str], Problem] = {}
        self.seen: Counter[str] = Counter()

    def add(self, tick: int, where: str, message: str) -> None:
        self.problems.setdefault((where, message), Problem(tick, where, message))

    def unless(self, good: Tensor, tick: int, where: str, message: str) -> None:
        """Report the first world and slot where `good` does not hold."""
        if not bool(good.all()):
            first = places(~good)[0]
            place = ", ".join(f"{n} {i}" for n, i in zip(("world", "slot"), first, strict=False))
            if (where, message) not in self.problems:
                self.problems[where, message] = Problem(tick, where, f"{message} ({place})")

    def crashed(self, tick: int, error: Exception) -> None:
        self.add(tick, blame(error) or "step", f"{type(error).__name__}: {error}")

    def report(self) -> Report:
        return Report(tuple(self.problems.values()), dict(self.seen))


def check_dense(
    make: Callable[[int], DenseEnv], *, worlds: int = 8, ticks: int = 300, seed: int = 0
) -> Report:
    """Run `make(worlds)` with random legal actions and check every rule of the dense contract."""
    notes = _Notes()
    env = make(worlds)
    try:
        spec, history = env.spec, _drive(env, notes, ticks, seed)
    finally:
        env.close()
    if history is not None and spec.determinism >= 1:
        _check_repeats(make, notes, history, worlds, "a second run with the same seeds")
        if spec.determinism >= 2 and worlds > 1:
            _check_repeats(make, notes, history, worlds // 2, "a run with fewer worlds")
    return notes.report()


@dataclasses.dataclass
class _History:
    seeds: Tensor
    actions: list[dict[str, dict[str, Tensor]]]
    prints: list[dict[str, Tensor]]
    """Everything the environment returned at each tick, copied."""


def _drive(env: DenseEnv, notes: _Notes, ticks: int, seed: int) -> _History | None:
    rng = torch.Generator().manual_seed(seed)
    spec, worlds = env.spec, env.num_worlds
    seeds = torch.arange(worlds, dtype=torch.int64, device=env.device) + seed
    try:
        ready = env.reset(seeds)
    except Exception as error:
        notes.crashed(0, error)
        return None
    if not _check_shapes(env, notes, 0, ready, None):
        return None
    before = _copy_ready(ready)
    everyone = torch.ones(worlds, dtype=torch.bool, device=env.device)
    ids = _Identities(notes)
    for group, now in before.items():
        _check_ready(notes, 0, group, spec.groups[group], now)
        notes.unless(
            now.is_first | (now.occupant == EMPTY), 0, group, "is_first is not set after a reset"
        )
        ids.arrive(0, group, now.occupant, now.occupant != EMPTY)
    history = _History(seeds, [], [_flat_ready(before)])
    elapsed = torch.zeros(worlds, dtype=torch.int64, device=env.device)
    stale = _StaleSuccessor(notes)
    for tick in range(1, ticks + 1):
        actions = {g: _random_action(spec.groups[g], r, rng) for g, r in before.items()}
        try:
            step = env.step(actions)
        except Exception as error:
            notes.crashed(tick, error)
            return None
        if not _check_shapes(env, notes, tick, step.ready, step):
            return None
        history.actions.append(actions)
        history.prints.append(_flat_step(step))
        _check_worlds(notes, tick, spec, step, elapsed)
        gone = everyone.clone()
        settled = ~step.world_ended
        for group, was in before.items():
            settled &= (step.ready[group].occupant == was.occupant).all(1)
        for group, was in before.items():
            now, ended = step.ready[group], step.world_ended[:, None]
            _check_ready(notes, tick, group, spec.groups[group], now)
            _check_change(notes, tick, group, was, step, settled)
            ids.arrive(
                tick, group, now.occupant, (now.occupant != was.occupant) & (now.occupant != EMPTY)
            )
            stale.watch(tick, group, was, step)
            gone &= (now.occupant == EMPTY).all(1) & ~ended[:, 0]
        notes.unless(~gone, tick, "world", "everyone has left, but the world has not ended")
        elapsed = step.elapsed_ticks.clone()
        before = _copy_ready(step.ready)
    stale.finish()
    return history


def _check_shapes(
    env: DenseEnv, notes: _Notes, tick: int, ready: Mapping[str, Ready], step: Step | None
) -> bool:
    """Check names, shapes, types and devices. The other checks rely on them being right."""
    count, groups = len(notes.problems), env.spec.groups
    device = env.device

    def expect(value: Tensor, where: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        if tuple(value.shape) != shape:
            notes.add(tick, where, f"expected shape {shape}, got {tuple(value.shape)}")
        if value.dtype != dtype:
            notes.add(tick, where, f"expected {dtype}, got {value.dtype}")
        if value.device.type != device.type:
            notes.add(tick, where, f"expected device {device}, got {value.device}")

    def expect_fields(values: Tensors, where: str, group: GroupSpec) -> None:
        if set(values) != set(group.observation):
            notes.add(tick, where, f"expected {sorted(group.observation)}, got {sorted(values)}")
            return
        for name, field in group.observation.items():
            shape = (env.num_worlds, group.slots, *field.shape)
            expect(values[name], f"{where}.{name}", shape, field.dtype)

    given = {"ready": set(ready)} | ({} if step is None else {"outcome": set(step.outcome)})
    for part, names in given.items():
        if names != set(groups):
            notes.add(tick, part, f"expected groups {sorted(groups)}, got {sorted(names)}")
            return False
    for name, group in groups.items():
        slots, now = (env.num_worlds, group.slots), ready[name]
        expect_fields(now.observation, f"{name}.observation", group)
        expect(now.active, f"{name}.active", slots, torch.bool)
        expect(now.occupant, f"{name}.occupant", slots, torch.int64)
        expect(now.is_first, f"{name}.is_first", slots, torch.bool)
        for part, mask in (now.action_mask or {}).items():
            space = group.action.get(part)
            if isinstance(space, Discrete):
                shape = (*slots, len(space.options))
                expect(mask, f"{name}.action_mask.{part}", shape, torch.bool)
            else:
                notes.add(tick, f"{name}.action_mask.{part}", "masks need a discrete action")
        if step is None:
            continue
        out = step.outcome[name]
        expect(out.occupant, f"{name}.outcome.occupant", slots, torch.int64)
        expect(out.reward, f"{name}.reward", slots, torch.float32)
        terms = (*slots, len(group.reward_terms))
        expect(out.reward_terms, f"{name}.reward_terms", terms, torch.float32)
        for part in ("terminated", "truncated", "successor_valid"):
            expect(getattr(out, part), f"{name}.{part}", slots, torch.bool)
        expect_fields(out.successor, f"{name}.successor", group)
    if step is not None:
        expect(step.world_ended, "world_ended", (env.num_worlds,), torch.bool)
        expect(step.world_error, "world_error", (env.num_worlds,), torch.int64)
        expect(step.elapsed_ticks, "elapsed_ticks", (env.num_worlds,), torch.int64)
    return len(notes.problems) == count


def _check_ready(notes: _Notes, tick: int, name: str, group: GroupSpec, now: Ready) -> None:
    present = now.occupant != EMPTY
    notes.unless(present | ~now.active, tick, name, "an empty slot is active")
    for part, field in group.observation.items():
        value = now.observation[part].flatten(2)
        where = f"{name}.observation.{part}"
        if value.is_floating_point():
            notes.unless(_every(value.isfinite()) | ~present, tick, where, "not a finite number")
        inside = (value >= field.low) & (value <= field.high) | (value != value)
        notes.unless(_every(inside) | ~present, tick, where, f"outside {field.low} to {field.high}")
    for part, mask in (now.action_mask or {}).items():
        notes.unless(
            mask.any(-1) | ~now.active, tick, f"{name}.action_mask.{part}", "no legal option"
        )


def _check_worlds(notes: _Notes, tick: int, spec: EnvSpec, step: Step, elapsed: Tensor) -> None:
    ended, now = step.world_ended, step.elapsed_ticks
    notes.seen["world endings"] += int(ended.sum())
    notes.unless(step.world_error == 0, tick, "world_error", "the simulator reported an error")
    notes.unless((now == 0) | ~ended, tick, "elapsed_ticks", "not 0 after the world ended")
    notes.unless(
        (now > elapsed) | ended, tick, "world_ended", "the world started again without ending"
    )
    if spec.max_ticks is not None:
        notes.unless(
            (now < spec.max_ticks) | ended, tick, "world_ended", "still running at max_ticks"
        )


def _check_change(
    notes: _Notes, tick: int, name: str, was: Ready, step: Step, settled: Tensor
) -> None:
    """Compare the group before and after one step.

    `settled` marks the worlds where everybody stayed. Only there must a successor equal the next
    observation: elsewhere an agent may already see the newcomer, which its successor must not show.
    """
    now, out, world = step.ready[name], step.outcome[name], step.world_ended[:, None]
    present, here = was.occupant != EMPTY, now.occupant != EMPTY
    ending = out.terminated | out.truncated
    stays = present & ~ending & ~world
    same = now.occupant == was.occupant
    notes.seen["agent endings"] += int((ending & present).sum())
    notes.seen["truncations"] += int((out.truncated & ~out.terminated & present).sum())
    notes.seen["refilled slots"] += int((ending & here & ~world).sum())

    def rule(good: Tensor, field: str, message: str) -> None:
        notes.unless(good, tick, f"{name}.{field}", message)

    rule((out.occupant == was.occupant) | ~present, "outcome.occupant", "not who was in the slot")
    rule(present | ~ending, "terminated", "an empty slot has an ending")
    rule(present | (out.reward == 0), "reward", "an empty slot earned a reward")
    rule(out.reward.isfinite(), "reward", "not a finite number")
    total = out.reward_terms.sum(-1)
    close = (total - out.reward).abs() <= 1e-4 * (1 + out.reward.abs())
    rule(close | ~present, "reward_terms", "do not add up to the reward")
    rule(ending | ~present | ~world, "truncated", "the world ended, but this agent has no ending")
    rule(~(present & ending & here) | ~same, "occupant", "a new agent has the old one's identity")
    rule(same | ~stays, "occupant", "the agent changed without an ending")
    rule(~now.is_first | ~stays, "is_first", "set for an agent that was already here")
    arrived = here & (~same | world)
    rule(now.is_first | ~arrived, "is_first", "not set for a new agent")
    needs = present & out.truncated & ~out.terminated
    rule(out.successor_valid | ~needs, "successor_valid", "a truncated agent has no successor")
    for part, value in out.successor.items():
        equal = _every(_same(value, now.observation[part]).flatten(2))
        rule(
            equal | ~(stays & same & out.successor_valid & settled[:, None]),
            f"successor.{part}",
            "differs from the next observation, though nobody was replaced",
        )


class _StaleSuccessor:
    """Notices successors that were read after the reset instead of before it.

    One match could be chance, so it reports only when every ending in the run matches.
    """

    def __init__(self, notes: _Notes) -> None:
        self.notes = notes
        self.found: dict[str, tuple[int, int, int]] = {}  # first tick, endings, matches

    def watch(self, tick: int, name: str, was: Ready, step: Step) -> None:
        now, out = step.ready[name], step.outcome[name]
        ending = (out.terminated | out.truncated) & out.successor_valid
        look = ending & (was.occupant != EMPTY) & (now.occupant != EMPTY)
        if not bool(look.any()):
            return
        match = look.clone()
        for part, value in out.successor.items():
            match &= _every(_same(value, now.observation[part]).flatten(2))
        first, endings, matches = self.found.get(name, (tick, 0, 0))
        self.found[name] = first, endings + int(look.sum()), matches + int(match.sum())

    def finish(self) -> None:
        for name, (tick, endings, matches) in self.found.items():
            if endings == matches:
                self.notes.add(
                    tick,
                    f"{name}.successor",
                    "always equals the new agent's first observation: read after the reset?",
                )


class _Identities:
    """Remembers who has been in each world, since an identity may never come back."""

    def __init__(self, notes: _Notes) -> None:
        self.notes = notes
        self.known: set[tuple[str, int, int]] = set()

    def arrive(self, tick: int, name: str, occupant: Tensor, new: Tensor) -> None:
        for world, slot in places(new):
            who = name, world, int(occupant[world, slot])
            if who in self.known:
                self.notes.add(tick, f"{name}.occupant", "an identity was used twice in one world")
            self.known.add(who)


def _check_repeats(
    make: Callable[[int], DenseEnv], notes: _Notes, history: _History, worlds: int, what: str
) -> None:
    env = make(worlds)
    middle = min(KEPT_AT, len(history.actions) // 2)
    kept: Tensors | None = None
    try:
        prints = [_flat_ready(env.reset(history.seeds[:worlds].clone()))]
        ended = False
        for tick, expected in enumerate(history.prints):
            if tick:
                chosen = history.actions[tick - 1]
                part = {g: {k: v[:worlds] for k, v in a.items()} for g, a in chosen.items()}
                prints.append(_flat_step(env.step(part)))
            for where, value in prints[-1].items():
                if not bool(_same(value, expected[where][:worlds]).all()):
                    notes.add(tick, where, f"{what} gave a different result")
                    return
            if tick == middle and isinstance(env, Lasting):
                kept = env.keep()
            ended = ended or (tick > 0 and bool(prints[-1]["world_ended"].any()))
            if ended and tick >= REPEATED:
                break
    finally:
        env.close()
    if kept is not None:
        _check_saved(make, notes, history, worlds, kept, middle)


def _check_saved(
    make: Callable[[int], DenseEnv],
    notes: _Notes,
    history: _History,
    worlds: int,
    kept: Tensors,
    since: int,
) -> None:
    """Whether a world that was saved goes on as it did without that."""
    env = make(worlds)
    try:
        assert isinstance(env, Lasting)
        now = _flat_ready(env.go_on(kept))
        for tick in range(since, min(since + WENT_ON, len(history.actions)) + 1):
            if tick > since:
                chosen = history.actions[tick - 1]
                part = {g: {k: v[:worlds] for k, v in a.items()} for g, a in chosen.items()}
                now = _flat_step(env.step(part))
            for where, value in now.items():
                if not bool(_same(value, history.prints[tick][where][:worlds]).all()):
                    notes.add(tick, where, "a saved world went on differently")
                    return
    except Exception as error:
        notes.crashed(since, error)
    finally:
        env.close()


def _random_action(group: GroupSpec, ready: Ready, rng: torch.Generator) -> dict[str, Tensor]:
    slots, device = ready.occupant.shape, ready.occupant.device
    action: dict[str, Tensor] = {}
    for name, space in group.action.items():
        if isinstance(space, Continuous):
            unit = torch.rand((*slots, space.size), generator=rng)
            action[name] = (space.low + unit * (space.high - space.low)).to(device)
            continue
        weight = torch.rand((*slots, len(space.options)), generator=rng).to(device)
        mask = (ready.action_mask or {}).get(name)
        action[name] = (weight if mask is None else weight.where(mask, -1.0)).argmax(-1)
    return action


def _every(value: Tensor) -> Tensor:
    return value.all(-1)


def _same(a: Tensor, b: Tensor) -> Tensor:
    """Equal, or both not a number."""
    return (a == b) | ((a != a) & (b != b))


def _copy_ready(ready: Mapping[str, Ready]) -> dict[str, Ready]:
    return {
        name: Ready(
            {k: v.clone() for k, v in r.observation.items()},
            r.active.clone(),
            r.occupant.clone(),
            r.is_first.clone(),
            None if r.action_mask is None else {k: v.clone() for k, v in r.action_mask.items()},
        )
        for name, r in ready.items()
    }


def _flat_ready(ready: Mapping[str, Ready]) -> dict[str, Tensor]:
    flat: dict[str, Tensor] = {}
    for name, r in ready.items():
        flat |= {f"{name}.observation.{k}": v.clone() for k, v in r.observation.items()}
        flat |= {f"{name}.active": r.active.clone(), f"{name}.occupant": r.occupant.clone()}
    return flat


def _flat_step(step: Step) -> dict[str, Tensor]:
    flat = _flat_ready(step.ready) | {"world_ended": step.world_ended.clone()}
    for name, out in step.outcome.items():
        flat |= {
            f"{name}.reward": out.reward.clone(),
            f"{name}.terminated": out.terminated.clone(),
            f"{name}.truncated": out.truncated.clone(),
        }
    return flat


def check_events(
    make: Callable[[], EventEnv],
    *,
    seeds: Sequence[int] = (0,),
    rounds: int = 200,
    interval: float = 1.0,
    seed: int = 0,
) -> Report:
    """Run an event environment with prompt, late, repeated, illegal and missing replies."""
    notes = _Notes()
    env = make()
    try:
        checker = _EventChecker(env.spec, notes, random.Random(seed))
        events = env.reset(seeds)
        checker.take(0, events)
        for number in range(1, rounds + 1):
            replies = checker.replies(events.time)
            events = env.advance(replies, events.time + interval)
            checker.take(number, events)
        checker.finish(rounds)
    finally:
        env.close()
    return notes.report()


class _EventChecker:
    def __init__(self, spec: EnvSpec, notes: _Notes, rng: random.Random) -> None:
        self.spec, self.notes, self.rng = spec, notes, rng
        self.time = float("-inf")
        self.asked: dict[int, Decision] = {}
        self.open: dict[int, Decision] = {}
        self.resolved: set[int] = set()
        self.held: list[Decision] = []  # to be answered only after their deadline
        self.silent: set[int] = set()
        self.alive: set[tuple[int, str, int]] = set()
        self.dead: set[tuple[int, str, int]] = set()
        self.expect_refusal: Counter[int] = Counter()

    def replies(self, time: float) -> list[Reply]:
        sent: list[Reply] = []
        for late in [d for d in self.held if d.request in self.resolved]:
            self.held.remove(late)
            sent.append(Reply(late.request, self._action(late)))
            self.expect_refusal[late.request] += 1
            self.notes.seen["late replies"] += 1
        for decision in list(self.open.values()):
            if decision in self.held or decision.request in self.silent:
                continue
            luck = self.rng.random()
            can_wait = decision.deadline is not None
            if can_wait and luck < 0.1:
                self.silent.add(decision.request)
                self.notes.seen["missing replies"] += 1
            elif can_wait and luck < 0.25:
                self.held.append(decision)
            elif luck < 0.3:
                sent.append(Reply(decision.request, {"no such part": torch.tensor(0)}))
                self.notes.seen["illegal replies"] += 1
            else:
                sent.append(Reply(decision.request, self._action(decision)))
                if luck > 0.9:
                    sent.append(sent[-1])
                    self.expect_refusal[decision.request] += 1
                    self.notes.seen["repeated replies"] += 1
        self.rng.shuffle(sent)
        return sent

    def _action(self, decision: Decision) -> dict[str, Tensor]:
        action: dict[str, Tensor] = {}
        for name, space in self.spec.groups[decision.group].action.items():
            if isinstance(space, Discrete):
                action[name] = torch.tensor(self.rng.randrange(len(space.options)))
            else:
                span = [self.rng.uniform(space.low, space.high) for _ in range(space.size)]
                action[name] = torch.tensor(span, dtype=torch.float32)
        return action

    def take(self, number: int, events: Events) -> None:
        def bad(where: str, message: str) -> None:
            self.notes.add(number, where, message)

        if events.time < self.time:
            bad("time", "went backwards")
        self.time = events.time
        for life in events.born:
            who = life.world, life.group, life.occupant
            if who in self.alive or who in self.dead:
                bad("born", "an identity was used twice in one world")
            self.alive.add(who)
        self.notes.seen["births"] += len(events.born)
        for one in events.resolutions:
            decision = self.asked.get(one.request)
            if decision is None:
                bad("resolutions", "for a request that was never made")
            elif one.request in self.resolved:
                bad("resolutions", "a request ended twice")
            elif (
                one.status == "applied"
                and decision.deadline is not None
                and one.time > decision.deadline
            ):
                bad("resolutions", "an action was applied after its deadline")
            self.resolved.add(one.request)
            self.open.pop(one.request, None)
            self.notes.seen[one.status] += 1
        for refusal in events.refusals:
            self.expect_refusal[refusal.request] -= 1
        if any(self.expect_refusal.values()):
            bad("refusals", "a late or repeated reply was not refused exactly once")
            self.expect_refusal.clear()
        finals: set[tuple[int, str, int]] = set()
        for result in events.results:
            who = result.world, result.group, result.occupant
            if who not in self.alive or who in finals:
                bad("results", "for an agent that is not in the world")
            if result.reward != result.reward or result.elapsed < 0:
                bad("results", "not a usable reward or duration")
            if result.ending:
                finals.add(who)
        left = {(life.world, life.group, life.occupant) for life in events.exited}
        if left != finals:
            bad("exited", "an agent left without a final result, or the reverse")
        self.alive -= left | finals
        self.dead |= left | finals
        self.notes.seen["exits"] += len(left)
        for decision in events.decisions:
            if decision.request in self.asked:
                bad("decisions", "a request number was used twice")
            if (decision.world, decision.group, decision.occupant) not in self.alive:
                bad("decisions", "for an agent that is not in the world")
            self.asked[decision.request] = self.open[decision.request] = decision
        for decision in self.open.values():
            if decision.deadline is not None and decision.deadline < events.time:
                bad("resolutions", "a request is still open after its deadline")
            if (decision.world, decision.group, decision.occupant) in self.dead:
                bad("resolutions", "a request is still open for an agent that left")

    def finish(self, number: int) -> None:
        if not self.asked:
            self.notes.add(number, "decisions", "nobody was ever asked to act")
