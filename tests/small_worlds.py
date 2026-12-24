"""Two tiny worlds that use every part of the contracts."""

import dataclasses
import heapq
import random
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from worldlearner.core import (
    EMPTY,
    Decision,
    Discrete,
    EnvSpec,
    Events,
    Field,
    GroupSpec,
    Life,
    Outcome,
    Ready,
    Refusal,
    Reply,
    Resolution,
    Result,
    Step,
    Tensors,
    environment,
)


class Ledge:
    """Two walkers on a narrow ledge.

    Standing nearer the middle than the other earns a point. Walking off the end is final for that
    walker, and a new one takes the slot. The world ends at 5 points, or is cut off at 9 ticks.
    """

    EDGE, GOAL, LIMIT = 4, 5, 9

    def __init__(self, worlds: int, device: str = "cpu") -> None:
        self.num_worlds, self.device = worlds, torch.device(device)
        walker = GroupSpec(
            slots=2,
            observation={
                "place": Field((2,), low=-1, high=1, meaning="mine, then the other's"),
                "points": Field((1,), dtype=torch.int64, low=0, high=self.GOAL),
            },
            action={"walk": Discrete(("left", "stay", "right"))},
            reward_terms=("nearer", "fell"),
        )
        self.spec = EnvSpec("ledge", {"walker": walker}, max_ticks=self.LIMIT, determinism=2)

    def reset(self, seeds: Tensor) -> Mapping[str, Ready]:
        shape = (self.num_worlds, 2)
        self.seeds, self.draws = seeds.clone(), torch.zeros_like(seeds)
        self.ticks = torch.zeros_like(seeds)
        self.place = torch.zeros(shape, dtype=torch.int64, device=self.device)
        self.points, self.occupant = torch.zeros_like(self.place), torch.zeros_like(self.place)
        self.arrivals = torch.zeros_like(seeds)
        everyone = torch.ones(shape, dtype=torch.bool, device=self.device)
        self._arrive(everyone)
        return {"walker": self._ready(everyone)}

    def step(self, actions: Mapping[str, Tensors]) -> Step:
        self.ticks += 1
        self.place += actions["walker"]["walk"] - 1
        fell = self.place.abs() > self.EDGE
        away = self.place.abs()
        nearer = (away < away.flip(1)) & ~fell
        self.points += nearer
        won = (self.points >= self.GOAL).any(1)
        late = self.ticks >= self.LIMIT
        ended = won | late
        terminated = fell | won[:, None]
        truncated = late[:, None] & ~terminated
        terms = torch.stack([nearer.float(), -fell.float()], -1)
        outcome = Outcome(
            self.occupant.clone(),
            terms.sum(-1),
            terms,
            terminated,
            truncated,
            self._observation(),
            torch.ones_like(fell),
        )
        arriving = fell | ended[:, None]
        self.points[ended] = 0
        self.ticks[ended] = 0
        self._arrive(arriving)
        return Step(
            {"walker": outcome},
            {"walker": self._ready(arriving)},
            ended,
            torch.zeros_like(self.ticks),
            self.ticks.clone(),
        )

    def close(self) -> None:
        pass

    def _arrive(self, slots: Tensor) -> None:
        """Put a new walker in each marked slot, at a random place."""
        for slot in range(2):
            new = slots[:, slot]
            self.draws += new
            self.arrivals += new
            # A small hash of the seed and the draw number, so that worlds do not affect each other.
            mixed = (self.seeds * 7919 + self.draws * 104729 + slot * 31) * 2654435761 % 2**32
            place = (mixed >> 7) % (2 * self.EDGE + 1) - self.EDGE
            self.place[:, slot] = place.where(new, self.place[:, slot])
            self.occupant[:, slot] = self.arrivals.where(new, self.occupant[:, slot])

    def _observation(self) -> dict[str, Tensor]:
        both = torch.stack([self.place, self.place.flip(1)], -1).float() / self.EDGE
        return {"place": both.clamp(-1, 1), "points": self.points.clamp(max=self.GOAL)[..., None]}

    def _ready(self, first: Tensor) -> Ready:
        # There is a wall at the left end, so only the right end is dangerous.
        mask = torch.ones((*self.place.shape, 3), dtype=torch.bool, device=self.device)
        mask[..., 0] = self.place > -self.EDGE
        here = self.occupant != EMPTY
        return Ready(self._observation(), here, self.occupant.clone(), first, {"walk": mask})


class Quiz:
    """Two pupils answer in turn, and each hears the result while the other one answers.

    The right answer to question q is q + 1. One wrong answer is always crossed out. There are 10
    turns, and the result of the last one is never heard, so the best average return is 4.5. With
    random answers it is half of that.
    """

    TURNS, BEST = 10, 4.5

    def __init__(self, worlds: int) -> None:
        self.num_worlds, self.device = worlds, torch.device("cpu")
        asked = {"question": Field((3,), low=0, high=1)}
        pupil = GroupSpec(2, asked, {"answer": Discrete(("0", "1", "2"))})
        self.spec = EnvSpec("quiz", {"pupil": pupil}, max_ticks=self.TURNS, determinism=2)

    def reset(self, seeds: Tensor) -> Mapping[str, Ready]:
        self.seeds, self.tick, self.episode = seeds, 0, 0
        self.owed = torch.zeros(self.num_worlds, 2)
        return {"pupil": self._ready()}

    def _question(self) -> Tensor:
        return (self.seeds + self.episode * 7 + self.tick * (self.seeds % 5 + 1)) % 3

    def _seen(self) -> dict[str, Tensor]:
        question = torch.nn.functional.one_hot(self._question(), 3).float()
        return {"question": question[:, None].expand(-1, 2, -1).clone()}

    def _ready(self) -> Ready:
        turn = (torch.arange(2) == self.tick % 2).expand(self.num_worlds, 2)
        who = torch.arange(2).expand(self.num_worlds, 2) + 2 * self.episode
        allowed = torch.ones(self.num_worlds, 2, 3, dtype=torch.bool)
        allowed.scatter_(2, self._question()[:, None, None].expand(-1, 2, 1), False)
        first = torch.full_like(turn, self.tick == 0)
        return Ready(self._seen(), turn, who, first, {"answer": allowed})

    def step(self, actions: Mapping[str, Tensors]) -> Step:
        slot, who = self.tick % 2, torch.arange(2).expand(self.num_worlds, 2) + 2 * self.episode
        right = actions["pupil"]["answer"][:, slot] == (self._question() + 1) % 3
        reward, self.owed = self.owed, torch.zeros(self.num_worlds, 2)
        self.owed[:, slot] = right.float()
        self.tick += 1
        seen, over = self._seen(), self.tick == self.TURNS
        if over:
            self.tick, self.episode, self.owed = 0, self.episode + 1, torch.zeros_like(reward)
        cut = torch.full((self.num_worlds, 2), over)
        no, yes = torch.zeros_like(cut), torch.ones_like(cut)
        out = Outcome(who, reward, reward[..., None], no, cut, seen, yes)
        ticks = torch.full((self.num_worlds,), self.tick)
        return Step(
            {"pupil": out}, {"pupil": self._ready()}, cut[:, 0], torch.zeros_like(ticks), ticks
        )

    def close(self) -> None:
        pass


@environment
def ledge(worlds: int) -> Ledge:
    return Ledge(worlds)


@dataclasses.dataclass
class _Camper:
    who: int
    energy: float
    since: float
    earned: float = 0.0
    request: int | None = None


class Camp:
    """People who gather, share or rest, each in their own time.

    Gathering feeds a person, sharing starts a new one, and running out of energy is final. Someone
    who does not answer before the deadline rests.
    """

    PATIENCE = 2.5

    def __init__(self) -> None:
        person = GroupSpec(
            slots=30,
            observation={"energy": Field(())},
            action={"do": Discrete(("gather", "share", "rest"))},
        )
        self.spec = EnvSpec("camp", {"person": person})

    def reset(self, seeds: Sequence[int]) -> Events:
        (seed,) = seeds
        self.rng, self.time = random.Random(seed), 0.0
        self.people: dict[int, _Camper] = {}
        self.asked: dict[int, int] = {}  # open request: who
        self.agenda: list[tuple[float, int, str, int]] = []
        self.requests = self.identities = self.entries = 0
        self.out = Events(0.0, [], [], [], [], [], [])
        for _ in range(6):
            self._add_person()
        return self._flush()

    def advance(self, replies: Sequence[Reply], until: float) -> Events:
        for reply in replies:
            self._answer(reply)
        while self.agenda and self.agenda[0][0] <= until:
            self.time, _, kind, key = heapq.heappop(self.agenda)
            if kind == "ask" and key in self.people:
                self._ask(self.people[key])
            elif kind == "deadline" and key in self.asked:
                self._late(key)
        self.time = until
        return self._flush()

    def close(self) -> None:
        pass

    def _flush(self) -> Events:
        done = dataclasses.replace(self.out, time=self.time)
        self.out = Events(self.time, [], [], [], [], [], [])
        return done

    def _put(self, part: str, item: object) -> None:
        getattr(self.out, part).append(item)

    def _plan(self, delay: float, kind: str, key: int) -> None:
        self.entries += 1
        heapq.heappush(self.agenda, (self.time + delay, self.entries, kind, key))

    def _add_person(self) -> None:
        self.identities += 1
        self.people[self.identities] = _Camper(self.identities, 5.0, self.time)
        self._put("born", Life(0, "person", self.identities, self.time))
        self._plan(self.rng.uniform(0, 1), "ask", self.identities)

    def _ask(self, person: _Camper) -> None:
        self.requests += 1
        person.request = self.requests
        self.asked[self.requests] = person.who
        seen = {"energy": torch.tensor(person.energy)}
        deadline = self.time + self.PATIENCE
        self._put(
            "decisions",
            Decision(self.requests, 0, "person", person.who, self.time, deadline, seen),
        )
        self._plan(self.PATIENCE, "deadline", self.requests)

    def _late(self, request: int) -> None:
        person = self.people[self.asked.pop(request)]
        self._put("resolutions", Resolution(request, "cancelled", self.time, "deadline"))
        self._act(person, 2)

    def _answer(self, reply: Reply) -> None:
        who = self.asked.pop(reply.request, None)
        if who is None:
            self._put("refusals", Refusal(reply.request, "this request has ended"))
            return
        choice = reply.action.get("do")
        if choice is None:
            self._put("resolutions", Resolution(reply.request, "rejected", self.time, "no 'do'"))
            self._act(self.people[who], 2)
            return
        self._put("resolutions", Resolution(reply.request, "applied", self.time))
        self._act(self.people[who], int(choice))

    def _act(self, person: _Camper, choice: int) -> None:
        person.request = None
        crowd = len(self.people) / 12
        gain = {0: self.rng.uniform(0, 3) / max(crowd, 0.5), 1: -2.0, 2: 0.0}[choice] - 1.0
        person.energy += gain
        ending = "terminated" if person.energy <= 0 else None
        elapsed = self.time - person.since
        person.since = self.time
        self._put("results", Result(0, "person", person.who, gain, elapsed, ending))
        if ending:
            del self.people[person.who]
            self._put("exited", Life(0, "person", person.who, self.time))
        else:
            self._plan(self.rng.uniform(0.2, 2), "ask", person.who)
        if (choice == 1 or len(self.people) < 3) and len(self.people) < 30:
            self._add_person()
