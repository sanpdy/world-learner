"""The world of kingdoms: its rules, its powers, and how it goes on live."""

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from worldlearner.core import Playable, find, limits, seeds
from worldlearner.core.config import BadConfig
from worldlearner.core.registry import complete
from worldlearner.kit import templates
from worldlearner.runs import launch, presets
from worldlearner.scene import Replay

HOUSE, HALL = 10, 11
BUILD, PLOW, FIGHT, STUDY = 11, 12, 13, 14
TALK = 16


def kingdoms(place: Path, worlds: int, **settings: Any) -> Any:
    if not (place / "realm").exists():
        templates.copy("realm", place / "realm")
    given = {"people": 80, "minutes": 2.0, "device": "cpu", **settings}
    env = find("realm", place)(worlds, **given)
    env.reset(seeds(0, "realm", worlds))
    return env


def rest(env: Any) -> dict[str, dict[str, torch.Tensor]]:
    """Everybody does the first thing they can do, which is nothing."""
    groups = env.spec.groups
    return {
        name: {part: torch.zeros(env.num_worlds, g.slots, dtype=torch.int64) for part in g.action}
        for name, g in groups.items()
    }


def test_the_kingdoms_keep_count_of_everything(tmp_path: Path) -> None:
    env, random = kingdoms(tmp_path, 6), torch.Generator().manual_seed(0)
    ready = env.reset(seeds(0, "realm", 6))
    born = killed = 0
    for _ in range(400):
        s = env._state
        alive, at = s.alive.clone(), s.at.clone()
        act: dict[str, dict[str, torch.Tensor]] = {}
        for name, group in env.spec.groups.items():
            act[name] = {}
            for part, choice in group.action.items():
                every = torch.ones(6, group.slots, len(choice.options), dtype=torch.bool)
                given: Any = ready[name].action_mask or {}
                allowed = cast("torch.Tensor", given.get(part, every))
                assert bool(allowed.any(-1).all())
                luck = torch.rand(allowed.shape, generator=random)
                act[name][part] = (luck * allowed).argmax(-1)
        step = env.step(act)
        ready, s, on = step.ready, env._state, ~step.world_ended
        first = ready["person"].is_first
        # Nobody walks on water without boats, or into mountains, or further than one square.
        ground = s.ground.gather(1, s.at)
        sails = s.knows[..., 4].gather(1, s.side - 1)
        assert bool(((ground < 9) & ((ground >= 2) | sails))[s.alive].all())
        stayed = alive & s.alive & ~first & on[:, None]
        far = (at % 96 - s.at % 96).abs() + (at // 96 - s.at // 96).abs()
        assert int(far[stayed].max()) <= 1
        # Land and people belong to a kingdom that exists, and nothing is ever owed.
        here = torch.cat([torch.ones(6, 1, dtype=torch.bool), s.hall > 0], 1)
        assert bool(here.gather(1, s.owner).all())
        assert bool(here.gather(1, s.side)[s.alive].all())
        assert bool((s.stock >= 0).all() and (s.insight >= 0).all())
        for shares in (s.gifts, s.skills, s.loyalty, s.fed):
            assert bool(((shares >= 0) & (shares <= 1)).all())
        assert bool((s.relation == s.relation.mT).all())
        # Marriages hold on both sides, and nobody is tied to the dead.
        slots, wed = torch.arange(80), s.spouse >= 0
        assert not bool((wed & ~s.alive).any())
        assert bool((s.spouse.gather(1, s.spouse.clamp(min=0)) == slots)[wed].all())
        tied = torch.cat([s.spouse, s.parents.flatten(1)], 1)
        assert bool(s.alive.gather(1, tied.clamp(min=0))[tied >= 0].all())
        assert not bool((s.bond != 0)[~s.alive].any() or (s.bond.mT != 0)[~s.alive].any())
        assert bool((s.bond.abs() <= 1).all() and (s.feud == s.feud.mT).all())
        born += int((first & on[:, None]).sum())
        killed += int((alive & ~s.alive & on[:, None]).sum())
    assert born > 20 and killed > 20


def test_a_kingdom_without_a_hall_belongs_to_the_winner(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 1, kingdoms=2)
    s = env._state
    # Everybody of the second kingdom stands on the first one's hall, and its people are far away.
    s.at = torch.where(s.side == 2, s.seat[0, 0], s.at)
    s.alive = s.alive & ((s.side == 2) | (torch.arange(80) < 4))
    s.age[:] = 400
    s.lifespan[:] = 2000
    away = int(((s.thing == 0) & (s.owner == 1))[0].nonzero()[0, 0])
    s.at = torch.where(s.side == 1, away, s.at)
    s.hall[0, 0] = 0.01
    s.knows[:] = False
    s.knows[0, 0, 0] = True
    s.relation[0, 0, 1] = s.relation[0, 1, 0] = 2
    losers = s.alive & (s.side == 1)
    act = rest(env)
    act["person"]["do"][s.side == 2] = FIGHT
    act["ruler"]["nearest"][:] = 2
    step = env.step(act)
    after = env._state
    assert float(after.hall[0, 0]) <= 0 and not bool((after.owner == 1).any())
    assert bool((after.side[losers] == 2).all()) and bool((after.loyalty[losers] < 0.4).all())
    assert bool(after.knows[0, 1, 0])  # what the losers knew is not lost
    terms = {name: g.reward_terms for name, g in env.spec.groups.items()}
    paid = step.outcome["ruler"].reward_terms[0]
    assert float(paid[1, terms["ruler"].index("won")]) > 0
    assert float(paid[0, terms["ruler"].index("fell")]) < 0
    told = " ".join(one.text for one in env.tell(after, 0))
    assert "falls to" in told


def test_wood_that_two_people_counted_on_is_spent_once(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 1, kingdoms=1)
    s = env._state
    s.stock[0, 0] = torch.tensor([20.0, 9.0, 3.0])  # exactly one house
    free = (s.ground >= 3) & (s.ground <= 6) & (s.thing == 0) & (s.owner == 1)
    far = env.land.steps(env.land.spread, s.seat[0, 0]) > 2
    spots = (free & far)[0].nonzero()[:, 0]
    s.alive = torch.arange(80)[None] < 2
    s.at = torch.where(torch.arange(80)[None] == 0, spots[0], spots[-1])
    s.age[:] = 400
    act = rest(env)
    act["person"]["do"][0, 0], act["person"]["do"][0, 1] = BUILD, PLOW
    step = env.step(act)
    assert float(env._state.stock.min()) >= 0
    assert bool(step.outcome["person"].reward.isfinite().all())


def test_what_people_are_born_with_and_learn_matters(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 1, kingdoms=1, animals=0)
    s = env._state
    weak, able = 0, 1
    s.gifts[0, weak], s.gifts[0, able] = 0.0, 1.0
    s.skills[0, weak], s.skills[0, able] = 0.0, 1.0
    s.age[:] = 400
    strength = env._strength(s)
    assert float(strength[0, able]) > 3 * float(strength[0, weak])
    # Both fell a tree of their own.
    trees = (s.thing == 1)[0].nonzero()[:, 0]
    s.at[0, weak], s.at[0, able] = trees[0], trees[-1]
    s.alive = torch.arange(80)[None] < 2
    s.load[:] = 0
    act = rest(env)
    act["person"]["do"][0, :2] = 10
    env.step(act)
    s = env._state
    assert s.load[0, :2].tolist() == [2, 2]
    assert float(s.amount[0, able]) > 2 * float(s.amount[0, weak])
    assert float(s.skills[0, weak, 1]) > 0  # practice helps even those without any gift


def test_children_take_after_their_parents(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 8, kingdoms=1)
    s = env._state
    s.gifts[:] = torch.tensor([0.9, 0.1, 0.9, 0.1, 0.9])
    s.stock[:, 0] = 500
    s.lifespan[:] = 5000
    children: list[torch.Tensor] = []
    for _ in range(100):
        ready = env.step(rest(env)).ready["person"]
        children.append(env._state.gifts[ready.is_first])
        env._state.stock[:, 0, 0] = 500
    gifts = torch.cat(children).mean(0)
    assert len(torch.cat(children)) > 20
    assert float(gifts[[0, 2, 4]].min()) > 0.75 and float(gifts[[1, 3]].max()) < 0.25


def alone(env: Any, *families: int) -> Any:
    """Grown people of these families and nobody else, all on one square of their kingdom."""
    s, count = env._state, len(families)
    s.alive[:] = torch.arange(80) < count
    s.family[0, :count] = torch.tensor(families)
    s.side[:], s.at[:], s.age[:], s.lifespan[:] = 1, s.seat[0, 0], 400, 5000
    s.spouse[:], s.parents[:], s.bond[:], s.gifts[:] = -1, -1, 0, 0.5
    s.name[0, :count] = torch.arange(count)
    s.king[:], s.house[:] = 0, families[0]
    s.health[:], s.fed[:] = 1, 1
    return s


def test_two_who_like_each_other_marry_and_end_a_feud(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 1, kingdoms=1, animals=0)
    s = alone(env, 3, 7, 7)
    s.bond[0, 0, 1] = s.bond[0, 1, 0] = 0.9
    s.bond[0, 1, 2] = s.bond[0, 2, 1] = 0.9  # but these two are of one family
    s.feud[0, 3, 7] = s.feud[0, 7, 3] = 0.65
    env.scene().watch([0])
    act = rest(env)
    act["person"]["do"][0, :3] = TALK
    env.step(act)
    s = env._state
    assert s.spouse[0, :3].tolist() == [1, 0, -1]
    assert float(s.feud[0, 3, 7]) < 0.2
    # The Studio learns who it is about, and who belongs to whom.
    ((_, frame),) = env.scene().frames()
    wedding = next(event for event in frame.events if event.name == "wedding")
    assert wedding.who in frame.entity and wedding.other in frame.entity
    assert "marry" in wedding.text and not wedding.small  # one of them is the ruler
    kinds = env.scene().description.kinds
    married = [value.name for value in kinds[0].values].index("married to")
    of = {int(e): float(v[married]) for e, v in zip(frame.entity, frame.values, strict=True)}
    assert of[wedding.who] == wedding.other and of[wedding.other] == wedding.who
    rows = zip(frame.entity, frame.kind, frame.values, strict=True)
    assert [float(v[married]) for e, k, v in rows if k == 0 and e not in wedding[2:4]] == [-1]


def test_murder_is_not_forgiven(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 1, kingdoms=1, animals=0)
    s = alone(env, 3, 7, 7, 9)
    killer, victim, kin, stranger = range(4)
    s.bond[0, killer, victim] = -0.9
    s.bond[0, kin, victim] = 0.8
    s.spouse[0, kin], s.spouse[0, victim] = victim, kin
    s.health[0, victim] = 0.01
    act = rest(env)
    act["person"]["do"][0, killer] = FIGHT
    assert bool(env.known.can[0, stranger, FIGHT]) is False
    env.step(act)
    s = env._state
    assert not bool(s.alive[0, victim]) and bool(s.alive[0, kin])
    assert float(s.bond[0, kin, killer]) < -0.6 and float(s.bond[0, stranger, killer]) > -0.1
    assert bool(s.feuding[0, 3, 7]) and bool(s.feuding[0, 7, 3]) and not bool(s.feuding[0, 3, 9])
    told = env.tell(s, 0)
    assert any(one.what == "murder" and not one.small for one in told)
    assert any("feud begins" in one.text for one in told)
    assert any("loses" in one.text and "killed by" in one.text for one in told)
    # That others follow is no surprise any more.
    s.at[0, stranger] = s.at[0, killer]
    s.family[0, stranger], s.king[0, 0], s.health[0, stranger] = 7, kin, 0.01
    env._state.bond[0, killer, stranger] = -0.9
    env.step(act)
    told = env.tell(env._state, 0)
    assert [one.small for one in told if one.what == "murder"] == [True]
    assert bool(env.known.can[0, kin, FIGHT]) and not bool(env.known.can[0, kin, TALK - 1])


def test_crowns_are_inherited(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 1, kingdoms=1, animals=0)
    s = alone(env, 3, 7, 3, 7)
    king, wise, cousin, child = range(4)
    s.gifts[0, wise, 1] = s.skills[0, wise, 3] = 1.0
    s.parents[0, child, 0] = king
    s.health[0, king] = -1.0
    env.step(rest(env))
    assert int(env._state.king[0, 0]) == child
    env._state.health[0, child] = -1.0
    env._state.house[0, 0] = 3
    env.step(rest(env))
    assert int(env._state.king[0, 0]) == cousin
    env._state.health[0, cousin] = -1.0
    env.step(rest(env))
    assert int(env._state.king[0, 0]) == wise
    assert "first of a new house" in str(env.tell(env._state, 0))


def test_allies_help_who_is_attacked_and_peace_needs_both(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 1, kingdoms=3)
    s = env._state
    s.relation[0, 1, 2] = s.relation[0, 2, 1] = 1
    s.since[:] = 1000
    s.wish[0, 1, 2] = s.wish[0, 2, 1] = 1
    s.wish[0, 0, 1] = 2
    s.clock[:] = 1  # nobody decides anything in this tick
    env.step(rest(env))
    now = env._state.relation[0]
    assert now[0, 1] == 2 and now[0, 2] == 2 and now[1, 2] == 1
    env._state.since[:] = 1000
    env.step(rest(env))
    assert env._state.relation[0, 0, 1] == 2  # one still wants war
    assert env._state.relation[0, 0, 2] == 0  # and these two never did


def test_whoever_is_unhappy_may_leave(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 1, kingdoms=1)
    s = env._state
    far = env.land.steps(env.land.spread, s.seat[0, 0])
    spot = int(((far > 8) & (far < 40) & (s.ground[0] == 4)).nonzero()[0, 0])
    rebels = torch.arange(80) < 20
    s.alive[:] = torch.arange(80) < 40
    s.at = torch.where(rebels, spot, s.seat[0, 0])[None].clone()
    s.age[:], s.lifespan[:], s.health[:] = 400, 5000, 1.0
    for _ in range(1500):
        env._state.loyalty = torch.where(rebels, 0.1, 0.9)[None].clone()
        env._state.fed = torch.ones_like(env._state.fed)
        env.step(rest(env))
        if "breaks away" in str(env.tell(env._state, 0)):
            break
    s = env._state
    assert int((s.hall > 0).sum()) == 2
    # All of them go but one: whoever rules has nobody to break away from.
    ruler, sides = int(s.king[0, 0]), s.side[0].tolist()
    left = {side for slot, side in enumerate(sides[:20]) if slot != ruler}
    assert len(left) == 1 and left != {sides[30]} and sides[ruler] == sides[30]
    assert int(s.relation[0, 0, 1]) == 2  # nobody lets them go in peace


def test_every_power_works_everywhere(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 2, kingdoms=3)
    assert isinstance(cast(object, env), Playable)
    env.endless()
    random = torch.Generator().manual_seed(1)
    env.scene().watch([0])
    for turn in range(3):
        for power in env.powers:
            x, y = (
                float(v) * n for v, n in zip(torch.rand(2, generator=random), (96, 60), strict=True)
            )
            before = env._state.ground[1].clone()
            env.wield(power.name, 0, x, y, abs(power.brush) + turn)
            env.step(env.play_as("settler"))
            assert torch.equal(env._state.ground[1], before)  # the other world is left alone
    for _ in range(40):
        env.step(env.play_as("settler"))
    s = env._state
    assert bool((s.stock >= 0).all()) and bool(s.health.isfinite().all())
    with pytest.raises(LookupError, match="has no power flood"):
        env.wield("flood", 0, 1, 1, 1)
    # Even far outside the map nothing breaks.
    env.wield("meteor", 0, -50, 999, 3)
    env.step(env.play_as("settler"))


def test_powers_do_what_they_say(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 1, kingdoms=2)
    env.endless()

    def use(name: str, square: int, size: float) -> Any:
        env.wield(name, 0, square % 96 + 0.5, square // 96 + 0.5, size)
        env.step(rest(env))
        return env._state

    s = env._state
    sea = int((s.ground[0] == 0).nonzero()[0, 0])
    for _ in range(3):
        s = use("raise", sea, 1)
    assert int(s.ground[0, sea]) == 3
    home = int(s.seat[0, 0])
    s = use("romance", home, 3)
    who = ((s.at[0] == home) & s.alive[0]).nonzero()[:2, 0].tolist()
    assert float(s.bond[0, who[0], who[1]]) > 0.5
    use("feud", home, 6)
    env.step(rest(env))
    assert bool(env._state.feuding.any())
    assert int(use("war", home, 1).relation[0, 0, 1]) == 2
    assert int(use("peace", home, 1).relation[0, 0, 1]) == 0
    here = s.alive[0] & (s.at[0] == home)
    assert bool(here.any())
    assert bool((use("plague", home, 2).sick[0, here] > 0).any())
    assert bool((use("bless", home, 2).sick[0, here] <= 0).all())
    count = int((env._state.hall > 0).sum())
    env._state.ground[0, sea + 1] = 3
    s = use("people", sea, 1)
    assert int((s.hall > 0).sum()) == count + 1
    known = int(s.knows[0, 0].sum())
    s = use("teach", home, 3)
    env.step(rest(env))
    assert int(env._state.knows[0, 0].sum()) == known + 1
    assert not bool(use("aging", 0, 0).law[0, 1])
    assert bool(use("aging", 0, 0).law[0, 1])


def test_limits_of_settings_are_known_before_anything_starts(tmp_path: Path) -> None:
    templates.copy("realm", tmp_path / "realm")
    make = find("realm", tmp_path)
    assert limits(make)["kingdoms"] == {"low": 1, "high": 12}
    with pytest.raises(BadConfig, match="kingdoms can be 1 to 12, but not 40"):
        complete(make, {"kingdoms": 40})
    with pytest.raises(BadConfig, match="device can be auto, cpu, cuda, but not tpu"):
        complete(make, {"device": "tpu"})
    # What only the world itself knows is found too, and leaves no broken Run behind.
    config = presets.config("realm", tmp_path)
    config["environment"]["settings"] = {"kingdoms": 12, "people": 24}
    with pytest.raises(ValueError, match="need places for"):
        launch.new(tmp_path / "runs", "realm", config, 0, tmp_path)
    assert not list((tmp_path / "runs").glob("*realm*"))


def test_a_world_goes_on_live_and_listens(tmp_path: Path) -> None:
    templates.copy("realm", tmp_path / "realm")
    small = json.dumps({"people": 60, "minutes": 0.1, "device": "cpu"})
    command = [sys.executable, "-m", "worldlearner", "host", "realm", f"--settings={small}"]
    host = subprocess.Popen(
        command, cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
    )
    assert host.stdin and host.stdout
    written, output = bytearray(), host.stdout

    def tell(**command: Any) -> None:
        assert host.stdin
        host.stdin.write(json.dumps(command).encode() + b"\n")

    def until(count: int) -> None:
        while written.count(b"TICK") < count:
            part = output.read(1 << 16)
            assert part, "it ended"
            written.extend(part)

    until(2)
    tell(do="speed", times=1000)
    until(12)
    tell(do="power", name="meteor", x=48, y=30, size=3)
    until(30)
    host.stdin.close()
    written.extend(output.read())
    assert host.wait(20) == 0
    file = tmp_path / "live.wlreplay"
    file.write_bytes(bytes(written))
    replay = Replay(file)
    # Its minutes were over long ago, and it still went on.
    assert replay.last_tick > 24 + 5
    assert {power["name"] for power in replay.about["powers"]} >= {"rain", "meteor", "people"}
    names = [kind.name for kind in replay.description.kinds]
    kinds = [cast("list[int]", frame.kind.tolist()) for frame in replay]
    seen = {names[k] for tick in kinds for k in tick}
    assert {"person", "ruler", "meteor"} <= seen
    assert io.BytesIO(bytes(written)).read(8) == b"WLREPLAY"
