"""The rules of the templates, checked move by move against simple versions of them."""

import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from duel_by_hand import Fight, Fighter

from worldlearner.core import EMPTY, blame, find, forget, make, seeds
from worldlearner.kit import templates
from worldlearner.kit.ticks import Dice, TickWorld
from worldlearner.learn import PPOConfig, aimless, make_policies, play, policies_by_group
from worldlearner.runs import launch, presets
from worldlearner.scene import scene_of

type Square = tuple[int, int]


def world(template: str, place: Path, worlds: int, **settings: Any) -> Any:
    """The template itself, so that a test can look inside."""
    templates.copy(template, place / template)
    forget(template)
    return make(template, worlds, {"device": "cpu", **settings}, place)


def moves(board: dict[Square, int], size: int) -> set[tuple[Square, Square]]:
    """The moves of the positive side, found square by square."""
    straight, slanted = [(0, 1), (1, 0), (0, -1), (-1, 0)], [(1, 1), (1, -1), (-1, -1), (-1, 1)]
    leaps = [(x, y) for x in (-2, -1, 1, 2) for y in (-2, -1, 1, 2) if abs(x) != abs(y)]
    every = straight + slanted
    ways = {2: (leaps, 1), 3: (slanted, 9), 4: (straight, 9), 5: (every, 9), 6: (every, 1)}
    found: set[tuple[Square, Square]] = set()
    for (x, y), piece in board.items():
        if piece == 1:
            if y + 1 < size and (x, y + 1) not in board:
                found.add(((x, y), (x, y + 1)))
            found |= {((x, y), (x + d, y + 1)) for d in (-1, 1) if board.get((x + d, y + 1), 0) < 0}
        elif piece > 1:
            directions, most = ways[piece]
            for dx, dy in directions:
                for far in range(1, most + 1):
                    to = x + far * dx, y + far * dy
                    if not (0 <= to[0] < size and 0 <= to[1] < size) or board.get(to, 0) > 0:
                        break
                    found.add(((x, y), to))
                    if to in board:
                        break
    return found


def test_mini_chess_follows_the_rules(tmp_path: Path) -> None:
    env, random = world("minichess", tmp_path, 24), torch.Generator().manual_seed(1)
    ready = env.reset(torch.arange(24))["player"]
    size, played, endings = 5, 0, {"won": 0, "promoted": 0}
    for _ in range(120):
        state = env._state
        boards, turns = state.board.clone(), state.turn.clone()
        allowed = env.legal(state)["player"]["move"][:, 0]
        for w in range(24):
            board = {(i % size, i // size): int(p) for i, p in enumerate(boards[w]) if p}
            mine = {
                (divmod(int(a), size)[::-1], divmod(int(b), size)[::-1])
                for a, b in zip(env.origin[allowed[w]], env.target[allowed[w]], strict=True)
            }
            assert mine == moves(board, size)
            assert ready.active[w].tolist() == [turns[w] == 0, turns[w] == 1]
        weight = torch.rand(allowed.shape, generator=random).where(allowed, -1)
        choice = weight.argmax(1)
        step = env.step({"player": {"move": choice[:, None].expand(-1, 2)}})
        out = step.outcome["player"]
        taken = boards[torch.arange(24), env.target[choice]]
        won = taken == -6
        assert torch.equal(out.terminated.all(1) & (out.reward_terms[..., 0] != 0).all(1), won)
        assert torch.equal(out.reward_terms[won, turns[won], 0], torch.ones(int(won.sum())))
        assert bool((out.reward.sum(1).abs() < 1e-6).all())  # what one wins, the other loses
        endings["won"] += int(won.sum())
        moved = boards[torch.arange(24), env.origin[choice]]
        promoted = (moved == 1) & (env.target[choice] >= size * (size - 1)) & ~step.world_ended
        endings["promoted"] += int(promoted.sum())
        now = -env._state.board.flip(1)
        assert bool((now[promoted, env.target[choice][promoted]] == 5).all())
        ready, played = step.ready["player"], played + 24
    assert endings["won"] > 20 and endings["promoted"] > 5


def test_both_players_see_the_board_from_their_own_side(tmp_path: Path) -> None:
    env = world("minichess", tmp_path, 3)
    ready = env.reset(torch.arange(3))["player"]
    board = ready.observation["board"]
    assert torch.equal(board[:, 0, :10], torch.cat([board[:, 0, :5], board[:, 0, 5:10]], 1))
    pawns = torch.zeros(12)
    pawns[0] = 1
    assert bool((board[:, :, 5:10] == pawns).all())  # before both of them


def test_one_among_random_rivals_is_measured(tmp_path: Path) -> None:
    env = world("minichess", tmp_path, 40)
    policies = policies_by_group(make_policies(env.spec, PPOConfig(hidden=(8,))))
    draws = [torch.Generator().manual_seed(n) for n in range(2)]
    starts = seeds(0, "x", 40)
    played = play(env, policies, starts, random=draws[0], others=aimless(env, policies, draws[1]))
    assert len(played.returns["player"]) == 40
    assert abs(sum(played.returns["player"])) < 25  # an untrained one is no better than the others


def compare_duels(place: Path, worlds: int, ticks: int, seed: int, **settings: Any) -> int:
    """Play at random by both versions of the rules. Returns how many fights were completed."""
    env = world("duel", place, worlds, **settings)
    names = "x", "z", "drift", "slide", "rise", "face", "doing", "left", "health", "stamina"
    random = torch.Generator(env.device).manual_seed(seed)
    ready = env.reset(seeds(seed, "duel", worlds).to(env.device))["fighter"]

    def fight(w: int, xs: list[int]) -> Fight:
        return Fight([Fighter(xs[0], 1), Fighter(xs[1], -1)])

    fights = [fight(w, xs) for w, xs in enumerate(env._state.x.tolist())]
    done = 0
    for _ in range(ticks):
        act = {
            k: (torch.rand(m.shape, device=env.device, generator=random) * m).argmax(-1)
            for k, m in ready.action_mask.items()
        }
        step = env.step({"fighter": act})
        ready = step.ready["fighter"]
        won = step.outcome["fighter"].reward_terms[..., 0].tolist()
        ended = step.world_ended.tolist()
        feet, hands = act["feet"].tolist(), act["hands"].tolist()
        numbers = torch.stack([getattr(env._state, n) for n in names], -1)
        state = cast("list[list[list[int]]]", numbers.tolist())
        for w, game in enumerate(fights):
            game.tick([(feet[w][i], hands[w][i]) for i in range(2)])
            assert (game.winner is not None) == ended[w]
            if game.winner is not None:
                wins = {-1: [0, 0], 0: [1, -1], 1: [-1, 1]}[game.winner]
                assert won[w] == wins
                fights[w], done = fight(w, [row[0] for row in state[w]]), done + 1
            for i, one in enumerate(fights[w].fighters):
                mine = [getattr(one, name) for name in names]
                assert mine == state[w][i], (w, i, names)
    return done


def test_the_duel_follows_the_rules(tmp_path: Path) -> None:
    assert compare_duels(tmp_path, 40, 950, seed=1) >= 40


def test_sumo_is_fair_and_decided_by_the_ring(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    env = world("sumo", tmp_path, 4)
    env.reset(torch.arange(4))
    names = {kind.name for kind in env.scene().description.kinds}
    assert names == {"ring", "rim", "wrestler", "thigh", "shin"} | {
        f"{team}_{part}" for team in ("red", "blue") for part in ("back", "plow", "foot")
    }
    still = {"wrestler": {"motors": torch.zeros(4, 2, env.joints)}}
    assert not any(env.step(still).world_ended.any() for _ in range(50))  # they can stand

    # Both see the same from their own side, whichever of them is called the first.
    state = env._state
    seen = {k: v.clone() for k, v in env.see(state)["wrestler"].items()}
    kept = state.place, state.speed, state.action
    state.place, state.speed, state.action = (v.flip(1) for v in kept)
    for name, value in env.see(state)["wrestler"].items():
        assert torch.allclose(value, seen[name].flip(1), atol=1e-6), name
    state.place, state.speed, state.action = kept

    # Out of the ring, on the back, and both at once.
    state.place = state.place.clone()
    state.place[0, 0, 0] = env.ring + 0.1
    state.place[1, 1, 3:7] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    state.place[2, :, 0] = torch.tensor([-env.ring - 0.1, env.ring + 0.1])
    step = env.step(still)
    won, slow = step.outcome["wrestler"].reward_terms[..., :2].unbind(-1)
    assert won.tolist() == [[-2, 2], [2, -2], [0, 0], [0, 0]]
    assert step.world_ended.tolist() == [True, True, True, False]
    assert not slow.any()
    assert not step.world_error.any()

    env._state.time[3] = 1
    step = env.step(still)
    won, slow = step.outcome["wrestler"].reward_terms[..., :2].unbind(-1)
    assert won[3].tolist() == [0, 0]
    assert slow[3].tolist() == [-1, -1]
    assert step.world_ended.tolist() == [False, False, False, True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_physics_on_the_gpu_prints_nothing(tmp_path: Path) -> None:
    pytest.importorskip("mujoco_warp")
    code = (
        "from pathlib import Path; from worldlearner.core import make; import torch;"
        "e = make('walker', 2, {'device': 'cuda'}, Path('.')); e.reset(torch.arange(2).cuda());"
        "motors = e.spec.groups['walker'].action['motors'].size;"
        "e.step({'walker': {'motors': torch.zeros(2, 1, motors).cuda()}})"
    )
    templates.copy("walker", tmp_path / "walker")
    ran = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert (ran.returncode, ran.stdout, ran.stderr) == (0, "", "")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_broken_physics_ends_one_world_and_is_counted(tmp_path: Path, device: str) -> None:
    pytest.importorskip("mujoco")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    env = world("sumo", tmp_path, 3, device=device)
    env.reset(torch.arange(3, device=device))
    env._state.speed = env._state.speed.clone()
    env._state.speed[1] = float("nan")
    step = env.step({"wrestler": {"motors": torch.zeros(3, 2, env.joints, device=device)}})
    assert step.world_error.tolist() == [0, 1, 0]
    assert step.world_ended.tolist() == [False, True, False]
    assert all(v.isfinite().all() for v in step.ready["wrestler"].observation.values())
    if device == "cuda":  # as if there had been no room for a contact
        env.physics._engine._overflow[2] = env.physics._engine._full
    for _ in range(3):  # and the world is well again
        step = env.step({"wrestler": {"motors": torch.zeros(3, 2, env.joints, device=device)}})
        assert not step.world_error.any()


def solve(size: int, walls: set[Square], marks: set[Square], start: Any) -> list[int]:
    """The shortest solution, found by trying everything. Moves are up, down, left and right."""
    ways = [(1, 0), (-1, 0), (0, -1), (0, 1)]
    came: dict[Any, tuple[Any, int]] = {start: (None, -1)}
    waiting = [start]
    for state in waiting:
        (row, column), crates = state
        if crates == marks:
            path: list[int] = []
            while state is not None:
                state, way = came[state]
                path.append(way)
            return path[-2::-1]
        for way, (up, right) in enumerate(ways):
            to, beyond = (row + up, column + right), (row + 2 * up, column + 2 * right)

            def free(square: Square) -> bool:
                return square not in walls and min(square) >= 0 and max(square) < size

            if not free(to) or (to in crates and (not free(beyond) or beyond in crates)):
                continue
            after = (to, crates - {to} | {beyond} if to in crates else crates)
            if after not in came:
                came[after] = state, way
                waiting.append(after)
    raise AssertionError("this level cannot be solved")


def test_every_puzzle_can_be_solved(tmp_path: Path) -> None:
    env = world("crates", tmp_path, 12, size=6)
    env.reset(seeds(0, "puzzles", 12))
    s, size = env._state, 6
    plans: list[list[int]] = []
    for w in range(12):
        walls, marks = (
            {divmod(int(i), size) for i in v[w].nonzero()[:, 0]} for v in (s.wall, s.mark)
        )
        crates = frozenset(divmod(int(i), size) for i in s.crate[w])
        assert len(marks) == len(crates) == 2
        assert not marks & crates
        plans.append(solve(size, walls, marks, (divmod(int(s.player[w, 0]), size), crates)))
    solved, ended = [0] * 12, [False] * 12
    for tick in range(max(map(len, plans))):
        legal = env.legal(env._state)["player"]["move"]
        moves = [
            plan[tick] if tick < len(plan) else int(legal[w, 0].int().argmax())
            for w, plan in enumerate(plans)
        ]
        assert all(ended[w] or bool(legal[w, 0, move]) for w, move in enumerate(moves))
        step = env.step({"player": {"move": torch.tensor(moves)[:, None]}})
        for w in range(12):
            if bool(step.world_ended[w]) and not ended[w]:
                ended[w], solved[w] = True, tick + 1
    assert solved == [len(plan) for plan in plans]


def test_progress_of_rivals_is_recorded(tmp_path: Path) -> None:
    templates.copy("minichess", tmp_path / "minichess")
    settings: dict[str, Any] = presets.config("minichess", tmp_path) | {
        "steps": 1500,
        "checkpoint_every": 1000,
    }
    settings["environment"] |= {"worlds": 16, "settings": {"device": "cpu"}}
    settings["ppo"] |= {"ticks": 32, "epochs": 1, "hidden": [8]}
    run = launch.new(tmp_path / "runs", "a", settings, 0, within=tmp_path)
    launch.train(run)
    measured = [m.step for m in run.metrics() if "player/score_against_random" in m.values]
    assert measured == [512, 1024, 1536]  # at first, and with every Checkpoint


def test_the_village_keeps_count_of_everything(tmp_path: Path) -> None:
    """Goods only come from plants, and are only eaten, traded or given to a child."""
    env, random = world("village", tmp_path, 16), torch.Generator().manual_seed(0)
    ready = env.reset(torch.arange(16))
    rules: Any = sys.modules[type(env).__module__]
    born = died = traded = 0
    for _ in range(400):
        before = env._state
        old = {k: getattr(before, k).clone() for k in ("alive", "food", "wood", "stock", "totals")}
        actions: dict[str, dict[str, torch.Tensor]] = {}
        for name, now in ready.items():
            legal = now.action_mask["do"]
            weight = torch.rand(legal.shape, generator=random)
            weight[..., 3] += 1  # as many children and trades as possible
            weight[..., 2] += 0.5
            move = torch.randint(0, 5, legal.shape[:2], generator=random)
            actions[name] = {"do": weight.where(legal, -1).argmax(-1), "move": move}
        step = env.step(actions)
        now = env._state
        goes_on = ~step.world_ended
        births = (now.totals - old["totals"])[:, 0]
        trades = (now.totals - old["totals"])[:, 1]
        assert bool((births[goes_on] <= 1).all())
        # Nobody appears in a place that was not empty before.
        same = now.alive & old["alive"]
        for name, slots in (("farmer", slice(0, 8)), ("woodcutter", slice(8, 16))):
            stays = (same[:, slots] & goes_on[:, None]).flatten()
            was, here = ready[name].occupant.flatten(), step.ready[name].occupant.flatten()
            assert torch.equal(was[stays], here[stays])
            alive = now.alive[:, slots]
            assert torch.equal(step.ready[name].occupant != EMPTY, alive)
        # A trade moves goods from one to the other and makes none.
        for goods, plants in (("food", slice(0, 10)), ("wood", slice(10, 20))):
            had = (old[goods] * old["alive"]).sum(1) + old["stock"][:, plants].sum(1)
            has = (getattr(now, goods) * old["alive"]).sum(1) + now.stock[:, plants].sum(1)
            most = rules.PLANTS / 20  # what the plants can grow in a tick
            assert bool((has <= had + most + 1e-3)[goes_on].all())
        born, traded = born + int(births[goes_on].sum()), traded + int(trades[goes_on].sum())
        died += int((old["alive"] & ~now.alive)[goes_on].sum())
        ready = step.ready
    assert born > 5 and died > 50 and traded > 20


def test_births_and_deaths_are_drawn_with_an_identity_of_their_own(tmp_path: Path) -> None:
    env, random = world("village", tmp_path, 1), torch.Generator().manual_seed(3)
    source = scene_of(env)
    assert source
    source.watch([0])
    env.reset(torch.zeros(1, dtype=torch.int64))
    kinds = [kind.name for kind in source.description.kinds]
    seen: dict[int, tuple[int, int]] = {}
    deaths = 0
    over = False
    for tick in range(300):
        for _, frame in source.frames()[:1]:  # the second one shows the next episode
            for entity in frame.entity[frame.kind == kinds.index("farmer")].tolist():
                first, last = seen.get(entity, (tick, tick - 1))
                assert last == tick - 1, "somebody came back"
                seen[entity] = first, tick
            deaths += sum(event.name == "died" and event.who >= 0 for event in frame.events)
        if over:
            break
        step = env.step(
            {
                name: {
                    "do": torch.zeros(1, 8, dtype=torch.int64),
                    "move": torch.randint(0, 5, (1, 8), generator=random),
                }
                for name in env.spec.groups
            }
        )
        over = bool(step.world_ended[0])
    assert deaths == 8  # nobody works, so everybody there was at first dies


def test_dice_give_no_child_a_taken_place(tmp_path: Path) -> None:
    env = world("village", tmp_path, 1)
    env.reset(torch.zeros(1, dtype=torch.int64))
    env._state.alive = torch.ones(1, 16, dtype=torch.bool)
    env._state.food = env._state.wood = torch.full((1, 16), 9.0)
    env._state.age = torch.full((1, 16), 100.0)
    assert not bool(env.legal(env._state)["farmer"]["do"][..., 3].any())


@pytest.mark.parametrize("legs", [2, 4, 6, 8])
def test_every_robot_can_be_checked_and_drawn(legs: int, tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    env = world("walker", tmp_path, 2, legs=legs)
    env.reset(torch.arange(2))
    bodies = env.draw(env._state, 0)
    assert sum(body.kind == "foot" for body in bodies) == legs
    lowest = min(body.z for body in bodies if body.kind == "foot")
    assert 0 < lowest < 0.05  # it starts standing on the ground


def test_the_walker_stands_and_can_turn_its_joints(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    env = world("walker", tmp_path, 4, legs=4)
    env.reset(torch.arange(4))
    for _ in range(100):
        env.step({"walker": {"motors": torch.zeros(4, 1, 12)}})
    height = env._state.place[:, 2]
    assert bool(((height > 0.28) & (height < 0.4)).all())
    turned = torch.full((4, 1, 12), 0.5)
    for _ in range(50):
        env.step({"walker": {"motors": turned}})
    reached = env._state.place[:, 7:] / env.reach
    assert bool((reached > 0.1).all())


def test_the_walker_sees_the_same_whichever_way_it_faces(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    env = world("walker", tmp_path, 1)
    env.reset(torch.zeros(1, dtype=torch.int64))
    seen: list[dict[str, torch.Tensor]] = []
    for turn in (0.0, 2.0):
        c, s = torch.tensor(turn / 2).cos(), torch.tensor(turn / 2).sin()
        state = env._state
        state.place = state.place.clone()
        state.place[0, 3:7] = torch.stack([c, c * 0, c * 0, s])
        away = torch.tensor(turn + 0.5)
        state.flag_x, state.flag_y = 3 * away.cos()[None, None], 3 * away.sin()[None, None]
        state.speed = state.speed.clone()
        state.speed[0, :2] = torch.stack([torch.tensor(turn).cos(), torch.tensor(turn).sin()])
        seen.append(env.see(state)["walker"])
    for part in seen[0]:
        assert torch.allclose(seen[0][part], seen[1][part], atol=1e-5), part
    assert seen[0]["balance"][0, 0, 4:7].tolist() == pytest.approx([1, 0, 0], abs=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_walker_moves_alike_on_cpu_and_gpu(tmp_path: Path) -> None:
    pytest.importorskip("mujoco_warp")
    here = world("walker", tmp_path, 8, legs=4)
    there = make("walker", 8, {"device": "cuda", "legs": 4}, tmp_path)
    places: list[torch.Tensor] = []
    for env in (here, there):
        inside: Any = env
        inside.reset(torch.arange(8, device=env.device))
        motors = torch.zeros(8, 1, 12, device=env.device)
        for tick in range(20):
            motors[:, :, ::3] = 0.5 if tick > 5 else 0.0
            inside.step({"walker": {"motors": motors}})
        places.append(inside._state.place.cpu())
    assert torch.allclose(places[0], places[1], atol=0.02)


def test_a_world_without_its_library_says_how_to_get_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "mujoco", None)
    monkeypatch.delitem(sys.modules, "worldlearner.kit.physics", raising=False)
    templates.copy("walker", tmp_path / "walker")
    with pytest.raises(LookupError, match="uv sync --extra physics") as error:
        find("walker", tmp_path)
    assert "world.py" in str(blame(error.value))


def test_ordering_by_dice_is_a_shuffle() -> None:
    zero = torch.zeros(400, dtype=torch.int64)
    order = Dice(torch.arange(400), zero, zero).uniform(0, 1, 5).argsort(1)
    assert torch.equal(order.sort(1).values, torch.arange(5).expand(400, -1))
    assert bool(((order[:, 0, None] == torch.arange(5)).float().mean(0) > 0.12).all())


def kingdoms(place: Path, worlds: int, **settings: Any) -> Any:
    return world("realm", place, worlds, people=80, minutes=2.0, **settings)


def test_the_kingdoms_keep_count_of_everything(tmp_path: Path) -> None:
    env, random = kingdoms(tmp_path, 6), torch.Generator().manual_seed(0)
    ready = env.reset(seeds(0, "realm", 6))["person"]
    house, hall, born, killed, burned = 9, 10, 0, 0, 0
    for _ in range(400):
        s = env._state
        alive, at, side = s.alive.clone(), s.at.clone(), s.side.clone()
        houses, stock = int((s.thing == house).sum()), s.stock.clone()
        allowed = ready.action_mask["do"]
        assert bool(allowed.any(-1).all())
        act = (torch.rand(allowed.shape, generator=random) * allowed).argmax(-1)
        step = env.step({"person": {"do": act}})
        ready, s, on = step.ready["person"], env._state, ~step.world_ended
        # Nobody walks on water or into mountains, or further than one square.
        ground = s.ground.gather(1, s.at)[s.alive]
        assert bool(((ground >= 2) & (ground <= 8)).all())
        stayed = alive & s.alive & ~ready.is_first & on[:, None]
        far = (at % 96 - s.at % 96).abs() + (at // 96 - s.at // 96).abs()
        assert int(far[stayed].max()) <= 1
        # Land and people belong to a kingdom that exists, and nothing is ever owed.
        assert int(s.owner.max()) <= 4 and int(s.side.min()) >= 1
        assert bool((s.stock >= 0).all())
        assert bool(((s.thing == hall).sum(1) <= 4).all())
        spent = (stock - s.stock)[on]
        if int((s.thing == house).sum()) < houses:
            burned += 1
        born += int((ready.is_first & on[:, None]).sum())
        killed += int((alive & ~s.alive & on[:, None]).sum())
        assert bool(spent.isfinite().all())
        assert bool((side[stayed] == s.side[stayed]).float().mean() > 0.5)
    assert born > 20 and killed > 20 and burned > 0


def test_a_kingdom_without_a_hall_belongs_to_the_winner(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 1, kingdoms=2)
    env.reset(seeds(3, "realm", 1))
    s = env._state
    hall = int(((s.thing == 10) & (s.owner == 1))[0].nonzero()[0, 0])
    # Everybody of the second kingdom stands on the first one's hall, and its people are far away.
    s.at = torch.where(s.side == 2, hall, s.at)
    s.alive = s.alive & ((s.side == 2) | (torch.arange(80) < 4))
    away = int(((s.thing == 0) & (s.owner == 1))[0].nonzero()[0, 0])
    s.at = torch.where(s.side == 1, away, s.at)
    s.hall[:] = 0.05
    first = int((s.owner == 1).sum())
    losers = s.alive & (s.side == 1)
    env._survey(s, 4)
    fight = {"person": {"do": torch.where(s.side == 2, 12, 0)}}
    step = env.step(fight)
    out = step.outcome["person"]
    assert first > 0 and bool(step.world_ended[0])  # only one kingdom is left
    lost = list(env.spec.groups["person"].reward_terms).index("lost")
    assert bool((out.reward_terms[..., lost][losers] == -2).all())


def test_wood_that_two_people_counted_on_is_spent_once(tmp_path: Path) -> None:
    env = kingdoms(tmp_path, 1, kingdoms=1)
    env.reset(seeds(0, "realm", 1))
    s = env._state
    s.stock[:] = torch.tensor([20.0, 9.0, 3.0])  # exactly one house
    site = (env._sites(s) & env._soil(s) & (s.thing == 0) & (s.owner == 1))[0].nonzero()[:, 0]
    s.alive = torch.arange(80)[None] < 2
    s.at = torch.where(torch.arange(80)[None] == 0, site[0], site[-1])
    do = torch.zeros(1, 80, dtype=torch.int64)
    do[0, 0], do[0, 1] = 10, 11  # one builds and one plows
    step = env.step({"person": {"do": do}})
    assert float(env._state.stock.min()) >= 0
    assert bool(step.outcome["person"].reward.isfinite().all())


def test_a_world_cannot_take_the_names_that_the_kit_uses() -> None:
    with pytest.raises(TypeError, match="_count: TickWorld uses this name itself"):
        type("Mine", (TickWorld,), {"_count": None})
