"""Making a world from a template, editing it, and what that does to its Runs."""

import json
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from worldlearner.cli import main
from worldlearner.core import BadConfig, blame, check_dense, conformance, forget, make
from worldlearner.kit import templates
from worldlearner.kit.ticks import Dice
from worldlearner.runs import Run, launch, presets, preview
from worldlearner.scene import scene_of
from worldlearner.server.previews import Previews

QUICK = {"steps": 512, "checkpoint_every": 512, "sample_ticks": 40}
LAW = "s.score = s.score + got"


@pytest.fixture
def place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty folder to work in, which holds the new world `game`."""
    monkeypatch.chdir(tmp_path)
    assert main(["new", "game"]) == 0
    forget("game")
    return tmp_path


def edit(place: Path, before: str, after: str) -> None:
    code = place / "game" / "world.py"
    text = code.read_text(encoding="utf-8")
    assert before in text
    code.write_text(text.replace(before, after, 1), encoding="utf-8")
    forget("game")


def config(place: Path, **more: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {**presets.config("game", place), **QUICK, **more}
    settings["environment"]["worlds"] = 8
    settings["ppo"] |= {"ticks": 32, "epochs": 1, "hidden": [8]}
    return settings


@pytest.mark.parametrize("template", templates.TEMPLATES)
def test_every_template_is_ready_to_use(template: str, tmp_path: Path) -> None:
    templates.copy(template, tmp_path / "fresh")
    settings = preview.saved_settings("fresh", tmp_path)
    if template == "realm":  # its episodes are long, and it has many people
        settings |= {"minutes": 1.0, "people": 80}
    report = preview.check("fresh", tmp_path, settings)
    assert report.ok, report.problems
    assert report.seen["world endings"]
    with pytest.raises(FileExistsError):
        templates.copy(template, tmp_path / "fresh")


@pytest.mark.parametrize("template", templates.TEMPLATES)
def test_every_template_goes_on_live(template: str, tmp_path: Path) -> None:
    if template in ("walker", "sumo"):
        pytest.importorskip("mujoco")
    templates.copy(template, tmp_path / "fresh")
    command = [sys.executable, "-m", "worldlearner", "host", "fresh"]
    host = subprocess.Popen(
        command,
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    assert host.stdin and host.stdout and host.stderr
    host.stdin.write(b'{"do": "speed", "times": 1000}\n')
    written = b""
    while written.count(b"TICK") < 12:
        part = host.stdout.read(1 << 16)
        assert part, host.stderr.read().decode()
        written += part
    host.stdin.close()
    host.stdout.close()
    assert host.wait(20) == 0
    host.stderr.close()


@pytest.mark.parametrize(
    ("before", "after", "tick", "words"),
    [
        (LAW, LAW + "[:, 0]", 1, "tick(): score went from the shape (8, 1) to (8, 8)"),
        ('"hit": -hit.float(), ', "", 1, "rewards of runner are ['closer', 'gem']"),
        (
            '"gem": torch.stack(gem, -1)',
            '"gem": torch.stack(gem, 0)',
            0,
            "runner.gem has the shape",
        ),
        ('Body("gem", gem', 'Body("ruby", gem', 1, ""),
        ("s.x / EDGE,", "s.x / 0.0,", 0, "not a finite number"),
        ("dice.uniform(-2, 2, 1)", "torch.rand(self.num_worlds, 1)", 0, "a second run"),
        ("jumps = (act", "jumps = (acts", 1, "NameError"),
    ],
)
def test_a_mistake_is_named_with_its_tick(
    place: Path, before: str, after: str, tick: int, words: str
) -> None:
    edit(place, before, after)
    if not words:  # only seen when somebody watches
        with pytest.raises(ValueError, match="the scene has no Kind ruby"):
            preview.show("game", place, place / "runs", {}, place / "x.wlreplay")
        return
    first = check_dense(lambda n: make("game", n, {}, place)).problems[0]
    assert first.tick == tick
    assert words in str(first)


def test_a_crash_in_a_world_points_at_its_line(
    place: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit(place, "jumps = (act", "jumps = (acts")
    assert main(["check", "game"]) == 1
    assert re.search(r"tick 1, world.py, line \d+, in tick: NameError", capsys.readouterr().out)
    edit(place, "jumps = (acts", "jumps = = (acts")
    assert main(["train", "game"]) == 1
    assert re.search(r"SyntaxError.*\(world.py, line \d+\)", capsys.readouterr().err)
    assert blame(ValueError("not from a world")) == ""


def test_every_fix_belongs_to_a_message() -> None:
    source = Path(conformance.__file__).read_text(encoding="utf-8")
    fixes: dict[str, str] = vars(conformance)["_FIXES"]
    messages = source.split("_FIXES = {")[1].split("\n}\n", 1)[1].replace("{dtype}", "torch.")
    assert not [part for part in fixes if part not in messages]


def test_settings_of_a_world_are_filled_in_and_checked(place: Path) -> None:
    run = launch.new(place / "runs", "a", config(place), 0)
    assert run.config["environment"]["settings"] == {"gravity": 25.0, "rocks": 3, "device": "cpu"}
    for settings, words in (
        ({"gravty": 1}, "no setting gravty, only gravity"),
        ({"rocks": 1.5}, "rocks must be int"),
        ({"gravity": True}, "gravity must be float"),
    ):
        wrong = config(place)
        wrong["environment"]["settings"] = settings
        with pytest.raises(BadConfig, match=words):
            launch.new(place / "runs", "b", wrong, 0)
    assert len(list((place / "runs").glob("*/run.json"))) == 1


def test_a_run_keeps_the_rules_it_learned(place: Path) -> None:
    run = launch.new(place / "runs", "a", config(place), 0)
    edit(place, "HEARTS = 3", "HEARTS = 4")
    launch.train(run)
    last = run.checkpoints()[-1]
    before = launch.evaluate(run, last, episodes=3)["returns"]
    edit(place, '"hit": -hit.float()', '"hit": -100 * hit.float()')
    assert launch.evaluate(run, last, episodes=3)["returns"] == before

    child = launch.fork(run, last, "b", run.config, 0)
    launch.train(child)
    assert child.code is not None
    assert "HEARTS = 4" in (child.code / "game" / "world.py").read_text(encoding="utf-8")
    copied = run.copy(place / "elsewhere")
    assert launch.evaluate(copied, copied.checkpoints()[-1], episodes=3)["returns"] == before


def test_a_policy_that_does_not_fit_is_refused_before_a_run_is_made(place: Path) -> None:
    run = launch.new(place / "runs", "a", config(place), 0)
    launch.train(run)
    last = run.checkpoints()[-1]
    changed = json.loads(json.dumps(run.config))
    changed["environment"]["settings"]["rocks"] = 5
    with pytest.raises(ValueError, match=r"observation of runner was .*\[3, 3\].*\[5, 3\]"):
        launch.fork(run, last, "b", changed, 0)
    # The same size, but the options mean something else now.
    edit(place, '("left", "stay", "right")', '("right", "stay", "left")')
    with pytest.raises(ValueError, match="action of runner"):
        launch.fork(run, last, "b", run.config, 0)
    assert len(list((place / "runs").glob("*/run.json"))) == 1


def test_a_copied_folder_is_a_world_of_its_own(place: Path) -> None:
    (place / "game").rename(place / "other")
    assert presets.worlds(place) == ["other"]
    assert make("other", 1, {}, place).spec.name == "other"
    with pytest.raises(LookupError, match="no world game here, only cartpole, other"):
        presets.config("game", place)


@pytest.mark.parametrize("name", ["../game", "Game", "", "a b", "cartpole", "game.py", "1st"])
def test_unusable_names_are_refused(name: str, place: Path) -> None:
    before = sorted(place.iterdir())
    assert main(["new", "--", name]) == 1
    with pytest.raises(LookupError):
        make(name or "x", 1, {}, place)
    assert sorted(place.iterdir()) == before


def test_dice_depend_only_on_their_own_world() -> None:
    def roll(seeds: list[int]) -> torch.Tensor:
        zero = torch.zeros(len(seeds), dtype=torch.int64)
        dice = Dice(torch.tensor(seeds), zero, zero)
        return torch.cat([dice.uniform(-1, 1, 1000), dice.whole(4, 1000).float()], 1)

    many = roll([5, 6, 2**62])
    assert torch.equal(roll([6])[0], many[1])
    numbers, whole = many[:, :1000], many[:, 1000:]
    assert -1 <= float(numbers.min()) < -0.98 < 0.98 < float(numbers.max()) < 1
    assert abs(float(numbers.mean())) < 0.05
    counts = torch.stack([(whole == n).float().mean() for n in range(4)])
    assert bool(((counts - 0.25).abs() < 0.04).all())
    assert abs(float(torch.corrcoef(numbers)[0, 1])) < 0.1


def test_a_check_that_nobody_waits_for_stops(place: Path) -> None:
    calls = 0

    def outdated() -> bool:
        nonlocal calls
        calls += 1
        return calls > 5

    with pytest.raises(preview.Outdated):
        preview.check("game", place, {}, outdated)
    assert calls == 6


def test_the_preview_follows_the_code_and_survives_a_hanging_world(place: Path) -> None:
    previews = Previews(place / "runs", place)

    def shown(ready: Callable[[dict[str, Any]], object], **settings: Any) -> dict[str, Any]:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            state = previews.ask("game", settings)
            if state.get("checked") and ready(state):
                return state
            time.sleep(0.05)
        raise AssertionError(f"not shown in time: {state}")  # pyright: ignore[reportPossiblyUnboundVariable]

    try:
        first = shown(lambda s: True)
        assert first["problems"] == []
        assert first["player"]["run"] is None
        assert previews.replay("game", first["replay"]).stat().st_size > 1000
        with pytest.raises(LookupError):
            previews.replay("game", "../../../game/world.py")

        run = launch.new(place / "runs", "a", config(place), 0)
        launch.train(run)
        assert shown(lambda s: s["player"]["run"] == run.id)["defaults"]["rocks"] == 3
        assert "was" in shown(lambda s: s["asked"] == {"rocks": 5}, rocks=5)["player"]["misfit"]

        edit(place, LAW, LAW + " +")
        assert "SyntaxError" in shown(lambda s: s["problems"])["problems"][0]["message"]
        edit(place, LAW + " +", "while True: pass")
        time.sleep(1)  # until the endless loop has begun
        edit(place, "while True: pass", LAW)
        assert shown(lambda s: not s["problems"])["player"]["run"] == run.id
    finally:
        previews.close()


def test_the_new_command_does_not_overwrite(place: Path) -> None:
    edit(place, "HEARTS = 3", "HEARTS = 9")
    assert main(["new", "game"]) == 1
    assert "HEARTS = 9" in (place / "game" / "world.py").read_text(encoding="utf-8")


def test_train_finds_worlds_by_name(place: Path) -> None:
    changes = [f"--set={k}={json.dumps(v)}" for k, v in QUICK.items()]
    assert main(["train", "game", *changes, "--set=environment.worlds=4"]) == 0
    (folder,) = (place / "runs").glob("*-game-*")
    assert Run(folder).replays()


def test_an_evaluation_says_what_random_actions_earn(place: Path) -> None:
    run = launch.new(place / "runs", "a", config(place), 0)
    launch.train(run)
    last = run.checkpoints()[-1]
    plain = launch.evaluate(run, last, episodes=6)
    result = launch.evaluate(run, last, episodes=6, compare=True)
    assert result["returns"] == plain["returns"]
    assert plain["compared"] == {}
    for found in (launch.summary(result), *result["compared"].values()):
        runner = found["runner"]
        assert sum(runner["terms"].values()) == pytest.approx(runner["return"], abs=1e-4)
    drawn = launch.evaluate(run, last, episodes=6, sample=True, compare=True)
    assert drawn["compared"]["random"] == result["compared"]["random"]
    assert launch.summary(drawn) == result["compared"]["sampled"]


def test_a_world_can_be_seen_from_above(place: Path) -> None:
    edit(place, "dimensions=2,", 'dimensions=2, seen_from="above",')
    env = make("game", 1, {}, place)
    source = scene_of(env)
    assert source
    source.watch([0])
    env.reset(torch.zeros(1, dtype=torch.long))
    ((_, frame),) = source.frames()
    gem = list(frame.kind).index(4)
    assert frame.rotation[gem].tolist() == pytest.approx([0.9239, 0, 0, 0.3827], abs=1e-3)
    assert source.description.kinds[4].color == "gold"
    edit(place, 'color="gold"', 'color="golden"')
    with pytest.raises(ValueError, match="gem cannot be 'golden'"):
        make("game", 1, {}, place)


def test_the_guide_knows_every_template(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["guide"]) == 0
    said = capsys.readouterr().out
    assert all(f"    {name}  " in said for name in templates.TEMPLATES)
