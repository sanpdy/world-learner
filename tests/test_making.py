"""Making worlds and experiments quickly: ready rules, experiments, and assistants."""

import io
import json
import random
import time
from pathlib import Path
from typing import Any

import pytest
import torch

from worldlearner.assist import Toolbox, mcp
from worldlearner.cli import main
from worldlearner.core import Telling, make, seeds
from worldlearner.kit import blocks, templates
from worldlearner.runs import Run, Status, experiment, launch, presets
from worldlearner.runs.look import look

QUICK = {"steps": 256, "environment.worlds": 4, "sample_ticks": 5}


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    templates.copy("runner", tmp_path / "game")
    return tmp_path


def quick(world: str, folder: Path, **more: Any) -> dict[str, Any]:
    return presets.changed(presets.config(world, folder), {**QUICK, **more})


def test_the_nearest_things_are_found_as_a_loop_would() -> None:
    dice = random.Random(3)
    x, y = (torch.tensor([[dice.uniform(-5, 5) for _ in range(4)]] * 2) for _ in range(2))
    of_x, of_y, worth = (
        torch.tensor([[dice.uniform(-5, 5) for _ in range(6)] for _ in range(2)]) for _ in range(3)
    )
    wanted = torch.tensor([dice.random() < 0.4 for _ in range(48)]).view(2, 4, 6)
    seen = blocks.nearest(3, x, y, of_x, of_y, wanted, worth, scale=5.0)
    assert seen.shape == (2, 4, 3, 3)
    for w in range(2):
        for a in range(4):
            things = [
                ((of_x[w, t] - x[w, a]).item(), (of_y[w, t] - y[w, a]).item(), worth[w, t].item())
                for t in range(6)
                if wanted[w, a, t]
            ]
            things.sort(key=lambda one: one[0] ** 2 + one[1] ** 2)
            rows = [(right / 5, up / 5, much) for right, up, much in things[:3]]
            rows += [(0.0, 0.0, 0.0)] * (3 - len(rows))
            assert torch.allclose(seen[w, a], torch.tensor(rows), atol=1e-5)
    # More are asked for than there are.
    assert blocks.nearest(9, x, y, of_x, of_y, wanted).shape == (2, 4, 9, 2)


def test_one_of_many_gets_a_thing() -> None:
    at = torch.tensor([[2, 2, 0, 2, 1]])
    wants = torch.tensor([[False, True, True, True, False]])
    assert blocks.first_come(at, wants, 3).tolist() == [[False, True, True, False, False]]
    luck = torch.tensor([[0.0, 0.9, 0.5, 0.1, 0.0]])
    assert blocks.lucky(at, wants, 3, luck).tolist() == [[False, False, True, True, False]]


def test_newborns_get_the_free_slots() -> None:
    wants = torch.tensor([[True, False, True, False, True], [False] * 5])
    free = torch.tensor([[False, True, False, True, False], [True] * 5])
    born, parent = blocks.newcomers(wants, free)
    assert born.tolist() == [[False, True, False, True, False], [False] * 5]
    assert (parent[0, 1], parent[0, 3]) == (0, 2)  # the third parent finds no room
    assert blocks.had(born, parent).tolist() == [[True, False, True, False, False], [False] * 5]


def test_nobody_steps_off_the_board() -> None:
    x, y = torch.tensor([[0, 3]]), torch.tensor([[0, 2]])
    ways = torch.tensor([[blocks.WAYS.index((-1, 1)), blocks.WAYS.index((1, -1))]])
    assert [part.tolist() for part in blocks.stepped(x, y, ways, 4, 3)] == [[[0, 3]], [[1, 1]]]


def test_a_world_tells_what_happened(folder: Path) -> None:
    world = make("game", 64, {}, folder)
    assert isinstance(world, Telling)
    world.reset(seeds(0, "here", 64))
    still = {"move": torch.ones(64, 1).long(), "jump": torch.zeros(64, 1).long()}
    hits = 0
    for _ in range(150):
        world.step({"runner": still})
        hits += int(world.happened["runner"]["hit"].sum())
    assert hits > 0 and set(world.figures(0)) == {"score"}


def test_a_world_is_tested_without_training(folder: Path) -> None:
    templates.copy("duel", folder / "fight")
    alone = launch.test("game", presets.config("game", folder), episodes=8, within=folder)
    assert set(alone["players"]) == {"random"} and not alone.get("won")
    fight = launch.test("fight", presets.config("fight", folder), episodes=32, within=folder)
    assert {"random", "expert"} <= set(fight["players"])
    assert fight["won"]


def test_values_are_read_as_they_are_typed() -> None:
    assert experiment.values("0.001, 3") == [0.001, 3]
    assert experiment.values("tanh, elu") == ["tanh", "elu"]
    assert experiment.values("[64], [64, 64]") == [[64], [64, 64]]
    with pytest.raises(ValueError, match="no values"):
        experiment.values(" ")


def test_an_experiment_is_stopped_continued_and_ranked(folder: Path) -> None:
    root, config = folder / "runs", quick("game", folder)
    vary = {"ppo.rate": [0.001, 0.0003]}
    path = experiment.plan(root, "game", config, vary, seeds=2, within=folder)
    trained: list[str] = []

    def train(run: Run) -> Status:
        trained.append(run.id)
        assert experiment.standing(path)["state"] == "running"
        return launch.train(run, stop=lambda: len(trained) == 2)

    assert not experiment.carry_out(path, train, within=folder)
    halfway = experiment.standing(path)
    assert (halfway["state"], halfway["done"], halfway["count"]) == ("interrupted", 1, 4)
    assert not halfway["advice"]

    assert experiment.carry_out(path, train, within=folder)
    # The finished one was not trained again, and the one that was stopped went on.
    assert len(trained) == 5 and len(set(trained)) == 4 and trained[1] == trained[2]
    end = experiment.standing(path)
    assert (end["state"], end["done"]) == ("finished", 4)
    means = [row["groups"]["runner"]["mean"] for row in end["rows"]]
    assert means == sorted(means, reverse=True) and end["advice"]
    assert {len(row["runs"]) for row in end["rows"]} == {2}
    rates = {Run(root / run).config["ppo"]["rate"] for row in end["rows"] for run in row["runs"]}
    assert rates == {0.001, 0.0003}

    # One that ended just before it was measured is only measured.
    about = json.loads(path.read_text("utf-8"))
    about["trials"][0]["groups"] = None
    path.write_text(json.dumps(about), "utf-8")
    assert experiment.standing(path)["state"] == "interrupted"
    assert experiment.carry_out(path, train, within=folder)
    assert len(trained) == 5 and experiment.standing(path)["rows"] == end["rows"]


@pytest.mark.parametrize(
    ("vary", "seeds", "message"),
    [
        ({"environment.settings.rocks": [3, 999]}, 1, "rocks can be 1 to 20"),
        ({"ppo.nothing": [1]}, 1, "nothing"),
        ({"ppo.rate": [0.1] * 101}, 2, "200 are the most"),
        ({"ppo.rate": [0.1]}, 0, "at least one seed"),
        ({}, 1, "needs a setting"),
    ],
)
def test_a_mistake_stops_an_experiment_before_it_starts(
    folder: Path, vary: dict[str, list[Any]], seeds: int, message: str
) -> None:
    with pytest.raises((ValueError, LookupError), match=message):
        experiment.plan(folder / "runs", "game", quick("game", folder), vary, seeds=seeds)
    assert not (folder / "runs").exists()


def test_a_world_is_described_in_words(folder: Path) -> None:
    text = look("game", presets.config("game", folder), folder, moments=2)
    assert text.count("\nTick ") == 2 and "end of the episode" in text
    assert "rock, 3:" in text and "hearts 3" in text
    templates.copy("realm", folder / "land")
    small = {"minutes": 0.5, "columns": 32, "rows": 24, "people": 40, "kingdoms": 2}
    config = quick("land", folder, **{f"environment.settings.{k}": v for k, v in small.items()})
    map_ = look("land", config, folder, moments=1, limit=20)
    assert "The layer ground" in map_ and "kingdom " in map_


def test_the_commands_tell_what_was_tried(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    few = [f"--set={name}={value}" for name, value in QUICK.items()]
    assert main(["try", "game", "--vary", "ppo.rate=0.001,0.0003", *few]) == 0
    name = capsys.readouterr().out.splitlines()[0]
    assert (folder / "runs" / ".experiments" / f"{name}.json").exists()
    assert main(["tried", "last"]) == 0
    assert "rate=0.0003" in capsys.readouterr().out
    assert main(["test", "game", "--episodes", "4"]) == 0
    assert "random: 4 episodes" in capsys.readouterr().out


def test_an_assistant_makes_a_world_and_trains_it(tmp_path: Path) -> None:
    box = Toolbox(tmp_path, tmp_path / "runs")

    def use(tool: str, **given: Any) -> str:
        said, worked = box.use(tool, given)
        assert worked, said
        return said

    assert "THE PARTS OF world.py" in use("guide")
    assert "none yet" in use("worlds")
    use("new_world", name="game", template="runner")
    assert "HEARTS = 3" in use("read_file", world="game")
    use("edit_file", world="game", old="HEARTS = 3", new="HEARTS = 5")
    code = (tmp_path / "game" / "world.py").read_text("utf-8")
    assert "HEARTS = 5" in code
    (kept,) = (tmp_path / "runs" / ".before" / "game").iterdir()
    assert kept.read_text("utf-8") == code.replace("HEARTS = 5", "HEARTS = 3")
    assert "no problems found" in use("check", world="game")
    assert "hearts 5" in use("look", world="game", moments=1)

    run = use("train", world="game", changes=QUICK).split()[0]
    deadline = time.monotonic() + 60
    while "finished" not in use("progress", run=run):
        assert time.monotonic() < deadline
        time.sleep(0.2)
    assert run in use("progress")
    assert "random" in use("evaluate", run=run, episodes=4)

    started = use("try_values", world="game", vary={"ppo.rate": [0.001, 0.002]}, changes=QUICK)
    assert "4 Runs" in started
    while "finished" not in use("tried", experiment="last"):
        assert time.monotonic() < deadline + 60
        time.sleep(0.5)


@pytest.mark.parametrize(
    ("tool", "given", "message"),
    [
        ("read_file", {"world": "game", "file": "../secret.txt"}, "is not the name"),
        ("read_file", {"world": "../game"}, "there is no world"),
        ("write_file", {"world": "game", "file": "run.sh", "text": ""}, "is not the name"),
        ("write_file", {"world": "game", "file": "training.json", "text": "{"}, "Expecting"),
        ("edit_file", {"world": "game", "old": "s", "new": ""}, "must be there once"),
        ("edit_file", {"world": "game", "old": "", "new": "x"}, "must be there once"),
        ("new_world", {"name": "../x", "template": "runner"}, "name"),
        ("new_world", {"name": "game", "template": "runner"}, "exists"),
        ("evaluate", {"run": "--help"}, "is not the name of a Run"),
        ("evaluate", {"run": "last"}, "Run"),
        ("test", {"world": "game", "episodes": "many"}, "of the type integer"),
        ("test", {"world": "game", "speed": 1}, "does not take speed"),
        ("test", {}, "needs world"),
        ("train", {"world": "game", "changes": {"ppo.nothing": 1}}, "nothing"),
        ("dance", {}, "there is no tool dance"),
    ],
)
def test_the_mistakes_of_an_assistant_are_explained(
    folder: Path, tool: str, given: dict[str, Any], message: str
) -> None:
    (folder / "secret.txt").write_text("secret")
    before = (folder / "game" / "world.py").read_bytes()
    said, worked = Toolbox(folder, folder / "runs").use(tool, given)
    assert not worked and message in said, said
    assert (folder / "game" / "world.py").read_bytes() == before
    assert not (folder / "x").exists()


def test_an_assistant_does_not_follow_links_out_of_a_world(folder: Path) -> None:
    (folder / "secret.txt").write_text("secret")
    try:
        (folder / "game" / "notes.txt").symlink_to(folder / "secret.txt")
    except OSError:
        pytest.skip("links need more rights here")
    said, worked = Toolbox(folder, folder / "runs").use(
        "read_file", {"world": "game", "file": "notes.txt"}
    )
    assert not worked and "a link" in said


def talk(folder: Path, *messages: dict[str, Any] | str) -> dict[Any, dict[str, Any]]:
    lines = [m if isinstance(m, str) else json.dumps({"jsonrpc": "2.0", **m}) for m in messages]
    said = io.StringIO()
    mcp.serve(Toolbox(folder, folder / "runs"), io.StringIO("\n".join(lines)), said)
    answers = [json.loads(line) for line in said.getvalue().splitlines()]
    assert all(answer["jsonrpc"] == "2.0" for answer in answers)
    return {answer["id"]: answer for answer in answers}


def test_assistants_with_a_handshake_are_served(tmp_path: Path) -> None:
    hello = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "x"}}
    call: dict[str, Any] = {"name": "worlds", "arguments": {}}
    said = talk(
        tmp_path,
        {"id": 1, "method": "initialize", "params": hello},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": call},
        {"id": 4, "method": "tools/call", "params": {"name": "read_file", "arguments": {}}},
        {"id": 5, "method": "tools/call", "params": {"name": "dance"}},
        {"id": 6, "method": "ping"},
        {"id": 7, "method": "resources/list"},
        "{oops",
        "[1]",
    )
    assert said[1]["result"]["protocolVersion"] == "2025-06-18"
    tools = {tool["name"]: tool for tool in said[2]["result"]["tools"]}
    assert tools["edit_file"]["inputSchema"]["required"] == ["world", "old", "new"]
    assert tools["check"]["annotations"]["readOnlyHint"]
    assert "Templates:" in said[3]["result"]["content"][0]["text"]
    assert said[4]["result"]["isError"]  # so that the assistant reads it and tries again
    assert said[5]["error"]["code"] == -32602
    assert said[6]["result"] == {}
    assert said[7]["error"]["code"] == -32601
    assert said[None]["error"]["code"] == -32700
    assert len(said) == 8


def test_assistants_without_a_handshake_are_served(tmp_path: Path) -> None:
    def about(version: str) -> dict[str, Any]:
        return {
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": version,
                "io.modelcontextprotocol/clientCapabilities": {},
            }
        }

    said = talk(
        tmp_path,
        {"id": "a", "method": "server/discover", "params": about(mcp.MODERN)},
        {"id": "b", "method": "tools/call", "params": {**about(mcp.MODERN), "name": "guide"}},
        {"id": "c", "method": "tools/list", "params": about("1900-01-01")},
    )
    found = said["a"]["result"]
    assert found["supportedVersions"] == [mcp.MODERN] and found["resultType"] == "complete"
    assert {"ttlMs", "cacheScope", "capabilities", "instructions"} <= set(found)
    assert said["b"]["result"]["resultType"] == "complete" and not said["b"]["result"]["isError"]
    assert said["c"]["error"]["code"] == -32022
    assert said["c"]["error"]["data"]["requested"] == "1900-01-01"
