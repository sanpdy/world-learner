import contextlib
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("starlette")
pytest.importorskip("gymnasium")

import anyio
from starlette.testclient import TestClient
from test_looks import glb

from worldlearner.kit import templates
from worldlearner.runs import Run, Status
from worldlearner.scene import Replay
from worldlearner.server import make_app
from worldlearner.server.previews import Previews
from worldlearner.server.sessions import Sessions

TOKEN = "a-token"
HERE = "http://127.0.0.1:8000"
SMALL = {"steps": 512, "checkpoint_every": 256, "ppo.epochs": 1, "ppo.hidden": [8]}


class Api:
    """The answers are any JSON, so their types are not checked."""

    def __init__(self, root: Path) -> None:
        self._http: Any = _client(root)

    def get(self, path: str, **more: Any) -> Any:
        return self._http.get(path, **more)

    def post(self, path: str, **more: Any) -> Any:
        return self._http.post(path, **more)


def test_a_world_is_played_live_and_ends_when_nobody_watches(tmp_path: Path) -> None:
    templates.copy("runner", tmp_path / "game")
    api = Api(tmp_path)
    assert api.post("/api/play", json={"world": "nowhere", "seed": 0}).status_code == 404
    sessions = Sessions(tmp_path / "runs", tmp_path)
    first = sessions.start("game", "", {}, 0)

    async def watch(session: str, enough: int) -> bytes:
        seen = b""
        async with contextlib.aclosing(sessions.stream(session)) as stream:
            async for part in stream:
                seen += part
                if seen.count(b"TICK") >= enough:
                    sessions.tell(session, {"do": "speed", "times": 50})
                    break
        return seen

    assert anyio.run(watch, first, 3).startswith(b"WLREPLAY")
    with pytest.raises(LookupError, match="has stopped"):
        sessions.tell(first, {"do": "go"})
    # A mistake in the settings reaches whoever wanted to watch.
    second = sessions.start("game", "", {"rocks": 500}, 0)
    assert b"FAIL" in (said := anyio.run(watch, second, 1)) and b"rocks can be 1 to 20" in said


def test_a_live_world_is_saved_listed_and_deleted(tmp_path: Path) -> None:
    templates.copy("runner", tmp_path / "game")
    api, sessions = Api(tmp_path), Sessions(tmp_path / "runs", tmp_path)
    assert api.get("/api/saved").json() == []
    first = sessions.start("game", "", {"rocks": 3}, 7)
    name = sessions.save(first, "game")
    sessions.end(first)
    (saved,) = api.get("/api/saved").json()
    assert (saved["id"], saved["world"], saved["settings"]["rocks"]) == (name, "game", 3)
    # It goes on without being told anything else.
    again = sessions.start("game", "", {}, 0, name)
    assert sessions.save(again, "game") != name
    sessions.end(again)
    with pytest.raises(LookupError, match="has stopped"):
        sessions.save(again, "game")
    assert {one["seed"] for one in api.get("/api/saved").json()} == {7}
    assert api.post("/api/play", json={"world": "game", "saved": "x"}).status_code == 404
    assert api.post("/api/saved/x/remove", json={}).status_code == 404
    assert api.post(f"/api/saved/{name}/remove", json={}).status_code == 200
    assert name not in {one["id"] for one in api.get("/api/saved").json()}


def _client(root: Path) -> TestClient:
    return TestClient(
        make_app(root / "runs", TOKEN, within=root),
        base_url=HERE,
        headers={"Authorization": f"Bearer {TOKEN}"},
    )


def wait_for(ready: Callable[[], object], seconds: float = 60) -> None:
    deadline = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < deadline, "it did not happen in time"
        time.sleep(0.05)


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 200),
        ({"Origin": HERE}, 200),
        ({"Authorization": ""}, 401),
        ({"Authorization": "Bearer wrong"}, 401),
        ({"Origin": "https://example.com"}, 403),
        ({"Origin": "http://127.0.0.1:9999"}, 403),
        ({"Origin": "null"}, 403),
        ({"Host": "example.com"}, 403),
        ({"Host": "127.0.0.1.example.com:8000"}, 403),
    ],
)
def test_only_the_studio_on_this_computer_is_answered(
    tmp_path: Path, headers: dict[str, str], status: int
) -> None:
    api = Api(tmp_path)
    assert api.get("/api/runs", headers=headers).status_code == status
    body = {"preset": "nothing", "seed": 0}
    expected = 404 if status == 200 else status
    assert api.post("/api/runs", headers=headers, json=body).status_code == expected
    assert {path.name for path in tmp_path.iterdir()} <= {"index.sqlite"}


def test_a_run_is_trained_evaluated_and_forked(tmp_path: Path) -> None:
    api = Api(tmp_path)
    given = {"preset": "cartpole", "seed": 3, "name": "from the Studio", "changes": SMALL}
    run = api.post("/api/runs", json=given).json()["id"]
    wait_for(lambda: api.get(f"/api/runs/{run}").json()["status"] == "finished")

    about = api.get(f"/api/runs/{run}").json()
    assert (about["name"], about["seed"], about["checkpoints"]) == (given["name"], 3, [0, 256, 512])
    assert about["config"]["ppo"]["hidden"] == [8]
    assert [r["label"] for r in about["replays"]] == ["sample"] * 3
    assert about["world"]["groups"]["agent"]["reward_terms"] == ["reward"]
    history = api.get(f"/api/runs/{run}/metrics").json()
    assert history["steps"] == [256, 512]
    assert len(history["series"]["agent/value_loss"]) == 2

    contents = api.get(f"/api/runs/{run}/replays/{about['replays'][0]['name']}").content
    (tmp_path / "x").write_bytes(contents)
    with Replay(tmp_path / "x") as replay:
        assert replay.about["run"] == run

    # Nothing is live any more, and asking for a piece that has just gone is no mistake.
    assert api.post(f"/api/runs/{run}/live", json={"after": -1}).json() == {"pieces": []}
    late = api.get(f"/api/runs/{run}/live/000000-000000000000-000000.wlreplay")
    assert (late.status_code, late.content) == (200, b"")

    body = {"step": 512, "episodes": 4, "seed": 0, "record": 1}
    job = api.post(f"/api/runs/{run}/evaluate", json=body).json()
    assert job["command"].startswith(f"wl evaluate {run} --checkpoint=512")
    fork = {"step": 256, "seed": 0, "changes": {"reward_weights.reward": 2.0, "steps": 256}}
    child = api.post(f"/api/runs/{run}/fork", json=fork).json()["id"]
    wait_for(lambda: api.get(f"/api/runs/{run}").json()["evaluations"])
    wait_for(lambda: api.get(f"/api/runs/{child}").json()["status"] == "finished")
    assert api.get(f"/api/runs/{child}").json()["parent"]["step"] == 256
    wait_for(lambda: {j["state"] for j in api.get("/api/runs").json()["jobs"]} == {"finished"})
    assert {r["id"] for r in api.get("/api/runs").json()["runs"]} == {run, child}

    assert api.post(f"/api/runs/{run}/resume").status_code == 409
    assert api.post(f"/api/runs/{run}/stop").status_code == 409


def test_rivals_play_matches_and_are_rated(tmp_path: Path) -> None:
    templates.copy("duel", tmp_path / "duel")
    api = Api(tmp_path)
    small = SMALL | {"environment.worlds": 8, "environment.settings.seconds": 1}
    given = {"preset": "duel", "seed": 0, "changes": small | {"ppo.ticks": 16}}
    run = api.post("/api/runs", json=given).json()["id"]
    path = f"/api/runs/{run}"
    wait_for(lambda: api.get(path).json()["status"] == Status.FINISHED)
    about = api.get(path).json()
    assert about["world"]["scripted"] == ["novice", "brawler", "expert"]
    assert about["world"]["groups"]["fighter"]["rivals"] == "won"
    assert about["ratings"] is None
    assert [entry["world"] for entry in api.get("/api/runs").json()["runs"]] == ["duel"]

    body = {"step": about["checkpoints"][-1], "episodes": 4, "seed": 0, "record": 0}
    for wrong in ("--root=/", "nobody@1", f"{run}@x", 3):
        answer = api.post(f"{path}/evaluate", json=body | {"against": wrong})
        assert answer.status_code in (400, 404), wrong
    assert api.post(f"{path}/evaluate", json=body | {"against": f"{run}@0"}).status_code == 200
    assert api.post(f"{path}/rate", json={"games": 1}).status_code == 400
    assert api.post(f"{path}/rate", json={"games": 2, "others": [f"{run}@0"]}).status_code == 200
    wait_for(lambda: api.get(path).json()["evaluations"] and api.get(path).json()["ratings"])
    about = api.get(path).json()
    assert about["evaluations"][0]["against"] == "duel at 0"
    assert about["ratings"]["players"][0] == {
        "name": "random",
        "run": None,
        "step": None,
        "rating": 0.0,
    }


def test_mistakes_are_explained(tmp_path: Path) -> None:
    api = Api(tmp_path)
    new: dict[str, Any] = {"preset": "cartpole", "seed": 0}
    cases: list[tuple[str, Any, int, str]] = [
        ("", {**new, "changes": {"ppo.rte": 1}}, 409, "no setting ppo.rte"),
        ("", {**new, "changes": {"--root": "x"}}, 409, "not the name of a setting"),
        ("", {"preset": "cartpole"}, 400, "seed must be given"),
        ("", {**new, "seed": True}, 400, "seed must be given"),
        ("", [], 400, "JSON object"),
        ("/nothing/stop", {}, 404, "no Run nothing"),
    ]
    for path, body, status, text in cases:
        answer = api.post(f"/api/runs{path}", json=body)
        assert (answer.status_code, text in answer.text) == (status, True), answer.text


def test_names_cannot_leave_the_folder_of_runs(tmp_path: Path) -> None:
    (tmp_path / "secret").write_text("secret")
    api = Api(tmp_path / "runs")
    for path in ("/api/runs/..%2Fsecret", "/api/runs/../secret", "/..%2F..%2Fsecret"):
        answer = api.get(path)
        assert answer.status_code == 404
        assert "secret" not in answer.text.replace("..%2Fsecret", "").replace("../secret", "")


def test_a_world_is_made_and_shown(tmp_path: Path) -> None:
    api = Api(tmp_path)
    assert "runner" in api.get("/api/worlds").json()["templates"]
    new = {"name": "game", "template": "runner"}
    made = api.post("/api/worlds", json=new).json()
    assert Path(made["folder"]) == tmp_path / "game"
    assert api.post("/api/worlds", json=new).status_code == 409
    assert api.post("/api/worlds", json={**new, "name": "../x"}).status_code == 400
    assert api.post("/api/worlds", json={**new, "template": "x", "name": "y"}).status_code == 404
    assert api.post("/api/worlds/..%2Fgame/preview", json={}).status_code in (404, 405)

    changes = {"steps": 256, "environment.worlds": 4, "sample_ticks": 10}
    given = {"preset": "game", "seed": 0, "changes": changes}
    run = api.post("/api/runs", json=given).json()["id"]
    wait_for(lambda: api.get(f"/api/runs/{run}").json()["status"] == "finished")
    assert api.get(f"/api/runs/{run}").json()["code"] == "same"
    (tmp_path / "game" / "training.json").write_text("{")
    listed = api.get("/api/worlds").json()["worlds"]["game"]
    assert "training.json" in listed["error"]
    with (tmp_path / "game" / "world.py").open("a") as code:
        code.write("# more")
    assert api.get(f"/api/runs/{run}").json()["code"] == "changed"


def test_a_world_wears_models(tmp_path: Path) -> None:
    api = Api(tmp_path)
    api.post("/api/worlds", json={"name": "game", "template": "runner"})
    content = glb()
    assert api.post("/api/models/gem.glb", content=content).status_code == 200
    assert api.post("/api/models/bad.glb", content=b"nothing").status_code == 400
    shown = api.get("/api/worlds").json()["worlds"]["game"]
    assert list(shown["models"]) == ["gem"]
    assert api.get("/api/worlds/game/models/gem").content == content
    assert api.get("/api/worlds/game/models/none").status_code == 404
    assert api.get("/api/worlds/game/models/..%2Fgem").status_code == 404
    chosen = {"kind": "rock", "look": {"model": "gem", "scale": 2}}
    after = api.post("/api/worlds/game/looks", json=chosen).json()
    assert after["looks"]["rock"]["scale"] == 2
    assert api.post("/api/worlds/game/looks", json={**chosen, "look": 3}).status_code == 400
    after = api.post("/api/worlds/game/looks", json={"kind": "rock", "look": None}).json()
    assert after["looks"] == {}


def test_an_experiment_is_started_and_shown(tmp_path: Path) -> None:
    api = Api(tmp_path)
    api.post("/api/worlds", json={"name": "game", "template": "runner"})
    changes = {"steps": 256, "environment.worlds": 4, "sample_ticks": 5}
    given = {"world": "game", "vary": {"ppo.rate": [0.001, 0.0003]}, "seeds": 1, "changes": changes}
    started = api.post("/api/experiments", json=given).json()["id"]
    wait_for(lambda: api.get("/api/experiments").json()[0]["state"] == "finished")
    (found,) = api.get("/api/experiments").json()
    assert found["id"] == started and len(found["rows"]) == 2
    assert len(api.get("/api/runs").json()["runs"]) == 2

    wrong = {**given, "vary": {"environment.settings.rocks": [999]}}
    refused = api.post("/api/experiments", json=wrong)
    assert refused.status_code >= 400 and "rocks can be 1 to 20" in refused.text
    assert api.post("/api/experiments", json={**given, "vary": {}}).status_code == 400
    assert api.post("/api/experiments", json={**given, "world": "x"}).status_code == 404
    assert api.post("/api/experiments", json={"id": "../x"}).status_code == 404
    line = api.get("/api/assist").json()["line"]
    assert "worldlearner mcp" in line and str(tmp_path) in line


def test_training_goes_on_when_the_server_is_killed(tmp_path: Path) -> None:
    server = subprocess.Popen(
        [sys.executable, "-m", "worldlearner", "studio", "--no-browser", f"--root={tmp_path}"],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert server.stdout is not None
    address, token = server.stdout.readline().strip().split("/#")

    def ask(path: str, body: bytes | None = None) -> str:
        headers = {"Authorization": f"Bearer {token}"}
        request = urllib.request.Request(address + path, body, headers)
        with urllib.request.urlopen(request, timeout=60) as answer:
            return answer.read().decode()

    try:
        with pytest.raises(urllib.error.HTTPError, match="401"):
            urllib.request.urlopen(address + "/api/runs", timeout=60)
        long = b'{"preset": "cartpole", "seed": 0, "changes": {"steps": 100000000}}'
        run = Run(tmp_path / ask("/api/runs", long).split('"')[3])
        wait_for(lambda: len(run.metrics()) > 3)
    finally:
        server.kill()
        server.communicate()
    seen = len(run.metrics())
    wait_for(lambda: len(run.metrics()) > seen + 20)
    assert run.status() is Status.RUNNING
    run.ask_to_stop()
    wait_for(lambda: run.status() is Status.STOPPED)


def test_two_studios_do_not_show_each_other_s_previews(tmp_path: Path) -> None:
    for world in ("one", "two"):
        templates.copy("runner", tmp_path / world)
    code = tmp_path / "two" / "world.py"
    text = code.read_text(encoding="utf-8")
    code.write_text(text.replace("HEARTS = 3", "HEARTS = 5"), encoding="utf-8")
    both = {world: Previews(tmp_path / "runs", tmp_path) for world in ("one", "two")}
    try:
        for world, studio in both.items():
            wait_for(lambda s=studio, w=world: s.ask(w, {}).get("checked"))
        shown = [studio.ask(world, {})["replay"] for world, studio in both.items()]
        hearts: list[float] = []
        for (world, studio), name in zip(both.items(), shown, strict=True):
            with Replay(studio.replay(world, name)) as replay:
                runner = replay.description.kinds[3]
                hearts.append(runner.values[0].high)
        assert hearts == [3, 5]
    finally:
        for studio in both.values():
            studio.close()
