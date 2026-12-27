"""The Studio's HTTP interface.

It can start processes, so every request to /api must carry the token that was made when the server
started. Requests that a web page elsewhere could cause are refused as well: the Host must be this
computer, which stops DNS rebinding, and an Origin must be the Studio's own.
"""

import hmac
import math
import re
import secrets
import shlex
import socket
import subprocess
import sys
import webbrowser
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, cast

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from worldlearner import runs
from worldlearner.kit import templates
from worldlearner.runs import Run, Status, experiment, live, looks, presets, saves
from worldlearner.runs.jobs import Jobs, Refused

from .previews import Previews
from .sessions import Sessions

STATIC = Path(__file__).parent / "static"
LOCAL = ("127.0.0.1", "localhost")

HEADERS = {
    # The page may load only its own files and talk only to this server.
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; "
    "connect-src 'self' blob:; "  # pictures inside 3D models
    "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

type Handler = Callable[[Request], Awaitable[Response]]


class Guard:
    """Lets a request through only if it comes from the Studio on this computer."""

    def __init__(self, app: ASGIApp, token: str, origins: tuple[str, ...]) -> None:
        self._app, self._token, self._origins = app, token, origins

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and (refusal := self._refusal(Request(scope))):
            await refusal(scope, receive, send)
        elif scope["type"] != "websocket":  # there are none yet, so nobody should open one

            async def send_safely(message: Message) -> None:
                if message["type"] == "http.response.start":
                    MutableHeaders(scope=message).update(HEADERS)
                await send(message)

            await self._app(scope, receive, send_safely)

    def _refusal(self, request: Request) -> Response | None:
        if request.url.hostname not in LOCAL:
            return _error("this server only answers to its own computer", 403)
        origin = request.headers.get("origin")
        if origin is not None and origin != str(request.base_url).rstrip("/"):  # noqa: SIM102
            if origin not in self._origins:
                return _error("this request came from another site", 403)
        if request.url.path.startswith("/api/"):
            given = request.headers.get("authorization", "").removeprefix("Bearer ")
            if not hmac.compare_digest(given.encode(), self._token.encode()):
                return _error("the session token is missing or wrong", 401)
        return None


def _error(text: str, status: int) -> Response:
    return JSONResponse({"error": text}, status)


def make_app(
    root: Path, token: str, *, within: Path | None = None, origins: tuple[str, ...] = ()
) -> Starlette:
    """`within` holds the world folders, by default the current folder does.

    `origins` are other addresses that may use this server, such as one for development.
    """
    within = (within or Path.cwd()).absolute()
    jobs, previews, sessions = Jobs(root, within), Previews(root, within), Sessions(root, within)

    def run_of(request: Request) -> Run:
        run = request.path_params["run"]
        if run not in {entry.id for entry in runs.entries(root)}:
            raise LookupError(f"there is no Run {run}")
        return Run(root / run)

    def listing(_: Request) -> Any:
        return {"runs": [entry._asdict() for entry in runs.entries(root)], "jobs": jobs.list()}

    def known_worlds(_: Request) -> Any:
        found = {name: _world(name, within) for name in presets.worlds(within)}
        known = {name: {"config": config} for name, config in presets.PRESETS.items()}
        return {"worlds": found | known, "templates": templates.TEMPLATES}

    def new_world(_: Request, given: Mapping[str, Any]) -> Any:
        name = presets.free_name(_need(given, "name", str))
        templates.copy(_need(given, "template", str), within / name)
        return _world(name, within)

    def world_of(request: Request) -> str:
        world = request.path_params["world"]
        if not presets.is_world(world, within):
            raise LookupError(f"there is no world {world}")
        return world

    def model(request: Request) -> Any:
        """Models of a world, or of all worlds if it has none of its own."""
        world, name = request.path_params["world"], request.path_params["name"]
        found = looks.models(within, world if presets.is_world(world, within) else "")
        if name not in found:
            raise LookupError(f"there is no model {name}")
        return FileResponse(found[name], media_type="model/gltf-binary")

    async def new_model(request: Request) -> Response:
        size = request.headers.get("content-length", "")
        if not size.isdecimal() or int(size) > looks.MOST:
            return _error(f"a model can have {looks.MOST // 2**20} MB at most", 413)
        content, name = await request.body(), request.path_params["name"]
        return await _respond(lambda: {"name": looks.add(within, name, content)})

    def wear(request: Request, given: Mapping[str, Any]) -> Any:
        world, look = world_of(request), given.get("look")
        if look is not None and not isinstance(look, dict):
            raise ValueError("look must be an object, or null")
        looks.wear(within / world, _need(given, "kind", str), cast("dict[str, Any] | None", look))
        return _world(world, within)

    def preview(request: Request, given: Mapping[str, Any]) -> Any:
        settings = given.get("settings", {})
        if not isinstance(settings, dict):
            raise ValueError("settings must be an object")
        return previews.ask(world_of(request), cast("dict[str, Any]", settings))

    def preview_replay(request: Request) -> Any:
        path = previews.replay(world_of(request), request.path_params["name"])
        return FileResponse(path, media_type="application/octet-stream")

    def play(request: Request, given: Mapping[str, Any]) -> Any:
        """Let a world go on live, with the agents of a Checkpoint if `run` names one.

        With `saved`, a saved world goes on instead.
        """
        if given.get("saved"):
            name = _need(given, "saved", str)
            known = {one["id"]: one["world"] for one in saves.entries(root)}
            if name not in known:
                raise LookupError(f"there is no saved world {name}")
            return {"id": sessions.start(known[name], "", {}, 0, name)}
        settings, by = given.get("settings", {}), ""
        if not isinstance(settings, dict):
            raise ValueError("settings must be an object")
        world = _need(given, "world", str)
        if given.get("run"):
            run, step = _need(given, "run", str), _need(given, "step", int)
            if run not in {entry.id for entry in runs.entries(root)}:
                raise LookupError(f"there is no Run {run}")
            by = f"{run}@{step}"
        elif world not in presets.worlds(within):
            raise LookupError(f"there is no world {world}")
        seed = _need(given, "seed", int)
        return {"id": sessions.start(world, by, cast("dict[str, Any]", settings), seed)}

    def watch(request: Request) -> Any:
        stream = sessions.stream(request.path_params["id"])
        return StreamingResponse(stream, media_type="application/octet-stream")

    def tell(request: Request, given: Mapping[str, Any]) -> Any:
        sessions.tell(request.path_params["id"], given)
        return {}

    def end(request: Request, _: Mapping[str, Any]) -> Any:
        """Returns once the world is saved, if it was worth it."""
        sessions.end(request.path_params["id"])
        return {}

    def save(request: Request, given: Mapping[str, Any]) -> Any:
        return {"id": sessions.save(request.path_params["id"], _need(given, "world", str))}

    def saved(_: Request) -> Any:
        return saves.entries(root)

    def unsave(request: Request, _: Mapping[str, Any]) -> Any:
        saves.remove(root, request.path_params["id"])
        return {}

    def one(request: Request) -> Any:
        run = run_of(request)
        return {
            "id": run.id,
            "name": run.name,
            "created": run.created,
            "seed": run.seed,
            "status": run.status(),
            "parent": run.parent._asdict() if run.parent else None,
            "config": run.config,
            "provenance": run.provenance,
            "world": run.world,
            "code": _code_state(run, within),
            "events": run.events(),
            "checkpoints": [checkpoint.step for checkpoint in run.checkpoints()],
            "evaluations": run.evaluations(),
            "ratings": run.ratings(),
            "replays": [_replay(path) for path in run.replays()],
        }

    def metrics(request: Request) -> Any:
        """Each metric as its own list. A gap is null, which is all that JSON allows."""
        rows = run_of(request).metrics()
        names = sorted({name for row in rows for name in row.values})
        series: dict[str, list[float | None]] = {}
        for name in names:
            values = (row.values.get(name, math.nan) for row in rows)
            series[name] = [value if math.isfinite(value) else None for value in values]
        return {"steps": [row.step for row in rows], "series": series}

    def replay(request: Request) -> Any:
        name = request.path_params["name"]
        for path in run_of(request).replays():
            if path.name == name:
                return FileResponse(path, media_type="application/octet-stream")
        raise LookupError(f"there is no replay {name}")

    def train(request: Request, given: Mapping[str, Any]) -> Any:
        preset = _need(given, "preset", str)
        presets.config(preset, within)  # says so if there is none
        return {"id": jobs.train(preset, *_common(given))}

    def fork(request: Request, given: Mapping[str, Any]) -> Any:
        step = _need(given, "step", int)
        return {"id": jobs.fork(run_of(request).id, step, *_common(given))}

    def resume(request: Request, _: Mapping[str, Any]) -> Any:
        run = run_of(request)
        if (status := run.status()) in (Status.RUNNING, Status.FINISHED):
            raise runs.Unavailable(f"{run.id} is {status}")
        return {"id": jobs.resume(run.id)}

    def live_pieces(request: Request, given: Mapping[str, Any]) -> Any:
        """What a world in training did last. Asking keeps it coming."""
        run = run_of(request)
        if run.status() is not Status.RUNNING:
            return {"pieces": []}
        return {"pieces": live.ask(run.folder, _need(given, "after", int))}

    def live_piece(request: Request) -> Any:
        """A piece, or nothing if it is gone: they do not outlive the training."""
        try:
            found = live.piece(run_of(request).folder, request.path_params["name"]).read_bytes()
        except (LookupError, FileNotFoundError):
            found = b""
        return Response(found, media_type="application/octet-stream")

    def stop(request: Request, _: Mapping[str, Any]) -> Any:
        run_of(request).ask_to_stop()
        return {}

    def evaluate(request: Request, given: Mapping[str, Any]) -> Any:
        episodes, record = _need(given, "episodes", int), _need(given, "record", int)
        if not 1 <= episodes <= 10_000 or not 0 <= record <= 100:
            raise ValueError("episodes must be 1 to 10,000, and record 0 to 100")
        step, seed = _need(given, "step", int), _need(given, "seed", int)
        against = rival(given["against"]) if given.get("against") else ""
        run = run_of(request).id
        return jobs.evaluate(run, step, episodes, seed, record, against).describe()

    def rate(request: Request, given: Mapping[str, Any]) -> Any:
        games, others = _need(given, "games", int), given.get("others", [])
        if not 2 <= games <= 1000:
            raise ValueError("games must be 2 to 1,000")
        if not isinstance(others, list):
            raise ValueError("others must be a list")
        met = [rival(who) for who in cast("list[Any]", others)]
        return jobs.rate(run_of(request).id, games, met).describe()

    def experiments(_: Request) -> Any:
        return [experiment.standing(path) for path in experiment.experiments(root)[:20]]

    def new_experiment(_: Request, given: Mapping[str, Any]) -> Any:
        """Go on with the experiment `id`, or start one that tries the values in `vary`."""
        if given.get("id"):
            wanted = _need(given, "id", str)
            if wanted not in {path.stem for path in experiment.experiments(root)}:
                raise LookupError(f"there is no experiment {wanted}")
            return {"id": jobs.experiment(wanted, {}, 1, {})}
        world, vary = _need(given, "world", str), cast("dict[str, Any]", _need(given, "vary", dict))
        presets.config(world, within)  # says so if there is none
        if not vary or not all(
            isinstance(v, list) and len(cast("list[Any]", v)) for v in vary.values()
        ):
            raise ValueError("vary must hold a list of values for each setting")
        changes, name, seeds = _common({**given, "seed": given.get("seeds")})
        return {"id": jobs.experiment(world, vary, seeds, changes, name or "")}

    def assist(_: Request) -> Any:
        """How to let an AI assistant use this folder: the program to start, and its arguments."""
        folders = [f"--folder={within}", f"--root={root.absolute()}"]
        arguments = ["-m", "worldlearner", "mcp", *folders]
        whole = [sys.executable, *arguments]
        line = subprocess.list2cmdline(whole) if sys.platform == "win32" else shlex.join(whole)
        return {"command": sys.executable, "args": arguments, "line": line}

    def rival(who: Any) -> str:
        """Checked here, because it becomes an argument of a command."""
        if not isinstance(who, str):
            raise ValueError("an opponent must be a name")
        run, at, step = who.rpartition("@")
        if at and run in {entry.id for entry in runs.entries(root)} and step.isdecimal():
            return who
        if not at and re.fullmatch(r"[A-Za-z]\w*", who):
            return who
        raise LookupError(f"there is no opponent {who}")

    one_run = "/api/runs/{run}"
    routes: list[Route | Mount] = [
        Route("/api/runs", _answer(listing)),
        Route("/api/runs", _change(train), methods=["POST"]),
        Route("/api/worlds", _answer(known_worlds)),
        Route("/api/worlds", _change(new_world), methods=["POST"]),
        Route("/api/worlds/{world}/models/{name}", _answer(model)),
        Route("/api/worlds/{world}/looks", _change(wear), methods=["POST"]),
        Route("/api/models/{name}", new_model, methods=["POST"]),
        Route("/api/worlds/{world}/preview", _change(preview), methods=["POST"]),
        Route("/api/worlds/{world}/preview/{name}", _answer(preview_replay)),
        Route("/api/experiments", _answer(experiments)),
        Route("/api/experiments", _change(new_experiment), methods=["POST"]),
        Route("/api/assist", _answer(assist)),
        Route("/api/play", _change(play), methods=["POST"]),
        Route("/api/play/{id}", _answer(watch)),
        Route("/api/play/{id}", _change(tell), methods=["POST"]),
        Route("/api/play/{id}/end", _change(end), methods=["POST"]),
        Route("/api/play/{id}/save", _change(save), methods=["POST"]),
        Route("/api/saved", _answer(saved)),
        Route("/api/saved/{id}/remove", _change(unsave), methods=["POST"]),
        Route(one_run, _answer(one)),
        Route(one_run + "/metrics", _answer(metrics)),
        Route(one_run + "/replays/{name}", _answer(replay)),
        Route(one_run + "/live", _change(live_pieces), methods=["POST"]),
        Route(one_run + "/live/{name}", _answer(live_piece)),
        Route(one_run + "/fork", _change(fork), methods=["POST"]),
        Route(one_run + "/resume", _change(resume), methods=["POST"]),
        Route(one_run + "/stop", _change(stop), methods=["POST"]),
        Route(one_run + "/evaluate", _change(evaluate), methods=["POST"]),
        Route(one_run + "/rate", _change(rate), methods=["POST"]),
    ]
    if STATIC.is_dir():
        routes.append(Mount("/", StaticFiles(directory=STATIC, html=True)))
    else:
        routes.append(Route("/", _not_built))
    app = Starlette(routes=routes)
    app.add_middleware(Guard, token=token, origins=origins)
    return app


def _world(name: str, within: Path) -> dict[str, Any]:
    folder = str(within / name)
    try:
        return {
            "folder": folder,
            "config": presets.config(name, within),
            "looks": looks.worn(within / name),
            "models": looks.versions(within, name),
        }
    except ValueError as error:
        return {"folder": folder, "config": {}, "error": str(error)}


def _code_state(run: Run, within: Path) -> str:
    """Whether the world still has the rules that this Run learned."""
    if run.code is None:
        return "installed"
    kept = next(iter(run.code.iterdir()))
    now = within / kept.name
    if not now.is_dir():
        return "gone"
    same = all(
        (now / path.relative_to(kept)).is_file()
        and (now / path.relative_to(kept)).read_bytes() == path.read_bytes()
        for path in kept.rglob("*.py")
    )
    return "same" if same else "changed"


async def _not_built(_: Request) -> Response:
    return PlainTextResponse("The interface is not built: npm install && npm run build in studio/")


def _replay(path: Path) -> dict[str, Any]:
    step, label, world = path.stem.split("-")
    return {"name": path.name, "step": int(step), "label": label, "world": int(world)}


def _need[T](given: Mapping[str, Any], name: str, kind: type[T]) -> T:
    value = given.get(name)
    if not isinstance(value, kind) or isinstance(value, bool):
        raise ValueError(f"{name} must be given as {kind.__name__}")
    return value


def _common(given: Mapping[str, Any]) -> tuple[Mapping[str, Any], str | None, int]:
    changes = given.get("changes", {})
    if not isinstance(changes, dict):
        raise ValueError("changes must be an object")
    name = _need(given, "name", str) if given.get("name") else None
    return cast("dict[str, Any]", changes), name, _need(given, "seed", int)


async def _respond(work: Callable[[], Any]) -> Response:
    """Do blocking work in a thread, and turn what can go wrong into an answer."""
    try:
        result = await run_in_threadpool(work)
    except LookupError as error:
        return _error(str(error.args[0]), 404)
    except (FileExistsError, Refused, runs.Unavailable, runs.Damaged) as error:
        return _error(str(error), 409)
    except ValueError as error:
        return _error(str(error), 400)
    return result if isinstance(result, Response) else JSONResponse(result)


def _answer(work: Callable[[Request], Any]) -> Handler:
    async def handle(request: Request) -> Response:
        return await _respond(lambda: work(request))

    return handle


def _change(work: Callable[[Request, Mapping[str, Any]], Any]) -> Handler:
    async def handle(request: Request) -> Response:
        body = await request.body()
        try:
            given: object = await request.json() if body else {}
        except ValueError:
            return _error("the request is not JSON", 400)
        if not isinstance(given, dict):
            return _error("the request must be a JSON object", 400)
        settings = cast("dict[str, Any]", given)
        return await _respond(lambda: work(request, settings))

    return handle


def serve(root: Path, *, port: int = 0, browser: bool = True, world: str = "") -> None:
    """Run until Ctrl+C. Training that was started goes on afterwards. `world` is shown first."""
    token = secrets.token_urlsafe(24)
    with socket.socket() as listening:
        listening.bind(("127.0.0.1", port))
        listening.listen()  # from here on a browser waits instead of being refused
        # After the #, so that the browser sends the token to nobody and no log shows it.
        query = f"?world={world}" if world else ""
        address = f"http://127.0.0.1:{listening.getsockname()[1]}/{query}#{token}"
        print(address, flush=True)
        if browser:
            webbrowser.open(address)
        config = uvicorn.Config(
            make_app(root, token), log_level="warning", timeout_graceful_shutdown=2
        )
        uvicorn.Server(config).run([listening])
