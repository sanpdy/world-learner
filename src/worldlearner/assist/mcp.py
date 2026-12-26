"""Offers the tools to any assistant that speaks the Model Context Protocol, over standard input
and output: a JSON-RPC message on each line."""

import json
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from typing import IO, Any, cast

from .tools import ABOUT, Toolbox

MODERN = "2026-07-28"
"""In this version of the protocol every request says by itself which version it speaks."""
LEGACY = "2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"
"""Older ones begin with a handshake. What is used here is the same in all of them."""
_META = "io.modelcontextprotocol/"
_UNKNOWN, _WRONG, _BROKEN, _VERSION = -32601, -32602, -32700, -32022
_LASTING = {"ttlMs": 3_600_000, "cacheScope": "private"}


def serve(tools: Toolbox, given: IO[str], said: IO[str]) -> None:
    """Answer until the input ends."""
    writing = threading.Lock()

    def send(number: Any, **message: Any) -> None:
        with writing:
            said.write(json.dumps({"jsonrpc": "2.0", "id": number, **message}) + "\n")
            said.flush()

    def refuse(number: Any, code: int, text: str, **more: Any) -> None:
        send(number, error={"code": code, "message": text, **more})

    def use(number: Any, wanted: Mapping[str, Any], modern: bool) -> None:
        try:
            text, worked = tools.use(str(wanted.get("name")), wanted.get("arguments") or {})
        except Exception as error:  # the connection must outlive a mistake in here
            text, worked = f"{type(error).__name__}: {error}", False
        result = {"content": [{"type": "text", "text": text}], "isError": not worked}
        send(number, result=_finished(result, modern))

    # Checking a world takes a while, and meanwhile another tool may be used.
    with ThreadPoolExecutor(4) as pool:
        for line in given:
            if not line.strip():
                continue
            try:
                message: Any = json.loads(line)
            except json.JSONDecodeError:
                refuse(None, _BROKEN, "this is not JSON")
                continue
            if not isinstance(message, dict):
                continue
            request = cast("dict[str, Any]", message)
            method, number = request.get("method"), request.get("id")
            if number is None or method is None:
                continue  # a notification, or an answer to something that was never asked
            wanted = cast("dict[str, Any]", request.get("params") or {})
            about = cast("dict[str, Any]", wanted.get("_meta") or {})
            version = about.get(f"{_META}protocolVersion")
            if version not in (None, MODERN, *LEGACY):
                known: dict[str, Any] = {"supported": [MODERN, *LEGACY], "requested": version}
                refuse(number, _VERSION, "Unsupported protocol version", data=known)
            elif method == "tools/call" and wanted.get("name") in tools.tools:
                pool.submit(use, number, wanted, version is not None)
            elif method == "tools/call":
                refuse(number, _WRONG, f"there is no tool {wanted.get('name')}")
            elif (result := _simple(tools, str(method), wanted)) is not None:
                send(number, result=_finished(result, version is not None))
            else:
                refuse(number, _UNKNOWN, f"{method} is not offered")


def _finished(result: dict[str, Any], modern: bool) -> dict[str, Any]:
    if not modern:
        return result
    return {"resultType": "complete", **result, "_meta": {f"{_META}serverInfo": _me()}}


def _me() -> dict[str, str]:
    return {"name": "worldlearner", "version": metadata.version("worldlearner")}


def _simple(tools: Toolbox, method: str, wanted: Mapping[str, Any]) -> dict[str, Any] | None:
    match method:
        case "server/discover":
            found: dict[str, Any] = {"supportedVersions": [MODERN], "capabilities": {"tools": {}}}
            return {**found, "instructions": ABOUT, **_LASTING}
        case "initialize":
            asked = wanted.get("protocolVersion")
            return {
                "protocolVersion": asked if asked in LEGACY else LEGACY[0],
                "capabilities": {"tools": {}},
                "serverInfo": _me(),
                "instructions": ABOUT,
            }
        case "ping":
            return {}
        case "tools/list":
            offered = [
                {
                    "name": tool.name,
                    "description": tool.about,
                    "inputSchema": tool.schema,
                    "annotations": {"readOnlyHint": not tool.changes, "openWorldHint": False},
                }
                for tool in tools.tools.values()
            ]
            return {"tools": offered, **_LASTING}
        case _:
            return None
