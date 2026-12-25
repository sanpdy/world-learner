"""A program that speaks the protocol of adapters/engine.py, in the place of a game engine.

In each world a counter starts at its seed's last digit and goes up by 1 or 2, for two agents. The
episode is over at 20, or cut off after 8 ticks. The camera shows the counter in red, and in blue
which world and agent it is.
"""

import json
import math
import os
import socket
import struct
import sys

import numpy as np

SLOTS, HIGH, WIDE, LIMIT = 2, 2, 3, 8
BREAK = os.environ.get("SMALL_ENGINE_BREAK", "")

ABOUT = {
    "name": "Small",
    "max_ticks": LIMIT,
    "numbers": [["counter", 0, 20]],
    "groups": {
        "pair": {
            "slots": SLOTS,
            "observation": {
                "eye": {"cameras": ["A", "B"], "width": WIDE, "height": HIGH},
                "count": {"size": 2, "low": 0, "high": 30},
            },
            "action": {"add": {"options": ["one", "two"]}, "lean": {"size": 3}},
            "reward_terms": ["done", "lean"],
        }
    },
}
SCENE = {
    "dimensions": 3,
    "seconds_per_tick": 0.1,
    "low": [0, 0, 0],
    "high": [1, 1, 1],
    "kinds": [
        {"name": "Ball", "shapes": [["sphere", [1], [0, 0, 0]]], "values": [], "color": "red"}
    ],
    "numbers": [["counter", 0, 20]],
    "follow": "",
}


def main() -> None:
    port, worlds = int(sys.argv[1]), int(sys.argv[2])
    if BREAK == "start":
        sys.exit("the engine has no wheels")
    line = socket.create_connection(("127.0.0.1", port))

    def send(kind: int, payload: bytes) -> None:
        line.sendall(struct.pack("<IB", len(payload) + 1, kind) + payload)

    def read(count: int) -> bytes:
        got = b""
        while len(got) < count:
            more = line.recv(count - len(got))
            if not more:
                sys.exit()
            got += more
        return got

    hello = {
        "protocol": 2 if BREAK == "protocol" else 1,
        "token": "wrong" if BREAK == "token" else os.environ["WORLDLEARNER_TOKEN"],
        "about": ABOUT,
        "frames_per_second": 60,
        "scene": SCENE,
        "renderer": "Small",
        "renderer_is_cpu": BREAK == "slow",
    }
    send(0, json.dumps(hello).encode())

    seeds = np.zeros(worlds, np.int64)
    episode, tick, count = (np.zeros(worlds, np.int64) for _ in range(3))

    def see() -> bytes:
        cells = worlds * SLOTS
        columns = math.ceil(math.sqrt(cells))
        atlas = np.zeros((math.ceil(cells / columns) * HIGH, columns * WIDE, 3), np.uint8)
        for cell in range(cells):
            down, right = cell // columns * HIGH, cell % columns * WIDE
            atlas[down : down + HIGH, right : right + WIDE, 0] = count[cell // SLOTS]
            atlas[down + 1, right + 2, 2] = 100 + cell % SLOTS  # only the last corner
        both = np.stack([count, tick], 1).repeat(SLOTS, 0).astype("<f4")
        if BREAK == "nan" and tick.max() > 2:
            both[0] = np.nan
        return atlas.tobytes() + both.tobytes()

    def frames(which: list[int], final: np.ndarray) -> list[bytes]:
        return [
            struct.pack("<7i", w, episode[w], tick[w], int(final[w]), 1, 0, 0)
            + struct.pack("<8f", count[w], 0, 0, 1, 0, 0, 0, count[w])
            for w in which
        ]

    def joined(shown: list[bytes]) -> bytes:
        return struct.pack("<I", len(shown)) + b"".join(shown)

    while True:
        message = read(struct.unpack("<I", read(4))[0])
        n = struct.unpack_from("<I", message, 1)[0]
        watched = np.frombuffer(message, "<i4", n, 5).tolist()
        rest = message[5 + 4 * n :]
        if message[0] == 10:
            seeds[:] = np.frombuffer(rest, "<i8")
            episode[:] = tick[:] = 0
            count[:] = seeds % 10
            send(2, see() + joined(frames(watched, np.zeros(worlds, np.int64))))
            continue
        add = np.frombuffer(rest, "<i4", worlds * SLOTS).reshape(worlds, SLOTS)
        lean = np.frombuffer(rest, "<f4", offset=add.nbytes).reshape(worlds, SLOTS, 3)
        count += 1 + add.max(1)
        tick += 1
        if BREAK == "crash" and tick.max() > 2:
            print("out of fuel", flush=True)
            sys.exit(1)
        if BREAK == "fail" and tick.max() > 2:
            send(1, b"the road ends here")
            sys.exit(1)
        over = count >= 20
        late = (tick >= LIMIT) & ~over
        rewards = np.stack([over[:, None].repeat(SLOTS, 1), lean.sum(2)], 2).astype("<f4")
        out = over.astype("u1").tobytes() + late.astype("u1").tobytes() + rewards.tobytes() + see()
        ended = over | late
        shown = frames(watched, ended)
        if ended.any():
            episode[ended] += 1
            tick[ended] = 0
            count[ended] = (seeds + episode)[ended] % 10
            out += see()
            shown += frames([w for w in watched if ended[w]], np.zeros(worlds, np.int64))
        send(2, out + joined(shown) + (b"?" if BREAK == "long" else b""))


if __name__ == "__main__":
    main()
