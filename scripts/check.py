"""Run every check that must pass before a change is merged: `uv run scripts/check.py`."""

import os
import subprocess
import sys

CHECKS = {
    "format": ["ruff", "format", "--check", "."],
    "lint": ["ruff", "check", "."],
    "types": ["pyright"],
    "tests": ["pytest"],
}


def main() -> int:
    # The checks only read the source, so they can run at the same time.
    running = {
        name: subprocess.Popen(
            [sys.executable, "-m", *command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        for name, command in CHECKS.items()
    }
    failed: list[str] = []
    for name, process in running.items():
        output, _ = process.communicate()
        if process.returncode:
            failed.append(name)
            print(f"--- {name}", flush=True)
            # Raw bytes: the Windows console encoding cannot print everything the tools report.
            sys.stdout.buffer.write(output)
            sys.stdout.flush()
            if "GITHUB_ACTIONS" in os.environ:
                # The log is only for those who sign in, but such a note is for everybody.
                end = output.decode(errors="replace").strip()[-3000:]
                end = end.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
                note = f"::error title={name}::{end}\n"
                sys.stdout.buffer.write(note.encode())
                sys.stdout.flush()
    print("failed: " + ", ".join(failed) if failed else "all checks passed")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
