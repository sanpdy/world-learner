"""Lets `python -m worldlearner` stand in for `wl`."""

import sys

from worldlearner.cli import main

if __name__ == "__main__":
    sys.exit(main())
