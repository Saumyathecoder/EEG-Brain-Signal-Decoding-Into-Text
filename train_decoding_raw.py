"""Command alias for python -m eegtext train."""

import sys

from eegtext.__main__ import main

if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
