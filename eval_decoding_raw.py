"""Command alias for python -m eegtext evaluate."""

import sys

from eegtext.__main__ import main

if __name__ == "__main__":
    main(["evaluate", *sys.argv[1:]])
