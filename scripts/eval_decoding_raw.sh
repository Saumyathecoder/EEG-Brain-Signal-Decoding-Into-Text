#!/bin/sh
set -eu
exec python -m eegtext evaluate "$@"
