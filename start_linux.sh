#!/bin/bash
# Linux: start the program from a terminal with   bash start_linux.sh
DIR="$(cd "$(dirname "$0")" && pwd)"
bash "$DIR/scripts/launcher.sh" start "$@"
