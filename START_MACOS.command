#!/bin/bash
# macOS: double-click to start the program (first run: right-click -> Open, see 00_START_HERE.txt).
DIR="$(cd "$(dirname "$0")" && pwd)"
bash "$DIR/scripts/launcher.sh" start "$@"
code=$?
echo
read -r -p "Натисніть Enter, щоб закрити це вікно… " _
exit $code
