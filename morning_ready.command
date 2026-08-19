#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${ROOT_DIR}"

echo "Starting morning-ready flow..."
echo

/bin/bash "${ROOT_DIR}/run_morning_ready.sh"
RC=$?

echo
if [[ "${RC}" -eq 0 ]]; then
  echo "Morning-ready flow finished."
else
  echo "Morning-ready flow finished with status ${RC}."
fi
echo "Log: ${ROOT_DIR}/logs/morning_ready_latest.log"
echo
read -r -p "Press Enter to close..."

exit "${RC}"
