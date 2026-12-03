#!/bin/bash
# Usage:  ./run_sorting.sh run          (or setup / detect / gripper, plus --auto)
# Runs sort_blocks.py with sudo (needed for the RealSense on macOS) and retries the intermittent
# camera start-up failure. It retries ONLY when the robot was never connected (.robot_active absent),
# so a crash during a pick is never restarted automatically.
cd "$(dirname "$0")" || exit 1
PY="$(which python3)"
rm -f .robot_active
for i in 1 2 3 4 5 6; do
  sudo "$PY" sort_blocks.py "$@"
  code=$?
  if [ $code -eq 75 ] || [ $code -eq 139 ] || [ $code -eq 134 ]; then
    if [ -e .robot_active ]; then
      echo "The program crashed after connecting to the robot - NOT restarting automatically."
      exit $code
    fi
    echo "Camera did not start (attempt $i of 6). Retrying in 5 s..."
    sleep 5
    continue
  fi
  exit $code
done
echo "Camera still not starting. Unplug it, plug it back in and run again."
exit 1
