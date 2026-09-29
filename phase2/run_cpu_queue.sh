#!/usr/bin/env bash
# CPU queue for phase2 (plan §4): Part 1 runs -> Part 2 sweeps -> ensembles -> text channel.
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
mkdir -p phase2/logs
{
  echo "[queue] start $(TZ=Asia/Kolkata date)"
  uv run python phase2/scripts/p1_run.py --jobs 12 > phase2/logs/p1_run.log 2>&1 &
  P1=$!
  uv run python phase2/scripts/p2_run.py --stage sweeps --jobs 12 > phase2/logs/p2_sweeps.log 2>&1
  echo "[queue] sweeps exit $? $(TZ=Asia/Kolkata date)"
  wait $P1
  echo "[queue] part1 exit $? $(TZ=Asia/Kolkata date)"
  uv run python phase2/scripts/p2_run.py --stage ensemble --jobs 22 > phase2/logs/p2_ensemble.log 2>&1
  echo "[queue] ensemble exit $? $(TZ=Asia/Kolkata date)"
  uv run python phase2/scripts/p2_run.py --stage text --jobs 22 > phase2/logs/p2_text.log 2>&1
  echo "[queue] text exit $? $(TZ=Asia/Kolkata date)"
  echo "[queue] end $(TZ=Asia/Kolkata date)"
} > phase2/logs/cpu_queue.log 2>&1
touch phase2/logs/cpu_queue.done
