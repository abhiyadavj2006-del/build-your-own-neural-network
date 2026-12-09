#!/bin/bash
# all_trainings_watchdog.sh -- DETECTOR ONLY for all three trainings
# (GAN v4, GPT LR-decay, Letters cont10). Prints one status line per
# training: ALIVE (running), DEAD (died mid-run, relaunch needed) or
# DONE (finished normally, do NOT relaunch). It NEVER launches anything
# itself: shell-launched trainers get reaped after ~20 min (observed
# 2026-12-08). Only a runtime-tracked background exec launch survives,
# so the cron agent relaunches with background:true when this script
# reports DEAD. Never start a second process: check first.
set -u
cd /home/hatch/workspace/neural-network || exit 1

# --- GAN: DONE when the per-epoch checkpoint says 10/10 epochs ---
gan_status="DEAD"
if [ -f data/gan_v4_checkpoint.json ] && python3 -c "
import json, sys
d = json.load(open('data/gan_v4_checkpoint.json'))
sys.exit(0 if d.get('epochs_done', 0) >= 10 else 1)
" 2>/dev/null; then
  gan_status="DONE"
elif pgrep -f "[p]ython3 -u benchmarks/run_gan_v4.py --train-n 60000" >/dev/null; then
  gan_status="ALIVE"
fi
echo "GAN: $gan_status"

# --- GPT: DONE when it plateau/cap-stopped (a 'stop reason:' line after
# the last RESUMED in its log) or its checkpoint hit the 2000-step cap.
# A dead process with no stop reason means it died mid-run -> DEAD. ---
gpt_status="DEAD"
if pgrep -f "[p]ython3 -u benchmarks/run_gpt_lrdecay.py" >/dev/null; then
  gpt_status="ALIVE"
elif python3 -c "
import json, sys
d = json.load(open('data/gpt_lrdecay_checkpoint.json'))
sys.exit(0 if d.get('steps_done', 0) >= 2000 else 1)
" 2>/dev/null; then
  gpt_status="DONE"
elif python3 -c "
import sys
lines = open('benchmarks/gpt_lrdecay.log', errors='replace').read().splitlines()
idx = max([i for i, l in enumerate(lines) if 'RESUMED' in l], default=-1)
tail = lines[idx + 1:] if idx >= 0 else lines
sys.exit(0 if any('stop reason:' in l for l in tail) else 1)
" 2>/dev/null; then
  gpt_status="DONE"
fi
echo "GPT: $gpt_status"

# --- Letters: DONE when its checkpoint says 10/10 epochs. The run
# never overwrites the shipped model (save guard), it only saves the
# checkpoint, so DONE here means training finished, not shipped. ---
letters_status="DEAD"
if [ -f data/emnist/letter_checkpoint.json ] && python3 -c "
import json, sys
d = json.load(open('data/emnist/letter_checkpoint.json'))
sys.exit(0 if d.get('epochs_done', 0) >= 10 else 1)
" 2>/dev/null; then
  letters_status="DONE"
elif pgrep -f "[p]ython3 -u benchmarks/run_emnist_letters.py" >/dev/null; then
  letters_status="ALIVE"
fi
echo "LETTERS: $letters_status"

# Exit 1 if anything is DEAD (cron agent relaunches), else 0.
if [ "$gan_status" = "DEAD" ] || [ "$gpt_status" = "DEAD" ] || [ "$letters_status" = "DEAD" ]; then
  exit 1
fi
exit 0
