#!/bin/bash
# Wait until every listed file exists (or timeout seconds pass); print which are present.
# Usage: wait_files.sh <timeout_s> <file>...
T=$1; shift; t0=$(date +%s)
while :; do
  missing=0; for f in "$@"; do [[ -e "$f" ]] || missing=$((missing+1)); done
  (( missing == 0 )) && { echo "ALL PRESENT $(date '+%T')"; break; }
  (( $(date +%s) - t0 > T )) && { echo "TIMEOUT $(date '+%T'): $missing missing"; break; }
  sleep 30
done
for f in "$@"; do [[ -e "$f" ]] && echo "ok  $f" || echo "--  $f"; done
