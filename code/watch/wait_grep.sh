#!/bin/bash
# wait_grep.sh <timeout_s> <pattern> <file>...  : wait until every file contains the fixed string, then report.
T=$1; P=$2; shift 2
end=$(( $(date +%s) + T ))
while :; do
  missing=0
  for f in "$@"; do grep -qF -- "$P" "$f" 2>/dev/null || missing=$((missing+1)); done
  (( missing == 0 )) && break
  (( $(date +%s) >= end )) && break
  sleep 30
done
date '+%F %T'
for f in "$@"; do grep -qF -- "$P" "$f" 2>/dev/null && echo "ok $f" || echo "-- $f"; done
