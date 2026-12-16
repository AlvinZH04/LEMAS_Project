#!/bin/bash
# exec "$@" pinned to this process's allowed CPUs minus the busy storage-daemon CPUs (ISOL, default 57-60).
ISOL=${ISOL:-57,58,59,60}
allowed=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')
list=""
for part in ${allowed//,/ }; do
  if [[ $part == *-* ]]; then a=${part%-*}; b=${part#*-}; else a=$part; b=$part; fi
  for ((c=a; c<=b; c++)); do [[ ",$ISOL," == *",$c,"* ]] || list+="$c,"; done
done
list=${list%,}
[[ -z "$list" ]] && list=$allowed
exec taskset -c "$list" "$@"
