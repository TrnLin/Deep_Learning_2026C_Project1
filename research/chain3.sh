#!/bin/bash
cd "$(dirname "$0")"
while kill -0 120006 2>/dev/null; do sleep 20; done
python3 sched.py jobs_official.txt 2 official.py > logs/sched_official2.out 2>&1 &
./chain2.sh
wait
echo CHAIN3 DONE > logs/chain3.done
