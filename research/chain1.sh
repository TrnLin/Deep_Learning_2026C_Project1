#!/bin/bash
cd "$(dirname "$0")"
python3 sched.py jobs_w9.txt 2 > logs/sched_w9.out 2>&1
until grep -q "ALL DONE" logs/sched_w8.out; do sleep 30; done
python3 sched.py jobs_official.txt 3 official.py > logs/sched_official.out 2>&1
