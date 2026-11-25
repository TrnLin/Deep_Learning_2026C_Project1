#!/bin/bash
cd "$(dirname "$0")"
PY=/localhome/local-lintran/Coding/Deep_Learning_2026C_Project1/.venv/bin/python3
python3 sched.py jobs_cv2a.txt 2 > logs/sched_cv2a.out 2>&1
for f in 0 1 2; do $PY a6_dropmask_fold.py $f 2>/dev/null | grep fold >> logs/dropmask_folds.out; done
python3 sched.py jobs_cv2b.txt 2 > logs/sched_cv2b.out 2>&1
