#!/bin/bash
cd /localhome/local-lintran/.t3/worktrees/Deep_Learning_2026C_Project1/t3-7e29a267-b3d0c66ebb20e990/research
until grep -q "ALL DONE" logs/sched_round2c.log 2>/dev/null; do sleep 20; done
/localhome/local-lintran/Coding/Deep_Learning_2026C_Project1/.venv/bin/python3 sched.py jobs_official2.txt 2 official.py > logs/sched_official_round2.log 2>&1
