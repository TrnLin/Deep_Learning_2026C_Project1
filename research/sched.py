"""Run the jobs in a file (one run.py argument string per line) on both GPUs, several at a time per GPU."""
import subprocess, sys, threading, queue, shlex, os, re, time
PY = "/localhome/local-lintran/Coding/Deep_Learning_2026C_Project1/.venv/bin/python3"
jobs_file, per_gpu = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
script = sys.argv[3] if len(sys.argv) > 3 else "run.py"
q = queue.Queue()
for line in open(jobs_file):
    line = line.strip()
    if line and not line.startswith("#"):
        q.put(line)
os.makedirs("logs", exist_ok=True)

def worker(gpu):
    while True:
        try:
            job = q.get_nowait()
        except queue.Empty:
            return
        tag = re.search(r"--tag (\S+)", job).group(1)
        seed = re.search(r"--seed (\S+)", job); fold = re.search(r"--fold (\S+)", job)
        log = f"logs/{tag}_f{fold.group(1) if fold else 'v'}_s{seed.group(1) if seed else 19}.log"
        t0 = time.time()
        with open(log, "w") as f:
            rc = subprocess.run([PY, script, "--gpu", str(gpu), *shlex.split(job)], stdout=f, stderr=subprocess.STDOUT).returncode
        print(f"[gpu{gpu}] rc={rc} {time.time() - t0:.0f}s  {job}", flush=True)

threads = [threading.Thread(target=worker, args=(g,)) for g in (0, 1) for _ in range(per_gpu)]
[t.start() for t in threads]; [t.join() for t in threads]
print("ALL DONE", jobs_file, flush=True)
