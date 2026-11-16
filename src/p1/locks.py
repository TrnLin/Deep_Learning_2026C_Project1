"""File locks that let experiments run on two GPUs at once without disturbing each other's timings.

Training may overlap, but timing must not: a CPU-timing subprocess uses every core, and GPU timing is
sensitive to host load. So a process that is about to time a model takes `timing_exclusive()`, and every
training epoch runs inside `EpochGate`:

* the timer takes the "timing" lock exclusively, so no other process starts a new epoch, then takes the
  "epoch" lock exclusively, which waits until any epoch already running elsewhere has finished;
* a trainer passes through the "timing" lock (shared) at each epoch start, then holds the "epoch" lock
  (shared) until the epoch ends.

Another process therefore pauses at its next epoch boundary (at most one epoch, about 2 s here) while a
model is timed, and resumes afterwards. With a single process the locks cost nothing. Locks are advisory
(fcntl.flock) and are released automatically if a process dies.
"""

import fcntl
from contextlib import contextmanager

import keras

from .config import cache_dir


def _lock_file(name):
    path = cache_dir() / "locks"
    path.mkdir(exist_ok=True)
    return open(path / f"{name}.lock", "a+")


@contextmanager
def timing_exclusive():
    """Hold while timing: waits for other processes' current epochs, keeps them from starting new ones."""
    timing, epoch = _lock_file("timing"), _lock_file("epoch")
    try:
        fcntl.flock(timing, fcntl.LOCK_EX)
        fcntl.flock(epoch, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(epoch, fcntl.LOCK_UN)
        fcntl.flock(timing, fcntl.LOCK_UN)
        epoch.close()
        timing.close()


@contextmanager
def results_lock():
    """Hold while appending to the results log, so rows from two processes never interleave."""
    f = _lock_file("results")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


class EpochGate(keras.callbacks.Callback):
    """Pauses training at epoch boundaries while another process is timing a model."""

    def on_train_begin(self, logs=None):
        self._timing, self._epoch = _lock_file("timing"), _lock_file("epoch")

    def on_epoch_begin(self, epoch, logs=None):
        fcntl.flock(self._timing, fcntl.LOCK_SH)  # blocks while someone is timing
        fcntl.flock(self._epoch, fcntl.LOCK_SH)
        fcntl.flock(self._timing, fcntl.LOCK_UN)

    def on_epoch_end(self, epoch, logs=None):
        fcntl.flock(self._epoch, fcntl.LOCK_UN)

    def on_train_end(self, logs=None):
        for f in (self._epoch, self._timing):
            fcntl.flock(f, fcntl.LOCK_UN)
            f.close()
