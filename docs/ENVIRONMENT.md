# Environment

Python virtual environment for Project 1, built with the standard `venv` module.
The model uses **Keras 3 with the TensorFlow backend** (assignment section 5).

## Set up

From the project root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# Workaround for the TF 2.21.0 GPU bug. Run once after every install or reinstall.
# See "Workarounds" below.
ln -sf ../../cusolver/lib/libcusolver.so.11 \
  .venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcusolver.so.11

# Register the Jupyter kernel
.venv/bin/python -m ipykernel install --user --name project1-tf --display-name "Project1 (TF)"
```

## Use

```bash
source .venv/bin/activate        # then python3, pip and jupyter come from the venv
jupyter lab                      # choose the "Project1 (TF)" kernel
deactivate
```

You can also skip activation and call `.venv/bin/python` or `.venv/bin/jupyter lab` directly.
No environment variables are needed.

Quick GPU check:

```bash
.venv/bin/python -c "import tensorflow as tf, keras; print(tf.__version__, keras.backend.backend(), tf.config.list_physical_devices('GPU'))"
```

## Versions (for the report)

Recorded on 2026-11-13 and re-checked on 2026-12-03 with `scripts/record_environment.py`,
which writes `results/b2-environment.json` (the source of report Table T8.2).

| Component | Version |
|---|---|
| Python | 3.12.15 (CPython) |
| TensorFlow | 2.21.0 (built against CUDA 12.5.1, cuDNN 9) |
| Keras | 3.15.1, backend `tensorflow` |
| CUDA runtime (pip wheels) | 12.9 (`nvidia-cuda-runtime-cu12==12.9.79`) |
| cuDNN (pip wheel) | 9.28.1 (`nvidia-cudnn-cu12==9.28.1.4`, TF log: `Loaded cuDNN version 92801`) |
| NVIDIA driver | 595.91.07 (supports CUDA up to 13.2) |
| GPU | 2× NVIDIA RTX A6000, 46 GB each, compute capability 8.6 |
| NumPy / pandas / scikit-learn | 2.5.4 / 3.1.1 / 1.9.1 |
| SciPy | 1.18.1 (installed with scikit-learn; used by the report figures) |
| Matplotlib / seaborn | 3.11.2 / 0.13.2 |
| OS | Ubuntu 22.04.5 LTS, kernel 5.15.0-177 |
| CPU / RAM | AMD Ryzen Threadripper 3970X, 32 cores, 64 threads / 251 GiB |

The CUDA and cuDNN libraries come from the `nvidia-*-cu12` pip wheels pulled in by
`tensorflow[and-cuda]`. No system CUDA toolkit is used.
To print versions from inside a notebook:

```python
import sys, tensorflow as tf, keras
print(sys.version, tf.__version__, keras.__version__, keras.backend.backend())
print(tf.sysconfig.get_build_info())
print([tf.config.experimental.get_device_details(g) for g in tf.config.list_physical_devices('GPU')])
```

## Workarounds

### Missing `libcusolver.so.11`: TF falls back to CPU

**Symptom.** After a plain `pip install tensorflow[and-cuda]==2.21.0`,
`tf.config.list_physical_devices('GPU')` returns `[]`. The log says
`Cannot dlopen some GPU libraries ... Skipping registering GPU devices`.
With `TF_CPP_MIN_LOG_LEVEL=0 TF_CPP_VMODULE=dso_loader=2` you see:

```
Could not load dynamic library 'libcusolver.so.11'; dlerror: libcusolver.so.11: cannot open shared object file
```

**Cause.** The `nvidia-cusolver-cu12` wheel is installed and ships the library. But
`tensorflow/libtensorflow_framework.so.2`, the file that dlopens the CUDA libraries, lists
every `nvidia/*/lib` folder in its RUNPATH except `nvidia/cusolver/lib`. This is a
packaging gap in the TF 2.21.0 wheel.

**Fix used here.** Symlink the library into a folder that is already on that RUNPATH
(see the `ln -sf` command above). This works for activated shells, direct `.venv/bin/python`
calls and Jupyter kernels, with no environment variables. The symlink lives inside `.venv/`,
so a reinstall of the `nvidia-cuda-runtime-cu12` wheel removes it. Run the command again
after any reinstall.

**Alternative.** Start the process with
`LD_LIBRARY_PATH=$PWD/.venv/lib/python3.12/site-packages/nvidia/cusolver/lib`. It must be set
before Python starts, because setting `os.environ` inside a notebook is too late. For
Jupyter, put it in the kernel's `kernel.json` under `"env"`.

### Notes

- `python3` here is a uv-managed standalone CPython, at
  `~/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu`. The venv was still made with the
  standard `python3 -m venv`. `.venv/bin/python3` is a symlink to `~/.local/bin/python3`.
- The Jupyter kernelspec, in `~/.local/share/jupyter/kernels/project1-tf`, points at this
  checkout's absolute path. If the project folder moves, run the `ipykernel install` command
  again.
- TensorFlow uses both GPUs by default and reserves most of their memory. To use one GPU,
  set `CUDA_VISIBLE_DEVICES=0` before starting Python or Jupyter. To let memory grow as
  needed, call `tf.config.experimental.set_memory_growth(gpu, True)` before building
  any model.
- The first epoch takes a few extra seconds while XLA compiles the model. Leave this out
  of reported timings.
