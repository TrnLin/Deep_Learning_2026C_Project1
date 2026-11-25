import sys
from common import *
setup(int(sys.argv[1]))
import keras, tensorflow as tf
from p1.models import build_model
from p1.phase import spectrum
from p1.train import set_seeds
spe, jit, det = int(sys.argv[2]), sys.argv[3] == "1", sys.argv[4] == "1"
d = load(); set_seeds(19, deterministic=det)
S, y = d["Str"], d["ytr"]; n, bs = len(S), 128
hard = keras.utils.to_categorical(y, 9).astype(np.float32)
draw = redrawer(S, SRC_AUG, 19); rng = np.random.default_rng(19)
def make_epoch(e):
    o = rng.permutation(n); return spectrum(draw(o, e)).numpy(), hard[o]
m = build_model("cnn_base", width=32)
m.compile(optimizer="adam", loss="categorical_crossentropy", steps_per_execution=spe, jit_compile=jit)
class T(keras.callbacks.Callback):
    def on_epoch_begin(self, e, logs=None): self.t = time.time()
    def on_epoch_end(self, e, logs=None): print(f"spe={spe} jit={jit} det={det} epoch {e}: {time.time()-self.t:.2f}s", flush=True)
m.fit(epoch_stream(make_epoch, n, bs), steps_per_epoch=math.ceil(n / bs), epochs=4, verbose=0, callbacks=[T()])
