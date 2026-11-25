"""E1: how accurate is the SAME CNN when it sees the recovered digit instead of the spectrum?
Train on reconstructed training digits (source augmentation + random 180-degree turn), evaluate on the
reconstructed validation digits, averaging both orientations. Sets the ceiling a spectrum model could reach."""
import sys
from common import *
gpu, seed = int(sys.argv[1]), int(sys.argv[2])
width = int(sys.argv[3]) if len(sys.argv) > 3 else 32
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 100
setup(gpu)
import keras, tensorflow as tf
from p1.augment import point_reflect
from p1.models import build_model
from p1.train import set_seeds

d = load()
set_seeds(seed)
use = d["trusted_tr"]
S, y = d["Str"][use], d["ytr"][use]
Y = keras.utils.to_categorical(y, 9)
n, bs = len(S), 128
draw = redrawer(S, SRC_AUG, seed)
rng = np.random.default_rng(seed)

def norm(g):
    return g / tf.maximum(tf.reduce_max(g, axis=(1, 2), keepdims=True), 1e-6)

def make_epoch(epoch):
    order = rng.permutation(n)
    g = draw(order, epoch)
    flip = tf.constant(rng.random(n) < 0.5)
    g = tf.where(flip[:, None, None], point_reflect(g), g)
    shift = rng.integers(-2, 3, size=(n, 2))
    g = norm(g).numpy()
    g = np.stack([np.roll(a, tuple(s), axis=(0, 1)) for a, s in zip(g, shift)])
    return g, Y[order]

model = build_model("cnn_base", width=width)
steps = epochs * math.ceil(n / bs)
cosine_adamw(model, steps)
t0 = time.time()
model.fit(epoch_stream(make_epoch, n, bs), steps_per_epoch=math.ceil(n / bs), epochs=epochs, verbose=0)
V = norm(tf.constant(d["Sva"], tf.float32))
p = (model.predict(V, batch_size=1024, verbose=0) + model.predict(point_reflect(V), batch_size=1024, verbose=0)) / 2
pred = p.argmax(1)
r = report(d["yva"], pred, d["junk_va"])
r.update(seed=seed, width=width, epochs=epochs, train_seconds=time.time() - t0, n_train=int(n),
         untrusted_val=int((~d["trusted_va"]).sum()))
print(json.dumps(r))
np.save(OUT / f"e1_probs_w{width}_s{seed}_e{epochs}.npy", p)
model.save(OUT / f"e1_teacher_w{width}_s{seed}_e{epochs}.keras")
save(f"e1_w{width}_s{seed}_e{epochs}", r)
