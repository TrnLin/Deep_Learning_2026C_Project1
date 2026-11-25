"""E2: spectrum-domain student (the submission architecture), optionally taught by digit-domain teachers.

Each epoch every training digit is redrawn (source augmentation, ranges x --scale), its exact spectrum is the
student's input, and the target is  alpha * smoothed label + (1 - alpha) * teacher probabilities, where the
teacher sees the redrawn DIGIT (both orientations averaged). Nothing changes at inference."""
import argparse
from common import *
ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--seed", type=int, default=19)
ap.add_argument("--width", type=int, default=32); ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--teachers", nargs="*", default=[]); ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--elastic", type=float, default=None); ap.add_argument("--smooth", type=float, default=0.05)
ap.add_argument("--mix", type=float, default=0.0, help="share of images replaced by a blend of two digits")
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--dropout", type=float, default=0.3); ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--tag", required=True)
a = ap.parse_args()
setup(a.gpu)
import keras, tensorflow as tf
from p1.augment import point_reflect
from p1.models import build_model
from p1.phase import spectrum
from p1.train import set_seeds

d = load()
set_seeds(a.seed)
use = d["trusted_tr"]
S, y = d["Str"][use], d["ytr"][use]
n, bs = len(S), a.bs
hard = keras.utils.to_categorical(y, 9) * (1 - a.smooth) + a.smooth / 9
aug = {k: v * a.scale for k, v in SRC_AUG.items()}
if a.elastic is not None:
    aug["src_elastic"] = a.elastic
draw = redrawer(S, aug, a.seed)
rng = np.random.default_rng(a.seed)
teachers = [keras.models.load_model(p, compile=False) for p in a.teachers]

def norm(g):
    return g / tf.maximum(tf.reduce_max(g, axis=(1, 2), keepdims=True), 1e-6)

@tf.function
def teach(g):
    g = norm(g)
    p = tf.add_n([t(g, training=False) + t(point_reflect(g), training=False) for t in teachers]) / (2 * len(teachers))
    if a.temp != 1.0:
        p = p ** (1.0 / a.temp)
        p = p / tf.reduce_sum(p, axis=1, keepdims=True)
    return p

def make_epoch(epoch):
    order = rng.permutation(n)
    g = draw(order, epoch)
    target = hard[order]
    if a.mix > 0:  # blend two digits in the image domain; only meaningful with a teacher
        partner = rng.permutation(n)
        lam = np.where(rng.random(n) < a.mix, rng.beta(1.0, 1.0, n), 1.0).astype(np.float32)
        g = lam[:, None, None] * norm(g) + (1 - lam[:, None, None]) * tf.gather(norm(g), partner)
        target = lam[:, None] * target + (1 - lam[:, None]) * target[partner]
    x = spectrum(g).numpy()
    if teachers:
        soft = np.concatenate([teach(g[i:i + 4096]).numpy() for i in range(0, n, 4096)])
        target = a.alpha * target + (1 - a.alpha) * soft
    return x, target.astype(np.float32)

model = build_model("cnn_base", width=a.width, dropout=a.dropout)
steps = a.epochs * math.ceil(n / bs)
cosine_adamw(model, steps, lr=a.lr, wd=a.wd, loss=keras.losses.CategoricalCrossentropy())
t0 = time.time()
model.fit(epoch_stream(make_epoch, n, bs), steps_per_epoch=math.ceil(n / bs), epochs=a.epochs, verbose=0)
p = model.predict(d["Xva"], batch_size=1024, verbose=0)
r = report(d["yva"], p.argmax(1), d["junk_va"])
r.update(vars(a)); r.update(train_seconds=time.time() - t0, params=int(model.count_params()))
print(json.dumps(r))
name = f"e2_{a.tag}_w{a.width}_s{a.seed}"
np.save(OUT / f"{name}_probs.npy", p)
model.save(OUT / f"{name}.keras")
save(name, r)
