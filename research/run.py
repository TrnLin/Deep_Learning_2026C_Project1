"""One training run of the overnight search. Validation only: the hold-out test part is never read.

--domain spec : the submission-style model, input = spectrum (what predict_fn receives).
--domain img  : a training-only teacher, input = the recovered digit (both orientations averaged at prediction).
--fold k      : 3-fold cross-validation on the 25,500 development images (junk detector refitted per fold);
                default -1 = the project's split (21,000 train / 4,500 validation).
Each epoch every training digit is redrawn (source augmentation); a spec student may be taught by teachers:
target = alpha * smoothed label + (1 - alpha) * mean teacher probabilities.
"""
import argparse
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--seed", type=int, default=19)
ap.add_argument("--tag", required=True); ap.add_argument("--domain", default="spec")
ap.add_argument("--fold", type=int, default=-1); ap.add_argument("--frac", type=float, default=1.0)
ap.add_argument("--model", default="cnn_base"); ap.add_argument("--head", default="flatten")
ap.add_argument("--cps", default="2,2,1", help="convolutions per stage")
ap.add_argument("--stages", default=None, help="flex model: filters per conv, e.g. 32,32|64|128")
ap.add_argument("--width", type=int, default=32); ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--dropout", type=float, default=0.3); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--smooth", type=float, default=0.05); ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--elastic", type=float, default=None); ap.add_argument("--stroke", type=float, default=None); ap.add_argument("--mix", type=float, default=0.0)
ap.add_argument("--timg", nargs="*", default=[]); ap.add_argument("--tspec", nargs="*", default=[])
ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--ema", type=float, default=0.0); ap.add_argument("--sam", type=float, default=0.0)
ap.add_argument("--aux", type=float, default=0.0, help="weight of the auxiliary digit-reconstruction loss")
ap.add_argument("--coord", type=int, default=0, help="flex2: coordinate channels (CoordConv)")
ap.add_argument("--acorr", type=float, default=0.0, help="flex2: autocorrelation channel with this log range")
ap.add_argument("--act", default="relu", help="flex2: relu | silu | gelu")
ap.add_argument("--se", type=int, default=0, help="flex2: squeeze-and-excitation reduction (0 = off)")
ap.add_argument("--swa", type=float, default=0.0, help="hold the cosine rate from this share of training on and average the weights of the later epochs")
ap.add_argument("--swa_every", type=int, default=0, help="average every this many steps (0 = once per epoch)")
ap.add_argument("--supcon", type=float, default=0.0, help="weight of a supervised contrastive loss on two views, added to the cross-entropy")
ap.add_argument("--probe", type=int, default=0, help="two-stage: contrastive loss only, then this many epochs of a linear classifier on the frozen features")
ap.add_argument("--tau", type=float, default=0.1, help="contrastive temperature")
ap.add_argument("--det", type=int, default=1, help="TensorFlow op determinism (0 = about twice as fast)")
ap.add_argument("--oof", default=None, help="K,k: hold out part k of K of the training rows and save their probabilities")
ap.add_argument("--drop", default=None, help="npy boolean mask over the cleaned training rows to leave out")
a = ap.parse_args()
name = f"{a.tag}_f{a.fold if a.fold >= 0 else 'v'}_s{a.seed}"
if (OUT / f"{name}.json").exists():
    print("exists", name); raise SystemExit
setup(a.gpu)
import keras, tensorflow as tf
from keras import layers
from p1.augment import point_reflect
from p1.models import build_model
from p1.phase import spectrum
from p1.train import set_seeds

d = load_fold(a.fold)
set_seeds(a.seed, deterministic=bool(a.det))
use = d["trusted_tr"].copy()
if a.frac < 1.0:
    keep = np.random.default_rng(0).permutation(len(use))[: int(round(a.frac * len(use)))]
    mask = np.zeros(len(use), bool); mask[keep] = True; use &= mask
held = np.zeros(len(use), bool)
if a.oof:
    K, k = (int(v) for v in a.oof.split(","))
    held = np.random.default_rng(123).integers(0, K, len(use)) == k
    use &= ~held
if a.drop:
    use &= ~np.load(OUT / a.drop)
S, y = d["Str"][use], d["ytr"][use]
n, bs = len(S), a.bs
hard = (keras.utils.to_categorical(y, 9) * (1 - a.smooth) + a.smooth / 9).astype(np.float32)
aug = {k: v * a.scale for k, v in SRC_AUG.items()}
if a.elastic is not None:
    aug["src_elastic"] = a.elastic
if a.stroke is not None:
    aug["src_stroke"] = a.stroke
draw = redrawer(S, aug, a.seed)
rng = np.random.default_rng(a.seed)
t_img = [keras.models.load_model(OUT / f"{p}.keras", compile=False) for p in a.timg]
t_spec = [keras.models.load_model(OUT / f"{p}.keras", compile=False) for p in a.tspec]


def norm(g):
    return g / tf.maximum(tf.reduce_max(g, axis=(1, 2), keepdims=True), 1e-6)


@tf.function
def teach(g, x):
    parts = [t(norm(g), training=False) for t in t_img] + [t(point_reflect(norm(g)), training=False) for t in t_img]
    p = tf.add_n(parts) / len(parts) if parts else None
    if t_spec:
        q = tf.add_n([t(x, training=False) for t in t_spec]) / len(t_spec)
        p = q if p is None else (p + q) / 2
    if a.temp != 1.0:
        p = p ** (1.0 / a.temp)
        p = p / tf.reduce_sum(p, axis=1, keepdims=True)
    return p


def two_view_epoch(epoch):
    """Half the digits, each redrawn twice: every batch is [views 1; views 2] of the same digits, so an epoch
    still has n samples and the same number of steps."""
    order = rng.permutation(n)[: n // 2]
    x1, x2 = spectrum(draw(order, 2 * epoch)).numpy(), spectrum(draw(order, 2 * epoch + 1)).numpy()
    h, t = bs // 2, hard[order]
    xs, ts = [], []
    for s in range(0, len(order), h):
        xs += [x1[s:s + h], x2[s:s + h]]; ts += [t[s:s + h], t[s:s + h]]
    return np.concatenate(xs), np.concatenate(ts)


TWO_VIEWS = [a.supcon > 0 or a.probe > 0]  # switched off for the linear-classifier stage


def make_epoch(epoch):
    if TWO_VIEWS[0]:
        return two_view_epoch(epoch)
    order = rng.permutation(n)
    g = draw(order, epoch)
    target = hard[order]
    if a.mix > 0:
        partner = rng.permutation(n)
        lam = np.where(rng.random(n) < a.mix, rng.beta(1.0, 1.0, n), 1.0).astype(np.float32)
        g = lam[:, None, None] * norm(g) + (1 - lam[:, None, None]) * tf.gather(norm(g), partner)
        target = lam[:, None] * target + (1 - lam[:, None]) * target[partner]
    if a.domain == "img":
        flip = tf.constant(rng.random(n) < 0.5)
        g = norm(tf.where(flip[:, None, None], point_reflect(g), g)).numpy()
        shift = rng.integers(-2, 3, size=(n, 2))
        return np.stack([np.roll(im, tuple(s), axis=(0, 1)) for im, s in zip(g, shift)]), target
    x = spectrum(g)
    if t_img or t_spec:
        soft = np.concatenate([teach(g[i:i + 4096], x[i:i + 4096]).numpy() for i in range(0, n, 4096)])
        target = a.alpha * target + (1 - a.alpha) * soft
    x = x.numpy()
    if a.aux > 0:  # twin-invariant reconstruction target: the digit plus its 180-degree twin, at 16 x 16
        gn = norm(g)
        sym = tf.nn.avg_pool2d(((gn + point_reflect(gn)) / 2)[..., None], 2, 2, "VALID")
        return x, (target.astype(np.float32), tf.reshape(sym, [n, 256]).numpy())
    return x, target.astype(np.float32)


if a.model == "flex2":
    import newmodel  # noqa: F401  (registers "flex2")
    net = build_model("flex2", stages=a.stages or "32,32|64,64|128", head=a.head, dropout=a.dropout,
                      coord=bool(a.coord), acorr=a.acorr, act=a.act, se=a.se)
elif a.stages:
    import flexmodel  # noqa: F401  (registers "flex")
    net = build_model("flex", stages=a.stages, head=a.head, dropout=a.dropout)
else:
    net = build_model(a.model, width=a.width, dropout=a.dropout, head=a.head,
                      convs_per_stage=tuple(int(c) for c in a.cps.split(",")))
train_model = net
N_PARAMS = int(sum(int(np.prod(v.shape)) for v in net.trainable_variables))
if a.aux > 0:
    feat = net.layers[-2].input  # flattened features before dropout
    h = layers.Dense(256, activation="relu", name="aux_hidden")(feat)
    train_model = keras.Model(net.input, [net.output, layers.Dense(256, activation="sigmoid", name="aux_out")(h)])


class SAM(keras.Model):
    """Sharpness-aware minimisation (Foret et al., 2021) around the wrapped network."""

    def __init__(self, inner, rho):
        super().__init__(); self.inner, self.rho = inner, rho

    def call(self, x, training=False):
        return self.inner(x, training=training)

    def train_step(self, data):
        x, y = data
        tv = self.inner.trainable_variables
        with tf.GradientTape() as tape:
            loss = self.compute_loss(y=y, y_pred=self(x, training=True))
        grads = tape.gradient(loss, tv)
        scale = self.rho / (tf.linalg.global_norm(grads) + 1e-12)
        eps = [g * scale for g in grads]
        for v, e in zip(tv, eps):
            v.assign_add(e)
        with tf.GradientTape() as tape:
            loss = self.compute_loss(y=y, y_pred=self(x, training=True))
        grads = tape.gradient(loss, tv)
        for v, e in zip(tv, eps):
            v.assign_sub(e)
        self.optimizer.apply_gradients(zip(grads, tv))
        return {"loss": loss}


if a.sam > 0:
    train_model = SAM(train_model, a.sam)


def supcon_loss(labels, z, tau):
    """Supervised contrastive loss (Khosla et al., 2020, L_out): z are L2-normalised projections."""
    b = tf.shape(z)[0]
    logits = tf.matmul(z, z, transpose_b=True) / tau
    other = 1.0 - tf.eye(b)
    logits = logits - 1e9 * (1.0 - other)
    log_prob = logits - tf.reduce_logsumexp(logits, axis=1, keepdims=True)
    pos = tf.cast(tf.equal(labels[:, None], labels[None, :]), tf.float32) * other
    return -tf.reduce_mean(tf.reduce_sum(pos * log_prob, 1) / tf.maximum(tf.reduce_sum(pos, 1), 1.0))


class SupCon(keras.Model):
    """inner(x) -> [class probabilities, projection]; loss = ce_weight * CE + con_weight * contrastive."""

    def __init__(self, inner, ce_weight, con_weight, tau):
        super().__init__(); self.inner, self.cw, self.kw, self.tau = inner, ce_weight, con_weight, tau

    def call(self, x, training=False):
        return self.inner(x, training=training)

    def train_step(self, data):
        x, y = data
        tv = self.inner.trainable_variables
        with tf.GradientTape() as tape:
            p, z = self.inner(x, training=True)
            loss = self.kw * supcon_loss(tf.argmax(y, 1), z, self.tau)
            if self.cw > 0:
                loss += self.cw * tf.reduce_mean(keras.losses.categorical_crossentropy(y, p))
        pairs = [(g, v) for g, v in zip(tape.gradient(loss, tv), tv) if g is not None]  # stage 1 leaves the classifier untouched
        self.optimizer.apply_gradients(pairs)
        return {"loss": loss}


if a.supcon > 0 or a.probe > 0:
    feat = net.layers[-2].input  # flattened features before dropout
    z = layers.Dense(64, name="proj_out")(layers.Dense(256, activation="relu", name="proj_hidden")(feat))
    z = layers.UnitNormalization(name="proj_norm")(z)
    train_model = SupCon(keras.Model(net.input, [net.output, z]), 0.0 if a.probe else 1.0,
                         a.supcon if a.supcon > 0 else 1.0, a.tau)
steps_per_epoch = math.ceil(n / bs)
E1 = a.epochs - a.probe  # epochs of the main stage


class HeldCosine(keras.optimizers.schedules.LearningRateSchedule):
    """Cosine decay over `total` steps, frozen at its value from step `hold` on."""

    def __init__(self, lr, total, hold):
        self.lr, self.total, self.hold = lr, total, hold

    def __call__(self, step):
        s = tf.minimum(tf.cast(step, tf.float32), float(self.hold))
        return self.lr * 0.5 * (1.0 + tf.cos(math.pi * s / float(self.total)))

    def get_config(self):
        return {"lr": self.lr, "total": self.total, "hold": self.hold}


class Average(keras.callbacks.Callback):
    """Running mean of the trainable weights over the epochs after `first` (0-based)."""

    def __init__(self, variables, first, every=0):
        super().__init__(); self.vars, self.first, self.mean, self.count = variables, first, None, 0
        self.every, self.epoch = every, 0

    def take(self):
        w = [v.numpy() for v in self.vars]
        self.count += 1
        self.mean = w if self.mean is None else [m + (x - m) / self.count for m, x in zip(self.mean, w)]

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch

    def on_train_batch_end(self, batch, logs=None):
        if self.every and self.epoch >= self.first and (batch + 1) % self.every == 0:
            self.take()

    def on_epoch_end(self, epoch, logs=None):
        if not self.every and epoch >= self.first:
            self.take()


if a.swa > 0:
    sched = HeldCosine(a.lr, E1 * steps_per_epoch, int(round(a.swa * E1)) * steps_per_epoch)
else:
    sched = keras.optimizers.schedules.CosineDecay(a.lr, decay_steps=E1 * steps_per_epoch, alpha=0.0)
opt = keras.optimizers.AdamW(learning_rate=sched, weight_decay=a.wd, **({"use_ema": True, "ema_momentum": a.ema} if a.ema else {}))
opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
ce = keras.losses.CategoricalCrossentropy()
if a.aux > 0:
    train_model.compile(optimizer=opt, loss=[ce, "mse"], loss_weights=[1.0, a.aux])
elif a.supcon > 0 or a.probe > 0:
    train_model.compile(optimizer=opt)
else:
    train_model.compile(optimizer=opt, loss=ce)

import tensorflow as tf


def stream(start=0):
    def gen():
        epoch = start
        while True:
            x, t = make_epoch(epoch)
            for s in range(0, len(x), bs):
                yield (x[s:s + bs], (t[0][s:s + bs], t[1][s:s + bs])) if a.aux > 0 else (x[s:s + bs], t[s:s + bs])
            epoch += 1
    ysig = (tf.TensorSpec([None, 9], tf.float32), tf.TensorSpec([None, 256], tf.float32)) if a.aux > 0 \
        else tf.TensorSpec([None, 9], tf.float32)
    return tf.data.Dataset.from_generator(gen, output_signature=(tf.TensorSpec([None, 32, 32], tf.float32), ysig)).prefetch(4)


t0 = time.time()
from p1.locks import EpochGate  # pause at epoch boundaries while another process times a model
extra = {}
avg = Average(net.trainable_variables, int(round(a.swa * E1)), a.swa_every) if a.swa > 0 else None
train_model.fit(stream(), steps_per_epoch=steps_per_epoch, epochs=E1, verbose=0,
                callbacks=[EpochGate()] + ([avg] if avg else []))
if a.ema:
    opt.finalize_variable_values(net.trainable_variables)
if avg:  # averaged weights, then BatchNorm statistics recomputed on one fresh epoch of redrawn digits
    last = net.predict(d["Xva"], batch_size=1024, verbose=0).argmax(1)
    extra.update(swa_snapshots=avg.count, correct_last=int((last == d["yva"]).sum()))
    for v, m in zip(net.trainable_variables, avg.mean):
        v.assign(m)
    xb = make_epoch(a.epochs)[0]
    bns = [l for l in net.layers if isinstance(l, layers.BatchNormalization)]
    for i, s in enumerate(range(0, len(xb) - 511, 512)):
        for l in bns:
            l.momentum = i / (i + 1.0)  # cumulative mean over the batches
        net(xb[s:s + 512], training=True)
    for l in bns:
        l.momentum = 0.99
if a.probe:  # linear classifier on the frozen features (Khosla et al., 2020, stage 2)
    TWO_VIEWS[0] = False
    for l in net.layers[:-1]:
        l.trainable = False
    opt2 = keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(3e-3, a.probe * steps_per_epoch), weight_decay=a.wd)
    opt2.exclude_from_weight_decay(var_names=["bias"])
    net.compile(optimizer=opt2, loss=ce)
    net.fit(stream(10_000), steps_per_epoch=steps_per_epoch, epochs=a.probe, verbose=0, callbacks=[EpochGate()])
if a.domain == "img":
    V = norm(tf.constant(d["Sva"], tf.float32))
    p = (net.predict(V, batch_size=1024, verbose=0) + net.predict(point_reflect(V), batch_size=1024, verbose=0)) / 2
else:
    p = net.predict(d["Xva"], batch_size=1024, verbose=0)
r = report(d["yva"], p.argmax(1), d["junk_va"])
r.update(vars(a)); r.update(extra); r.update(name=name, n_train=int(n), n_val=int(len(p)), train_seconds=time.time() - t0,
                            params=N_PARAMS)
print(json.dumps(r))
np.save(OUT / f"{name}_probs.npy", p.astype(np.float32))
if a.oof:
    np.savez(OUT / f"{name}_oof.npz", rows=np.flatnonzero(held),
             probs=net.predict(d["Xtr"][held], batch_size=1024, verbose=0).astype(np.float32))
net.save(OUT / f"{name}.keras")
save(name, r)
