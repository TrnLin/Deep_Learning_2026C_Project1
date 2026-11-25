"""How many digit-1 images does the junk detector miss? A CNN learns "flagged junk vs the rest" on training
spectra; out-of-fold scores on training images and scores on validation images find 1s among the "non-junk".
Labels are never used (only the detector's flags, which were fitted on the training split)."""
from common import *
setup(None)
import keras, tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from p1.models.cnn import _stages
from p1.runner import prepare_data
from p1.train import set_seeds
set_seeds(19, deterministic=False)
d = prepare_data(); sp = d.split
Xtr, Xva = d.X[sp.train], d.X[sp.val]
ftr, fva = (d.junk["train"] > 0.5).astype(np.float32), d.junk["val"] > 0.5

def build():
    i = keras.Input((32, 32)); x = _stages(keras.layers.Reshape((32, 32, 1))(i), 16, (2, 2, 1))
    x = keras.layers.Dropout(0.3)(keras.layers.Flatten()(x))
    m = keras.Model(i, keras.layers.Dense(1, activation="sigmoid")(x))
    m.compile(keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(1e-3, 15 * 110)), "binary_crossentropy")
    return m

oof = np.zeros(len(Xtr)); val = np.zeros(len(Xva))
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=19).split(Xtr, ftr)):
    m = build(); m.fit(Xtr[a], ftr[a], batch_size=128, epochs=15, verbose=0)
    oof[b] = m.predict(Xtr[b], batch_size=2048, verbose=0)[:, 0]; val += m.predict(Xva, batch_size=2048, verbose=0)[:, 0] / 5
np.savez(OUT / "ones_scores.npz", train=oof, val=val)
for name, s, f in (("train", oof, ftr > 0.5), ("val", val, fva)):
    print(f"{name}: flagged junk {f.sum()} ({f.mean():.2%}); CNN>0.5 among flagged {(s[f] > 0.5).mean():.3f}; "
          f"extra 1s among non-junk (CNN>0.5) {(s[~f] > 0.5).sum()} ({(s[~f] > 0.5).mean():.2%}); >0.9: {(s[~f] > 0.9).sum()}")
y = d.y[sp.val]; base = np.load(OUT / "base_fv_s19_probs.npy").argmax(1)
extra = (~fva) & (val > 0.5)
print("val extra 1s:", extra.sum(), "base model correct on them:", (base[extra] == y[extra]).sum(), "label counts", np.bincount(y[extra], minlength=9))
alljunk = fva | extra
print(f"total junk share val {alljunk.mean():.4f}; ceiling {1 - alljunk.mean() * 8 / 9:.4f}; base acc on real digits {(base[~alljunk] == y[~alljunk]).mean():.4f} ({(base[~alljunk] != y[~alljunk]).sum()} errors of {(~alljunk).sum()})")
fk = np.isin(y, [5, 8]) & np.isin(base, [5, 8]) & (base != y) & ~alljunk
print("of those errors: 6/9", fk.sum(), "other", ((base != y) & ~alljunk).sum() - fk.sum())
