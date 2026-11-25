from common import *
setup(None)
import keras
d = load(); y, junk = d["yva"], d["junk_va"]
runs = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5", 21: "20261120-172956_cnn_base_3b2c2f83"}
import glob
P = {}
for s, r in runs.items():
    path = glob.glob(f"/localhome/local-lintran/.t3/worktrees/Deep_Learning_2026C_Project1/*/runs/{r}/model.keras")[0]
    P[s] = keras.models.load_model(path, compile=False).predict(d["Xva"], batch_size=1024, verbose=0)
    np.save(OUT / f"spec_orig_s{s}_probs.npy", P[s])
img = np.load(OUT / "e1_probs_w32_s19_e100.npy")
def show(name, p):
    r = report(y, p.argmax(1), junk); print(f"{name:40s} {r['correct']}  all {r['acc_all']:.4f}  nonjunk {r['acc_nonjunk']:.4f}")
for s in runs: show(f"spec s{s}", P[s])
show("img s19", img)
show("spec19 + img19", (P[19] + img) / 2)
show("spec ens3", sum(P.values()) / 3)
show("spec ens3 + img19", (sum(P.values()) / 3 + img) / 2)
show("spec19 + img19 (geo)", np.log(P[19] + 1e-9) + np.log(img + 1e-9))
