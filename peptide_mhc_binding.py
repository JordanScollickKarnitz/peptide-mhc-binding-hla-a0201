# ---- Peptide-MHC binding, HLA-A*02:01 ----
# imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit, train_test_split, ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve)
from Bio.Align import substitution_matrices   # pip install biopython if this is missing

plt.rcParams["figure.dpi"] = 110

# ---- Data ----
# load the HLA-A*02:01 table (csv has to sit next to this file)
raw = pd.read_csv("data/hla_a0201_binding.csv")
print(raw.shape)
raw.head()

# quick sanity checks before cleaning
AA = "ACDEFGHIKLMNPQRSTVWY"
raw["length"] = raw["peptide"].str.len()

print("measurement types:")
print(raw["measurement_type"].value_counts(), "\n")
print("peptide lengths (first few):")
print(raw["length"].value_counts().sort_index().head(8), "\n")
print("rows with letters outside the 20 amino acids:",
      (~raw["peptide"].str.fullmatch(f"[{AA}]+")).sum())
print("distinct peptides:", raw["peptide"].nunique(), "of", len(raw), "rows")

# peptide lengths and IC50 spread
q9 = raw[(raw["measurement_type"] == "quantitative") & (raw["length"] == 9)]

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
raw["length"].value_counts().sort_index().loc[7:13].plot.bar(ax=ax[0], color="steelblue")
ax[0].set_title("Peptide length"); ax[0].set_xlabel("length"); ax[0].set_ylabel("measurements")

ax[1].hist(np.log10(q9["IC50(nM)"].clip(lower=0.1)), bins=60, color="steelblue")
ax[1].axvline(np.log10(500), color="red", ls="--", label="500 nM cutoff")
ax[1].set_title("IC50, quantitative 9-mers"); ax[1].set_xlabel("log10 IC50 (nM)"); ax[1].legend()
plt.tight_layout(); plt.show()

# ---- Cleaning ----
# cleaning: one row and one label per peptide. binder = median IC50 <= 500 nM,
# and I drop peptides whose repeat measurements land on both sides of the cutoff
CUTOFF = 500   # nM

keep = raw[(raw["measurement_type"] == "quantitative")
           & (raw["length"] == 9)
           & raw["peptide"].str.fullmatch(f"[{AA}]+")]
print("quantitative 9-mer rows:", len(keep))

by_pep = keep.groupby("peptide")["IC50(nM)"].agg(
    median_ic50="median", lowest="min", highest="max", n_meas="count")
print("distinct peptides:", len(by_pep))
print("peptides measured more than once:", (by_pep["n_meas"] > 1).sum())

# repeats disagree about binder or not
disagree = (by_pep["lowest"] <= CUTOFF) != (by_pep["highest"] <= CUTOFF)
print("peptides whose repeats straddle 500 nM (dropped):", disagree.sum())

data = by_pep[~disagree].copy()
data["binder"] = (data["median_ic50"] <= CUTOFF).astype(int)

peptides = data.index.values
y = data["binder"].values
print("\nfinal peptides:", len(data))
print(data["binder"].value_counts().rename({1: "binder", 0: "non-binder"}))
print("binder fraction:", y.mean().round(3))

# ---- Features ----
# features: one-hot (9 x 20 = 180) and BLOSUM62 (180), both by position
aa_index = {a: i for i, a in enumerate(AA)}
X_idx = np.array([[aa_index[c] for c in p] for p in peptides], dtype=np.int16)   # n x 9 residue codes
n = len(peptides)

# one-hot by position
X_onehot = np.zeros((n, 9 * 20))
for pos in range(9):
    X_onehot[np.arange(n), pos * 20 + X_idx[:, pos]] = 1

# BLOSUM62 by position
B = substitution_matrices.load("BLOSUM62")
blosum = np.array([[B[a][b] for b in AA] for a in AA], dtype=float)   # 20 x 20
X_blosum = np.hstack([blosum[X_idx[:, pos]] for pos in range(9)])

print("one-hot:", X_onehot.shape, "  BLOSUM62:", X_blosum.shape)

# what binders vs non-binders look like at each position
# what do binders and non-binders look like, position by position?
def position_freq(mask):
    f = np.zeros((20, 9))
    for pos in range(9):
        f[:, pos] = np.bincount(X_idx[mask, pos], minlength=20) / mask.sum()
    return f

fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
for a, mask, title in zip(ax, [y == 1, y == 0], ["Binders", "Non-binders"]):
    im = a.imshow(position_freq(mask), aspect="auto", cmap="viridis", vmin=0, vmax=0.6)
    a.set_xticks(range(9)); a.set_xticklabels(range(1, 10))
    a.set_yticks(range(20)); a.set_yticklabels(list(AA))
    a.set_xlabel("position in peptide"); a.set_title(title)
fig.colorbar(im, ax=ax, label="fraction of peptides")
plt.show()

# ---- Splitting ----
# similarity clusters: peptides within 3 differences of each other get linked,
# each connected group is one cluster
# pairwise Hamming distance (number of differing positions), in chunks to keep memory small
ham = np.zeros((n, n), dtype=np.int8)
for i in range(0, n, 500):
    ham[i:i + 500] = (X_idx[i:i + 500, None, :] != X_idx[None, :, :]).sum(axis=2)

np.fill_diagonal(ham, 99)
print("distance from each peptide to its nearest neighbor:")
print(pd.Series(ham.min(axis=1)).value_counts().sort_index().to_string(), "\n")

n_clusters, cluster = connected_components(csr_matrix(ham <= 3), directed=False)
sizes = np.bincount(cluster)
print("clusters:", n_clusters, "| largest:", sizes.max(), "| singletons:", (sizes == 1).sum())

# 60/20/20 split. grouped = whole clusters stay on one side, random = the lazy version I compare against
def make_split(grouped, seed=0):
    idx = np.arange(n)
    if grouped:
        gs = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
        tr, rest = next(gs.split(idx, y, cluster))
        gs2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
        va, te = next(gs2.split(rest, y[rest], cluster[rest]))
        return tr, rest[va], rest[te]
    tr, rest = train_test_split(idx, test_size=0.4, random_state=seed, stratify=y)
    va, te = train_test_split(rest, test_size=0.5, random_state=seed, stratify=y[rest])
    return tr, va, te

train, val, test = make_split(grouped=True, seed=0)
for name, ix in [("train", train), ("validation", val), ("test", test)]:
    print(f"{name:10s} {len(ix):5d} peptides, binder fraction {y[ix].mean():.3f}")

# nothing shared across splits?
print("clusters shared between train and test:", len(set(cluster[train]) & set(cluster[test])))
y_train, y_val, y_test = y[train], y[val], y[test]

# scale features, fit on train only so nothing leaks
encodings = {"one-hot": X_onehot, "BLOSUM62": X_blosum}

raw_sets, scaled_sets = {}, {}
for enc, X in encodings.items():
    sc = StandardScaler().fit(X[train])                  # fit on train only
    raw_sets[enc]    = (X[train], X[val], X[test])
    scaled_sets[enc] = (sc.transform(X[train]), sc.transform(X[val]), sc.transform(X[test]))
print("done")

# ---- Models ----
# four models x two encodings, tuned on validation ROC AUC, test set touched once per model
def scores(model, X):
    # continuous score for ROC/PR curves
    return model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]

model_specs = {
    "Logistic regression": dict(make=lambda **p: LogisticRegression(max_iter=5000, **p),
                                grid={"C": [0.001, 0.01, 0.1, 1]}, scaled=True),
    "SVM (RBF)":           dict(make=lambda **p: SVC(**p),
                                grid={"C": [0.3, 1, 3, 10], "gamma": ["scale", 0.002, 0.02]}, scaled=True),
    "Random forest":       dict(make=lambda **p: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0, **p),
                                grid={"min_samples_leaf": [1, 3, 5]}, scaled=False),
    "Naive Bayes":         dict(make=None, grid=None, scaled=False),
}

def nb_spec(enc):
    if enc == "one-hot":
        return dict(make=lambda **p: BernoulliNB(**p), grid={"alpha": [0.1, 0.5, 1, 2]})
    return dict(make=lambda **p: GaussianNB(**p), grid={"var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]})

results, fitted, tuning_log = [], {}, []
for enc in encodings:
    for mname, spec in model_specs.items():
        s = spec if mname != "Naive Bayes" else {**spec, **nb_spec(enc)}
        Xtr, Xva, Xte = (scaled_sets if s["scaled"] else raw_sets)[enc]

        best = None
        for params in ParameterGrid(s["grid"]):
            m = s["make"](**params).fit(Xtr, y_train)
            v_auc = roc_auc_score(y_val, scores(m, Xva))
            tuning_log.append((enc, mname, str(params), round(v_auc, 4)))
            if best is None or v_auc > best[0]:
                best = (v_auc, params, m)

        v_auc, params, m = best
        pred, sc_te = m.predict(Xte), scores(m, Xte)
        results.append(dict(encoding=enc, model=mname, chosen=str(params),
                            val_roc_auc=v_auc,
                            accuracy=accuracy_score(y_test, pred),
                            precision=precision_score(y_test, pred),
                            recall=recall_score(y_test, pred),
                            roc_auc=roc_auc_score(y_test, sc_te),
                            pr_auc=average_precision_score(y_test, sc_te)))
        fitted[(enc, mname)] = (m, s, params)

res = pd.DataFrame(results).sort_values("val_roc_auc", ascending=False).reset_index(drop=True)
res.round(3)

# ROC and PR curves on the test set
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
colors = {"Logistic regression": "C0", "SVM (RBF)": "C1", "Random forest": "C2", "Naive Bayes": "C3"}
for (enc, mname), (m, s, params) in fitted.items():
    Xte = (scaled_sets if s["scaled"] else raw_sets)[enc][2]
    sc_te = scores(m, Xte)
    ls = "-" if enc == "one-hot" else "--"
    fpr, tpr, _ = roc_curve(y_test, sc_te)
    pr, rc, _ = precision_recall_curve(y_test, sc_te)
    ax[0].plot(fpr, tpr, ls, color=colors[mname], label=f"{mname}, {enc}")
    ax[1].plot(rc, pr, ls, color=colors[mname])
ax[0].plot([0, 1], [0, 1], ":", color="gray")
ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate"); ax[0].set_title("ROC (test)")
ax[0].legend(fontsize=7, loc="lower right")
ax[1].axhline(y_test.mean(), ls=":", color="gray")
ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision-recall (test)")
plt.tight_layout(); plt.show()

# ---- Random vs grouped split ----
# winner, random vs grouped split, 10 seeds
best_row = res.iloc[0]
enc_best, name_best = best_row["encoding"], best_row["model"]
_, spec_best, params_best = fitted[(enc_best, name_best)]
print("winner on validation:", name_best, "with", enc_best, params_best)

rows = []
for seed in range(10):
    for grouped in (True, False):
        tr, va, te = make_split(grouped, seed)
        Xe = encodings[enc_best]
        if spec_best["scaled"]:
            sc = StandardScaler().fit(Xe[tr]); Xa, Xb = sc.transform(Xe[tr]), sc.transform(Xe[te])
        else:
            Xa, Xb = Xe[tr], Xe[te]
        m = spec_best["make"](**params_best).fit(Xa, y[tr])
        s_te = scores(m, Xb)
        rows.append(dict(split="grouped by cluster" if grouped else "random", seed=seed,
                         roc_auc=roc_auc_score(y[te], s_te), pr_auc=average_precision_score(y[te], s_te)))

cmp = pd.DataFrame(rows)
summary = cmp.groupby("split")[["roc_auc", "pr_auc"]].agg(["mean", "std"]).round(3)
print(summary, "\n")
for metric in ("roc_auc", "pr_auc"):
    piv = cmp.pivot(index="seed", columns="split", values=metric)
    gap = piv["random"] - piv["grouped by cluster"]
    print(f"{metric}: random minus grouped = {gap.mean():+.3f} on average, "
          f"random higher in {(gap > 0).sum()} of 10 seeds")

# same comparison for all four models
all_rows = []
for mname in model_specs:
    sub = res[res["model"] == mname].sort_values("val_roc_auc", ascending=False).iloc[0]
    enc_m = sub["encoding"]
    _, spec_m, params_m = fitted[(enc_m, mname)]
    for seed in range(10):
        for grouped in (True, False):
            tr, va, te = make_split(grouped, seed)
            Xe = encodings[enc_m]
            if spec_m["scaled"]:
                sc = StandardScaler().fit(Xe[tr]); Xa, Xb = sc.transform(Xe[tr]), sc.transform(Xe[te])
            else:
                Xa, Xb = Xe[tr], Xe[te]
            m = spec_m["make"](**params_m).fit(Xa, y[tr])
            s_te = scores(m, Xb)
            all_rows.append(dict(model=mname, encoding=enc_m, split="grouped" if grouped else "random", seed=seed,
                                 roc_auc=roc_auc_score(y[te], s_te), pr_auc=average_precision_score(y[te], s_te)))

allcmp = pd.DataFrame(all_rows)
out = []
for (mname, enc_m), d in allcmp.groupby(["model", "encoding"]):
    g = d[d["split"] == "grouped"].sort_values("seed"); r = d[d["split"] == "random"].sort_values("seed")
    out.append(dict(model=mname, encoding=enc_m,
                    roc_grouped=g["roc_auc"].mean(), roc_random=r["roc_auc"].mean(),
                    roc_gap=(r["roc_auc"].values - g["roc_auc"].values).mean(),
                    pr_grouped=g["pr_auc"].mean(), pr_random=r["pr_auc"].mean(),
                    pr_gap=(r["pr_auc"].values - g["pr_auc"].values).mean()))
print(pd.DataFrame(out).round(3).sort_values("roc_grouped", ascending=False).to_string(index=False))

# plot of the 10 seeds
fig, ax = plt.subplots(figsize=(5.5, 3.8))
for sp, c in [("random", "tomato"), ("grouped by cluster", "steelblue")]:
    d = cmp[cmp["split"] == sp]
    ax.scatter([sp] * len(d), d["roc_auc"], color=c, alpha=0.7)
    ax.plot([sp], [d["roc_auc"].mean()], "_", color="black", markersize=30)
ax.set_ylabel("test ROC AUC"); ax.set_title(f"{name_best}, {enc_best}, 10 seeds")
plt.tight_layout(); plt.show()

# ---- Anchor check ----
# anchor check: how much weight does each position get?
lr = LogisticRegression(C=1, max_iter=5000).fit(X_onehot[train], y_train)
coef = lr.coef_.reshape(9, 20)                       # position x amino acid
lr_strength = np.abs(coef).sum(axis=1)

rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, n_jobs=-1, random_state=0)
rf.fit(X_onehot[train], y_train)
rf_strength = rf.feature_importances_.reshape(9, 20).sum(axis=1)

fig, ax = plt.subplots(figsize=(7, 3.8))
w = 0.38
ax.bar(np.arange(1, 10) - w / 2, lr_strength / lr_strength.sum(), w, label="logistic regression |coef|")
ax.bar(np.arange(1, 10) + w / 2, rf_strength / rf_strength.sum(), w, label="random forest importance")
ax.set_xlabel("position in peptide"); ax.set_ylabel("share of total"); ax.set_xticks(range(1, 10))
ax.legend(); plt.tight_layout(); plt.show()

shares = pd.DataFrame({"LR share": lr_strength / lr_strength.sum(),
                       "RF share": rf_strength / rf_strength.sum()}, index=range(1, 10)).round(3)
shares.index.name = "position"
print(shares.T.to_string(), "\n")
print("positions 2 and 9 together:",
      f"LR {shares.loc[[2, 9], 'LR share'].sum():.2f}, RF {shares.loc[[2, 9], 'RF share'].sum():.2f}", "\n")

for pos in (2, 9):
    c = coef[pos - 1]
    order = np.argsort(c)
    up = ", ".join(f"{AA[i]} ({c[i]:+.2f})" for i in order[::-1][:4])
    down = ", ".join(f"{AA[i]} ({c[i]:+.2f})" for i in order[:4])
    print(f"position {pos}: pushes toward binder -> {up}")
    print(f"             pushes toward non-binder -> {down}")
