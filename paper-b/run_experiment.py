#!/usr/bin/env python
"""Paper B experiment: does the cross-validation geometry change the score?

One fixed model (random forest, fixed hyperparameters) and one fixed
feature stack are evaluated under three partition geometries:

  random      stratified random 5-fold CV (the common default)
  block{L}    spatial block CV: square blocks of side L km are assigned
              whole to folds (greedy balancing on positive counts)
  buffered    block25 folds, plus every training cell within 10 km of a
              test cell is excluded from training

Training budget is held constant across protocols: per fold, all
positives in the training partition plus up to NEG_TRAIN randomly drawn
negatives from the same (post-buffer) training partition. Evaluation is
always on the complete held-out fold at natural prevalence.

Outputs: results.json (in the paper-b root) and a printed summary.
"""
import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.abspath(__file__))  # release layout: scripts sit in paper-b/ directly (was ".." when they lived in paper-b/code/)
SEED = 20261207
NEG_TRAIN = 60_000
N_TREES = 300
MIN_LEAF = 2
BUFFER_KM = 10.0
ASTER_IDX = [17, 18, 19, 20]  # ast_* columns in the feature stack


def to_km(lon, lat):
    lat0 = np.deg2rad(np.mean(lat))
    km_per_deg = np.pi * 6371.0088 / 180.0
    return lon * km_per_deg * np.cos(lat0), lat * km_per_deg


def block_folds(x_km, y_km, y, block_km, n_splits=5):
    """Assign square spatial blocks whole to folds, greedily balancing
    positive counts and cell counts jointly: each block (processed in
    descending positive-count order) goes to the fold minimising the
    normalised load (fold_pos/target_pos + fold_cells/target_cells)
    after placement. Deterministic. (A positives-only greedy locks out
    folds permanently once their positive counts differ by one, which
    produces degenerate folds; the joint load avoids that.)"""
    bx = np.floor(x_km / block_km).astype(np.int64)
    by = np.floor(y_km / block_km).astype(np.int64)
    key = bx * 100000 + by
    ukey, inv = np.unique(key, return_inverse=True)
    bpos = np.bincount(inv, weights=y, minlength=len(ukey)).astype(np.float64)
    bcell = np.bincount(inv, minlength=len(ukey)).astype(np.float64)
    order = np.lexsort((ukey, -bpos))  # most positives first
    fold_of_block = np.zeros(len(ukey), dtype=np.int64)
    fpos = np.zeros(n_splits)
    fcell = np.zeros(n_splits)
    tpos = max(bpos.sum() / n_splits, 1.0)
    tcell = bcell.sum() / n_splits
    for b in order:
        score = (fpos + bpos[b]) / tpos + (fcell + bcell[b]) / tcell
        f = int(np.argmin(score))
        fold_of_block[b] = f
        fpos[f] += bpos[b]
        fcell[f] += bcell[b]
    return fold_of_block[inv], len(ukey)


def run_fold(X, y, train_idx, test_idx, seed):
    rng = np.random.default_rng(seed)
    pos = train_idx[y[train_idx] == 1]
    neg = train_idx[y[train_idx] == 0]
    if len(neg) > NEG_TRAIN:
        neg = rng.choice(neg, size=NEG_TRAIN, replace=False)
    tr = np.concatenate([pos, neg])
    rng.shuffle(tr)
    Xtr = X[tr].astype(np.float64).copy()
    Xte = X[test_idx].astype(np.float64).copy()
    # median-impute the four ASTER columns from the training subsample
    for j in ASTER_IDX:
        med = np.nanmedian(Xtr[:, j])
        Xtr[np.isnan(Xtr[:, j]), j] = med
        Xte[np.isnan(Xte[:, j]), j] = med
    clf = RandomForestClassifier(
        n_estimators=N_TREES, min_samples_leaf=MIN_LEAF,
        n_jobs=-1, random_state=SEED)
    clf.fit(Xtr, y[tr])
    p = clf.predict_proba(Xte)[:, 1]
    return {
        "n_train": int(len(tr)), "n_train_pos": int(len(pos)),
        "n_test": int(len(test_idx)), "n_test_pos": int(y[test_idx].sum()),
        "roc_auc": float(roc_auc_score(y[test_idx], p)),
        "pr_auc": float(average_precision_score(y[test_idx], p)),
    }


def evaluate(name, fold_id, X, y, x_km, y_km, buffer_km=0.0):
    folds = []
    for f in range(5):
        test_idx = np.where(fold_id == f)[0]
        cand = np.where(fold_id != f)[0]
        if buffer_km > 0:
            tree = cKDTree(np.column_stack([x_km[test_idx], y_km[test_idx]]))
            d, _ = tree.query(np.column_stack([x_km[cand], y_km[cand]]), k=1)
            cand = cand[d > buffer_km]
        t0 = time.time()
        r = run_fold(X, y, cand, test_idx, seed=SEED + 100 * f)
        r["fold"] = f
        r["seconds"] = round(time.time() - t0, 1)
        folds.append(r)
        print(f"[{name}] fold {f}: AUC {r['roc_auc']:.4f}  PR-AUC "
              f"{r['pr_auc']:.4f}  train {r['n_train']} (pos "
              f"{r['n_train_pos']})  test {r['n_test']} (pos "
              f"{r['n_test_pos']})  {r['seconds']}s", flush=True)
    return folds


def summarise(folds):
    return {
        "roc_auc_mean": float(np.mean([f["roc_auc"] for f in folds])),
        "roc_auc_sd": float(np.std([f["roc_auc"] for f in folds], ddof=1)),
        "pr_auc_mean": float(np.mean([f["pr_auc"] for f in folds])),
        "pr_auc_sd": float(np.std([f["pr_auc"] for f in folds], ddof=1)),
    }


def main():
    d = np.load(os.path.join(ROOT, "data", "samples.npz"))
    X, y = d["X"], d["y"]
    lon, lat = d["lon"], d["lat"]
    feats = [str(s) for s in d["feature_names"]]
    x_km, y_km = to_km(lon, lat)
    print(f"samples: {len(y)} cells, positives {int(y.sum())} "
          f"({100*y.mean():.4f}%), features {len(feats)}", flush=True)

    results = {
        "protocol": {
            "seed": SEED, "model": "RandomForestClassifier",
            "n_estimators": N_TREES, "min_samples_leaf": MIN_LEAF,
            "neg_train_cap": NEG_TRAIN,
            "features": feats,
            "n_samples": int(len(y)), "n_positives": int(y.sum()),
            "prevalence": float(y.mean()),
            "aster_imputation": "training-subsample median, per fold",
            "evaluation": "complete held-out fold at natural prevalence",
            "buffer_km": BUFFER_KM,
        },
        "protocols": {},
    }

    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    fid = np.zeros(len(y), dtype=np.int64)
    for f, (_, te) in enumerate(skf.split(X, y)):
        fid[te] = f
    results["protocols"]["random"] = {
        "folds": evaluate("random", fid, X, y, x_km, y_km)}

    block_ids = {}
    for L in (10, 25, 50):
        fid_b, nb = block_folds(x_km, y_km, y, float(L))
        block_ids[L] = fid_b
        results["protocols"][f"block{L}"] = {
            "n_blocks": int(nb),
            "folds": evaluate(f"block{L}", fid_b, X, y, x_km, y_km)}

    results["protocols"]["buffered25_10"] = {
        "folds": evaluate("buffered", block_ids[25], X, y, x_km, y_km,
                          buffer_km=BUFFER_KM)}

    for name, blk in results["protocols"].items():
        blk["summary"] = summarise(blk["folds"])
    rnd = results["protocols"]["random"]["summary"]
    gaps = {}
    for name in ("block10", "block25", "block50", "buffered25_10"):
        s = results["protocols"][name]["summary"]
        gaps[name] = {
            "roc_auc_gap": rnd["roc_auc_mean"] - s["roc_auc_mean"],
            "pr_auc_gap": rnd["pr_auc_mean"] - s["pr_auc_mean"],
            "pr_auc_inflation_pct": float(
                100 * (rnd["pr_auc_mean"] - s["pr_auc_mean"]) / s["pr_auc_mean"]),
        }
    results["inflation_gaps_vs_random"] = gaps

    with open(os.path.join(ROOT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== summary (mean over 5 folds) ===")
    for name, blk in results["protocols"].items():
        s = blk["summary"]
        print(f"{name:14s} ROC-AUC {s['roc_auc_mean']:.4f} ± "
              f"{s['roc_auc_sd']:.4f}   PR-AUC {s['pr_auc_mean']:.4f} ± "
              f"{s['pr_auc_sd']:.4f}")
    print(json.dumps(gaps, indent=2))


if __name__ == "__main__":
    main()
