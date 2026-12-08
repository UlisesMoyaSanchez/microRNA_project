"""
saegraphdti_rerun.py -- SaeGraphDTI's own released code (zhang2025saegraphdti, drug-target), as released and
corrected: fold preparation (--prep) and report (--report). Training: analysis/saegraphdti_rerun_run.py.

SaeGraphDTI (github.com/SaltySugar-404/SaeGraphDTI @ 7c46710, no licence, kept outside the repo) reports AUROC
0.926 (E), 0.743 (GPCR), 0.854 (IC) and 0.947 (Davis) by fivefold cross-validation. Its text builds the
drug-drug and target-target networks from a subset of the interactions, "since including all interaction pairs
... could result in the model's performance being artificially inflated". What its released code does:

  * utils.py computes the Pearson "topological similarity" from interactions.csv, every labelled interaction of
    the dataset, so the similarity networks carry every test positive;
  * main.py adds each pair in both directions BEFORE shuffling and splitting into five folds, so about 80% of
    the test positives are, reversed, training edges of the graph it propagates over and training labels, under
    a symmetric (dot-product) decoder;
  * the benchmark files carry 286 (E), 811 (GPCR) and 210 (IC) pairs labelled both positive and negative;
  * the configurations shipped in data/*/all_results are those with the best mean test F1 (load_best_configs);
  * the last epoch is reported.

Steps (see the runner): released, pairsplit, foldsim, validation (+ degree-matched negatives).
protocheck 0.2.0 audits each scored set on unordered (drug, target) pairs in both orientations; encoder input =
the training positives the graph holds (for released, including the reversed test pairs).

Usage (driven by training/slurm_saegraphdti_rerun.sh):
  python analysis/saegraphdti_rerun.py --prep --repo R --work W --dataset D --seed S
  python analysis/saegraphdti_rerun.py --report --repo R --work W [--smoke]
Writes results/comparison/saegraphdti_rerun.json (suffix _smoke with --smoke).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from protocheck.audit import audit  # noqa: E402
from training.splits import degree_bins, sample_degree_matched_negatives_exact  # noqa: E402

DATASETS = ["E", "GPCR", "IC", "DAVIS"]
STEPS = ["released", "pairsplit", "foldsim", "validation"]
PUBLISHED = {"E": 0.926, "GPCR": 0.743, "IC": 0.854, "DAVIS": 0.947}


def load(repo: Path, ds: str):
    d = repo / "data" / ds / "new_datas"
    pos = np.array(json.load(open(d / "positive_pairs.json"))).T
    neg = np.array(json.load(open(d / "negative_pairs.json"))).T
    nd = len(json.load(open(d / "drug_indexes.json")))
    nt = len(json.load(open(d / "target_indexes.json")))
    return pos, neg, nd, nt


def prep(repo: Path, work: Path, ds: str, seed: int) -> None:
    pos, neg, nd, nt = load(repo, ds)
    rows = np.r_[pos, neg].copy()
    rows[:, 1] += nd                                      # their node numbering: targets after drugs
    labels = np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]
    key = rows[:, 0] * (nd + nt) + rows[:, 1]
    uniq, grp = np.unique(key, return_inverse=True)       # a pair's rows (both labels) form one group
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    gfold = np.empty(len(uniq), int)
    gfold[order] = np.arange(len(uniq)) % 5
    fold = gfold[grp]
    gval = rng.random(len(uniq)) < 1 / 8
    val = gval[grp]
    labelled = np.r_[pos, neg]                            # matched negatives avoid every labelled pair,
    if len(np.unique(labelled, axis=0)) >= nd * nt:       # unless every pair is labelled (Davis): then they are
        labelled = pos                                    # drawn among its measured negatives
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x.T)).long()  # noqa: E731
    g = torch.Generator().manual_seed(1000 + seed)
    extra = {}
    for f in range(5):
        fit = (fold != f) & ~val & (labels == 1)
        fp = rows[fit].copy(); fp[:, 1] -= nd
        te = rows[(fold == f) & (labels == 1)].copy(); te[:, 1] -= nd
        te = np.unique(te, axis=0)
        deg_d = torch.from_numpy(np.bincount(fp[:, 0], minlength=nd)).long()
        deg_t = torch.from_numpy(np.bincount(fp[:, 1], minlength=nt)).long()
        mt = sample_degree_matched_negatives_exact(T(te), T(labelled), degree_bins(deg_t), nt, g)[0].numpy().T
        md = sample_degree_matched_negatives_exact(T(te[:, ::-1]), T(labelled[:, ::-1]), degree_bins(deg_d), nd,
                                                   g)[0].numpy().T[:, ::-1]
        extra[f"matched_target_f{f}"] = np.c_[mt[:, 0], mt[:, 1] + nd]
        extra[f"matched_drug_f{f}"] = np.c_[md[:, 0], md[:, 1] + nd]
    np.savez(work / f"sae_{ds}_s{seed}_prep.npz", rows=rows, labels=labels, fold=fold, val=val, n_drugs=nd,
             n_targets=nt, **extra)
    both = np.intersect1d(key[labels == 1], key[labels == 0]).size
    print(f"{ds} seed {seed}: {len(pos)} positives, {len(neg)} negatives, {both} pairs with both labels, "
          f"{nd} drugs, {nt} targets", flush=True)


def to_pairs(e, nd):
    """directed (node, node) rows -> unique unordered (drug, target) pairs."""
    e = np.sort(np.asarray(e), axis=1)
    e = np.unique(e, axis=0)
    return np.c_[e[:, 0], e[:, 1] - nd]


def audit_both(nd, nt, tr, te, enc, neg, auc_v):
    out = {}
    for name, (rows, cols, fn) in {"drug_x_target": (nd, nt, lambda a: a.T),
                                   "target_x_drug": (nt, nd, lambda a: a[:, ::-1].T)}.items():
        rep = audit(rows, cols, fn(tr), fn(te), encoder_edges=fn(enc), eval_neg=fn(neg), model_auroc=auc_v)
        o = {}
        for fi in rep.findings:
            ev = fi.evidence or {}
            o[fi.check] = {"status": fi.status, "message": fi.message}
            if fi.check == "model_free_baseline":
                o[fi.check].update(floor=ev.get("reference_floor"), heuristic=ev.get("reference_heuristic"))
        out[name] = o
    best = max(out, key=lambda k: out[k]["model_free_baseline"]["floor"])
    out["floor"] = out[best]["model_free_baseline"]["floor"]
    out["floor_heuristic"] = f"{out[best]['model_free_baseline']['heuristic']} ({best})"
    return out


def report(repo: Path, work: Path, smoke: bool) -> None:
    res = {"meta": {"published": PUBLISHED}, "runs": []}
    for ds in DATASETS:
        _, _, nd, nt = load(repo, ds)
        for p in sorted(work.glob(f"sae_{ds}_s*_released.npz")):
            seed = int(p.stem.split("_s")[1].split("_")[0])
            rec = {"dataset": ds, "seed": seed}
            for step in STEPS:
                q = work / f"sae_{ds}_s{seed}_{step}.npz"
                if not q.exists():
                    continue
                Z = np.load(q)
                folds = []
                for f in range(5):
                    y = Z[f"f{f}_test_labels"]
                    te = Z[f"f{f}_pairs_test"]
                    trp = to_pairs(Z[f"f{f}_train_pos"], nd)
                    tep = to_pairs(te[y == 1], nd)
                    ten = to_pairs(te[y == 0], nd)
                    r = {"last": float(roc_auc_score(y, Z[f"f{f}_last_test"]))}
                    sel = "last"
                    if f"f{f}_best_test" in Z:
                        sel = "best"
                        r["selected"] = float(roc_auc_score(y, Z[f"f{f}_best_test"]))
                        r["selected_epoch"] = int(Z[f"f{f}_best_epoch"])
                    r["audit"] = audit_both(nd, nt, trp, tep, trp, ten, r.get("selected", r["last"]))
                    if step == "validation":
                        sp = Z[f"f{f}_{sel}_test"][y == 1]
                        for k in ("matched_drug", "matched_target"):
                            sn = Z[f"f{f}_{sel}_{k}"]
                            v = float(roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(sn))], np.r_[sp, sn]))
                            r[k] = {"auc": v, "audit": audit_both(nd, nt, trp, tep, trp,
                                                                  to_pairs(Z[f"f{f}_pairs_{k}"], nd), v)}
                    folds.append(r)
                rec[step] = folds
            res["runs"].append(rec)
            print(ds, seed, {s: round(st.mean(x.get("selected", x["last"]) for x in rec[s]), 4)
                             for s in STEPS if s in rec}, flush=True)

    def mm(v):
        return {"mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else 0.0, "n": len(v)}
    summ = {}
    for ds in DATASETS:
        runs = [r for r in res["runs"] if r["dataset"] == ds]
        s = {}
        for step in STEPS:
            rs = [r[step] for r in runs if step in r]
            if not rs:
                continue
            fm = lambda key: [st.mean(x[key] for x in folds) for folds in rs]  # noqa: E731
            s[step] = {"last": mm(fm("last")),
                       "floor": mm([st.mean(x["audit"]["floor"] for x in folds) for folds in rs])}
            if "selected" in rs[0][0]:
                s[step]["selected"] = mm(fm("selected"))
            if step == "validation":
                for k in ("matched_drug", "matched_target"):
                    s[f"{k}"] = {"auc": mm([st.mean(x[k]["auc"] for x in folds) for folds in rs]),
                                 "floor": mm([st.mean(x[k]["audit"]["floor"] for x in folds) for folds in rs])}
        summ[ds] = s
    res["summary"] = summ
    print(json.dumps(summ, indent=1, default=float))
    path = ROOT / f"results/comparison/saegraphdti_rerun{'_smoke' if smoke else ''}.json"
    path.write_text(json.dumps(res, indent=2, default=float))
    print("Wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--dataset")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.prep:
        prep(a.repo, a.work, a.dataset, a.seed)
    if a.report:
        report(a.repo, a.work, a.smoke)
