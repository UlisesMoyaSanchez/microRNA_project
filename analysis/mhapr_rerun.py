"""
mhapr_rerun.py -- DTI-MHAPR's own released code (yang2025dtimhapr, drug-target), as released and corrected.

DTI-MHAPR (github.com/Yang06092/MHAPR-DTI @ e595e9b, MIT; data in data_DC.rar / data_FSL.rar, extracted next to
the clone) reports AUROC 0.9950 (DC) and 0.9890 (FSL) by fivefold cross-validation. Its pipeline: a
heterogeneous graph attention network (HAN, PyG HANConv) over the interaction graph, node features = mean of a
Gaussian interaction-profile (GIP) kernel and a sequence/structure similarity; the HAN's per-node embeddings of
every layer are concatenated, reduced by PCA (99.8% variance) and fed, pair by pair, to a random forest
(300 trees, depth 20) whose test AUROC is the reported number. What its released code does (src/utils.py,
src/train_model.py, src/models/*):

  * get_data() builds the HAN graph from EVERY positive of d_t.csv: test pairs are message-passing edges;
  * d_gs.csv / t_gs.csv are exactly the GIP kernels of the full matrix (max |diff| 1e-16), test included;
  * negatives: torch.randint over all zero cells, with replacement, as many as positives (get_data is called
    twice in main.py; the second draw is the one used); KFold(5, shuffle, random_state=120) over all samples;
  * the HAN embeddings fed to PCA + RF are saved at the epoch with the best TEST AUROC (concat_same_m_d_all);
  * main.py sets epochs = 2; the text says 500 (used here); its parameter grid's single setting is used
    (hidden 256, 8 heads, 6 layers).

Steps (per seed, five folds):
  released    as above; RF AUROC on the test fold (and the HAN's own best-test AUROC, for reference)
  leakfree    graph from the fold's training positives only; GIP recomputed from them (their GIP_kernel);
              embeddings still taken at the best test epoch
  validation  leakfree, with one eighth of the training samples held out: HAN epoch chosen on their AUROC,
              RF trained on the rest; + the step's RF scored on degree-matched test negatives (row kept / column
              kept, exact sampler, training degrees, every positive excluded)
protocheck 0.2.0 audits each scored set in both orientations (report mode, mirna_ms env).

Usage (training/slurm_mhapr_rerun.sh):
  python analysis/mhapr_rerun.py --run --repo R --dataset DC --seed S --step STEP --work W   (venv mhapr_py310)
  python analysis/mhapr_rerun.py --report --work W [--smoke]                                   (mirna_ms)
Writes results/comparison/mhapr_rerun.json (suffix _smoke with --smoke).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["DC", "FSL"]
STEPS = ["released", "leakfree", "validation"]
PUBLISHED = {"DC": 0.9950, "FSL": 0.9890}


def run(repo: Path, ds: str, seed: int, step: str, work: Path, epochs: int) -> None:
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from sklearn.decomposition import PCA
    from sklearn import ensemble
    from sklearn.model_selection import KFold
    sys.path.insert(0, str(repo / "src"))
    from utils import get_data, get_Hdata          # their data builder
    from models.feature_extraction import HAN      # their model (src/models is a namespace package, so this
    from GIP_kernel import GIP_kernel              # repo, whose models/ is a regular one, joins the path after)
    sys.path.append(str(ROOT))
    from training.splits import degree_bins, sample_degree_matched_negatives_exact

    class Paths:                                    # their Data_paths, pointed at the extracted dataset
        def __init__(self):
            p = str(repo / f"data_{ds}") + "/"
            self.dt = p + "d_t.csv"
            self.dd = [p + "d_gs.csv", p + "d_ss.csv"]
            self.tt = [p + "t_gs.csv", p + "p_ss.csv"]

    class Params:                                   # their Config + best_param_search
        self_encode_len, hidden_channels, num_heads, num_layers, kfold, globel_random = 256, 256, 8, 6, 5, 120

    torch.manual_seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)   # their set_seed(521)
    np.random.seed(seed)
    fp = Paths()
    data, y, edges = get_data(file_pair=fp, params=Params)              # main.py calls it twice;
    data, y, edges = get_data(file_pair=fp, params=Params)              # the second draw is used
    A = pd.read_csv(fp.dt, header=None).values
    n_r, n_c = A.shape
    yv = y.numpy().ravel()
    E = edges.numpy()                                                   # (2, n) row, col
    ss_r = pd.read_csv(fp.dd[1], header=None).values
    ss_c = pd.read_csv(fp.tt[1], header=None).values
    out = {"pairs": E.T, "labels": yv, "n_rows": n_r, "n_cols": n_c}
    kf = KFold(n_splits=Params.kfold, shuffle=True, random_state=Params.globel_random)
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    allpos = np.argwhere(A != 0)
    for f, (tr, te) in enumerate(kf.split(np.arange(len(yv)))):
        t0 = time.time()
        val = np.array([], int)
        if step == "validation":
            m = rng.random(len(tr)) < 1 / 8
            tr, val = tr[~m], tr[m]
        fd = data
        if step != "released":
            trp = E[:, tr][:, yv[tr] == 1]
            At = np.zeros_like(A, dtype=float)
            At[trp[0], trp[1]] = 1
            x1 = torch.tensor(np.mean([GIP_kernel(At), ss_r], 0), dtype=torch.float32)
            x2 = torch.tensor(np.mean([GIP_kernel(At.T), ss_c], 0), dtype=torch.float32)
            fd = get_Hdata(x1, x2, torch.tensor(np.unique(trp.T, axis=0).T, dtype=torch.long), At)
        model = HAN(Params.hidden_channels, num_heads=Params.num_heads, num_layers=Params.num_layers, data=fd)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0002)
        dtemp = copy.deepcopy(fd)
        sel_idx = val if step == "validation" else te                   # their selection uses the test fold
        best, best_auc, han_test = None, -1.0, None
        model.train()
        for epoch in range(1, epochs + 1):                              # train_model's loop
            optimizer.zero_grad()
            out_t = model(dtemp, edge_index=edges)
            loss = F.binary_cross_entropy_with_logits(out_t[tr], y[tr])
            loss.backward()
            optimizer.step()
            if epoch % 2 == 0:                                          # print_epoch = 2
                model.eval()
                with torch.no_grad():
                    o = model(dtemp, edge_index=edges).numpy().ravel()
                a_sel = roc_auc_score(yv[sel_idx], o[sel_idx])
                if a_sel > best_auc:
                    best_auc = a_sel
                    best = {k: v.detach().numpy().copy() for k, v in model.save_data.items()}
                    han_test = roc_auc_score(yv[te], o[te])
                model.train()
        pca_r, pca_c = PCA(n_components=0.9980), PCA(n_components=0.9980)   # PCA_model.py
        Zr, Zc = pca_r.fit_transform(best["n1"]), pca_c.fit_transform(best["n2"])
        feat = lambda P: np.concatenate((Zr[P[:, 0]], Zc[P[:, 1]]), axis=1)  # noqa: E731
        rf = ensemble.RandomForestClassifier(n_estimators=300, max_depth=20, random_state=seed)
        rf.fit(feat(E[:, tr].T), yv[tr])
        out[f"f{f}_train"], out[f"f{f}_test"], out[f"f{f}_val"] = tr, te, val
        out[f"f{f}_rf_test"] = rf.predict_proba(feat(E[:, te].T))[:, 1]
        out[f"f{f}_han_test_auc"] = han_test
        if step == "validation":
            fitp = E[:, tr][:, yv[tr] == 1].T
            tep = np.unique(E[:, te][:, yv[te] == 1].T, axis=0)
            T = lambda x: torch.from_numpy(np.ascontiguousarray(x.T)).long()  # noqa: E731
            dc = torch.from_numpy(np.bincount(fitp[:, 1], minlength=n_c)).long()
            dr = torch.from_numpy(np.bincount(fitp[:, 0], minlength=n_r)).long()
            mc = sample_degree_matched_negatives_exact(T(tep), T(allpos), degree_bins(dc), n_c, g)[0].numpy().T
            mr = sample_degree_matched_negatives_exact(T(tep[:, ::-1]), T(allpos[:, ::-1]), degree_bins(dr), n_r,
                                                       g)[0].numpy().T[:, ::-1]
            mr = np.ascontiguousarray(mr)
            out[f"f{f}_test_pos"] = tep
            out[f"f{f}_rf_testpos"] = rf.predict_proba(feat(tep))[:, 1]
            for k, M in (("matched_col", mc), ("matched_row", mr)):
                out[f"f{f}_{k}"] = M
                out[f"f{f}_rf_{k}"] = rf.predict_proba(feat(M))[:, 1]
        print(f"{ds} seed {seed} {step} fold {f}: RF test AUROC "
              f"{roc_auc_score(yv[te], out[f'f{f}_rf_test']):.4f}, HAN {han_test:.4f} [{time.time() - t0:.0f}s]",
              flush=True)
    np.savez_compressed(work / f"mhapr_{ds}_s{seed}_{step}.npz", epochs=epochs, **out)


def audit_both(nr, nc, tr, te, enc, neg, auc_v):
    sys.path.insert(0, str(ROOT))
    from protocheck.audit import audit
    res = {}
    for name, (rows, cols, fn) in {"row_x_col": (nr, nc, lambda a: a.T),
                                   "col_x_row": (nc, nr, lambda a: a[:, ::-1].T)}.items():
        rep = audit(rows, cols, fn(tr), fn(te), encoder_edges=fn(enc), eval_neg=fn(neg), model_auroc=auc_v)
        o = {}
        for fi in rep.findings:
            ev = fi.evidence or {}
            o[fi.check] = {"status": fi.status, "message": fi.message}
            if fi.check == "model_free_baseline":
                o[fi.check].update(floor=ev.get("reference_floor"), heuristic=ev.get("reference_heuristic"))
        res[name] = o
    best = max(res, key=lambda k: res[k]["model_free_baseline"]["floor"])
    res["floor"] = res[best]["model_free_baseline"]["floor"]
    res["floor_heuristic"] = f"{res[best]['model_free_baseline']['heuristic']} ({best})"
    return res


def report(work: Path, smoke: bool) -> None:
    res = {"meta": {"published": PUBLISHED}, "runs": []}
    for ds in DATASETS:
        for p in sorted(work.glob(f"mhapr_{ds}_s*_released.npz")):
            seed = int(p.stem.split("_s")[1].split("_")[0])
            rec = {"dataset": ds, "seed": seed}
            for step in STEPS:
                q = work / f"mhapr_{ds}_s{seed}_{step}.npz"
                if not q.exists():
                    continue
                Z = np.load(q)
                P, yv, nr, nc = Z["pairs"], Z["labels"], int(Z["n_rows"]), int(Z["n_cols"])
                allpos = np.unique(P[yv == 1], axis=0)
                folds = []
                for f in range(5):
                    tr, te = Z[f"f{f}_train"], Z[f"f{f}_test"]
                    trp = np.unique(P[tr][yv[tr] == 1], axis=0)
                    tep = np.unique(P[te][yv[te] == 1], axis=0)
                    ten = np.unique(P[te][yv[te] == 0], axis=0)
                    enc = allpos if step == "released" else trp
                    v = float(roc_auc_score(yv[te], Z[f"f{f}_rf_test"]))
                    r = {"auc": v, "han_test": float(Z[f"f{f}_han_test_auc"]),
                         "audit": audit_both(nr, nc, trp, tep, enc, ten, v)}
                    if step == "validation":
                        sp = Z[f"f{f}_rf_testpos"]
                        for k in ("matched_row", "matched_col"):
                            sn = Z[f"f{f}_rf_{k}"]
                            m = float(roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(sn))], np.r_[sp, sn]))
                            r[k] = {"auc": m, "audit": audit_both(nr, nc, trp, Z[f"f{f}_test_pos"], trp,
                                                                  Z[f"f{f}_{k}"], m)}
                    folds.append(r)
                rec[step] = folds
            res["runs"].append(rec)
            print(ds, seed, {s: round(st.mean(x["auc"] for x in rec[s]), 4) for s in STEPS if s in rec}, flush=True)

    def mm(v):
        return {"mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else 0.0, "n": len(v)}
    summ = {}
    for ds in DATASETS:
        runs = [r for r in res["runs"] if r["dataset"] == ds]
        s = {}
        for step in STEPS:
            rs = [r[step] for r in runs if step in r]
            if rs:
                s[step] = {"auc": mm([st.mean(x["auc"] for x in fo) for fo in rs]),
                           "han_test": mm([st.mean(x["han_test"] for x in fo) for fo in rs]),
                           "floor": mm([st.mean(x["audit"]["floor"] for x in fo) for fo in rs])}
                if step == "validation":
                    for k in ("matched_row", "matched_col"):
                        s[k] = {"auc": mm([st.mean(x[k]["auc"] for x in fo) for fo in rs]),
                                "floor": mm([st.mean(x[k]["audit"]["floor"] for x in fo) for fo in rs])}
        summ[ds] = s
    res["summary"] = summ
    print(json.dumps(summ, indent=1, default=float))
    path = ROOT / f"results/comparison/mhapr_rerun{'_smoke' if smoke else ''}.json"
    path.write_text(json.dumps(res, indent=2, default=float))
    print("Wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--dataset")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--step", choices=STEPS)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.run:
        run(a.repo, a.dataset, a.seed, a.step, a.work, a.epochs)
    if a.report:
        report(a.work, a.smoke)
