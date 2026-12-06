"""
saegraphdti_rerun_run.py -- trains SaeGraphDTI's own released model on one dataset / seed / step (all five folds).
Runs in the saegraph_py310 venv (PyTorch 2.1.2, PyG 2.4.0, selfies, as its README asks). Driven by
training/slurm_saegraphdti_rerun.sh; analysis/saegraphdti_rerun.py prepares the folds and reports.

Their modules (configs.py, utils.py, data.py, model.py, main.py's get_train_test_in_folds) are imported from the
clone unmodified, with the dataset chosen as their README says (configs.current_dataset) and the shipped best
configuration loaded (load_best_configs=True). The training loop is main.py's, line for line, plus bookkeeping:
the scores of every evaluation set are kept at the last epoch (their report) and at the epoch with the best
validation AUROC (when a validation set exists).

Steps:
  released    their bidirectional split (each pair added in both directions BEFORE the fold split), their
              shipped similarity networks (all interactions), last epoch
  pairsplit   folds over unordered pairs, both directions of a pair (and both labels of a doubly-labelled pair)
              in the same fold; shipped similarity
  foldsim     pairsplit + drug-drug and target-target networks rebuilt by their GraphData from Pearson
              similarities of the fold's training interactions only (their get_topological_similarity)
  validation  foldsim with one eighth of the training pairs held out (their positives also removed from the
              similarity) to choose the epoch; extra evaluation sets: degree-matched negatives
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np


def pearson_rows(M):
    """their get_topological_similarity (np.corrcoef of two rows, rounded to 3 decimals) for all row pairs;
    the diagonal stays 0 as in their loop; rows without variance give NaN in their code, set to 0 here."""
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(M)
    C = np.round(C, 3)
    C[np.isnan(C)] = 0.0
    np.fill_diagonal(C, 0.0)
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--step", choices=["released", "pairsplit", "foldsim", "validation"], required=True)
    ap.add_argument("--epochs", type=int, default=0, help="0 = the shipped configuration's num_epoch")
    a = ap.parse_args()
    work = a.work.resolve()
    os.chdir(a.repo)                      # their paths are relative to the repository root
    sys.path.insert(0, str(a.repo.resolve()))
    import configs
    configs.current_dataset = configs.DatasetWithConfigs(a.dataset, load_best_configs=True)
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import data as their_data
    import main as their_main             # sets random/torch/np seeds to 0 on import, as their script does
    from model import AllModel
    from sklearn.metrics import roc_auc_score

    cfg = configs.current_dataset.configs
    num_epoch = a.epochs or cfg["num_epoch"]
    random.seed(a.seed); torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    P = np.load(work / f"sae_{a.dataset}_s{a.seed}_prep.npz")
    nd = int(P["n_drugs"])

    def build(sim=None):
        if sim is not None:
            their_data.get_drug_topological_similarity_by_index = lambda: sim[0].tolist()
            their_data.get_target_topological_similarity_by_index = lambda: sim[1].tolist()
        return their_data.GraphData()

    graph = build()
    drug_features = torch.tensor(graph.drug_features, dtype=torch.int32).to(dev)
    target_features = torch.tensor(graph.target_features, dtype=torch.int32).to(dev)

    if a.step == "released":
        pos = their_data.convert_to_bidirectional(graph.positive_edges)
        neg = their_data.convert_to_bidirectional(graph.negative_edges)
        tr_f, te_f = their_main.get_train_test_in_folds(pos, neg, cfg["num_folds"], shuffle=True)
        folds = [(np.array(tr[0]).T, np.array(tr[1]), np.array(te[0]).T, np.array(te[1])) for tr, te in zip(tr_f, te_f)]
    else:
        rows, lab, fold = P["rows"], P["labels"], P["fold"]   # rows: (k, 2) drug, target+nd; one direction
        val = P["val"] if a.step == "validation" else np.zeros(len(rows), bool)
        both = lambda r: np.r_[r, r[:, ::-1]]                   # noqa: E731
        folds = []
        for f in range(cfg["num_folds"]):
            trm, tem = (fold != f) & ~val, fold == f
            folds.append((both(rows[trm]), np.r_[lab[trm], lab[trm]], both(rows[tem]), np.r_[lab[tem], lab[tem]]))

    out = {}
    for f, (tr_e, tr_y, te_e, te_y) in enumerate(folds):
        t0 = time.time()
        g = graph
        if a.step in ("foldsim", "validation"):
            fit = (P["fold"] != f) & (P["labels"] == 1)
            if a.step == "validation":
                fit &= ~P["val"]
            M = np.zeros((nd, int(P["n_targets"])))
            r = P["rows"][fit]
            M[r[:, 0], r[:, 1] - nd] = 1
            g = build((pearson_rows(M), pearson_rows(M.T)))
        train_positive = tr_e[tr_y == 1].T.tolist()
        model = AllModel(drug_num_embeddings=torch.max(drug_features) + 1,
                         target_num_embeddings=torch.max(target_features) + 1,
                         drug_edges=torch.tensor(their_data.convert_to_bidirectional(g.drug_edges), dtype=torch.int64).to(dev),
                         target_edges=torch.tensor(their_data.convert_to_bidirectional(g.target_edges), dtype=torch.int64).to(dev),
                         train_positive_edges=torch.tensor(train_positive, dtype=torch.int64).to(dev)).to(dev)
        loss_fc = nn.BCELoss().to(dev)
        optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=cfg["step_size"], gamma=cfg["gamma"])
        train_edges = torch.tensor(tr_e.T, dtype=torch.int64).to(dev)
        train_labels = torch.tensor(tr_y, dtype=torch.float32).to(dev)
        sets = {"test": te_e}
        if a.step == "validation":
            vrows = P["rows"][(P["fold"] != f) & P["val"]]
            sets["val"] = np.r_[vrows, vrows[:, ::-1]]
            vlab = P["labels"][(P["fold"] != f) & P["val"]]
            val_y = np.r_[vlab, vlab]
            for k in ("matched_drug", "matched_target"):
                m = P[f"{k}_f{f}"]
                sets[k] = np.r_[m, m[:, ::-1]]
        tens = {k: torch.tensor(v.T, dtype=torch.int64).to(dev) for k, v in sets.items()}
        best_val, best = -1.0, None
        for epoch in range(num_epoch):                       # main.py's loop
            model.train()
            train_predicts = model(drug_features, target_features, train_edges).to(dev)
            train_loss = loss_fc(train_predicts, train_labels)
            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()
            scheduler.step()
            model.eval()
            with torch.no_grad():
                sc = {k: model.predict(drug_features, target_features, v).cpu().numpy() for k, v in tens.items()}
            if "val" in sc:
                v = roc_auc_score(val_y, sc["val"])
                if v > best_val:
                    best_val, best = v, dict(sc, epoch=epoch)
        last = sc
        out[f"f{f}_test_labels"] = te_y
        for k, v in last.items():
            out[f"f{f}_last_{k}"] = v
        if best is not None:
            out[f"f{f}_best_epoch"] = best["epoch"]
            for k, v in best.items():
                if k != "epoch":
                    out[f"f{f}_best_{k}"] = v
        for k, v in sets.items():
            out[f"f{f}_pairs_{k}"] = v
        out[f"f{f}_train_pos"] = tr_e[tr_y == 1]
        print(f"{a.dataset} seed {a.seed} {a.step} fold {f}: test AUROC (last) "
              f"{roc_auc_score(te_y, last['test']):.4f} [{time.time() - t0:.0f}s]", flush=True)
    np.savez_compressed(work / f"sae_{a.dataset}_s{a.seed}_{a.step}.npz", epochs=num_epoch, **out)


if __name__ == "__main__":
    main()
