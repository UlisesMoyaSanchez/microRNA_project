"""
interaction_contrast.py — the super-additivity contrast of E7, per graph and per seed.

Writes results/comparison/interaction_contrast.json and the LaTeX of Table S4.

For the four protocol cells A (seen edges, uniform negatives), B (seen, degree-matched),
C (held out, uniform) and D (held out, degree-matched), the excess of the joint drop over
the sum of the two separate drops is

    I = (A - D) - [(A - B) + (A - C)] = B + C - A - D.

It is computed per seed and then averaged, and also on a logit scale, log(p/(1-p)),
because AUROC is compressed near 1 and two of the six graphs sit above 0.98 in cell A.
On our own graph (D1) the published grid trains cell D on matched negatives while A, B
and C are trained on uniform ones, so a second row scores the uniform-trained model
against matched negatives on held-out edges (cell E).

Usage: python analysis/interaction_contrast.py
"""
from __future__ import annotations

import sys
import json
import logging
import statistics as st
from math import log
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import aggregate_trained_grid as grid  # noqa: E402

COMP = Path("results/comparison")
LABEL = {"canonical5430": "D2, canonical HMDD (generated split)",
         "cksnp_gnn": "D3, CKSNP-GNN", "digamn": "D4, DiGAMN",
         "couplemda": "D5, CoupleMDA", "meahne": "D6, MEAHNE"}
ORDER = ["canonical5430", "cksnp_gnn", "digamn", "couplemda", "meahne"]


def read(name: str) -> dict:
    return json.loads((COMP / f"{name}.json").read_text())


def logit(p: float) -> float:
    return log(p / (1.0 - p))


def contrast(a: float, b: float, c: float, d: float, f=lambda x: x) -> float:
    return f(b) + f(c) - f(a) - f(d)


def own_graph_cells() -> dict[str, dict[str, float]]:
    """A, B from the seen-edges run; C, D, E from the held-out one (E = uniform-trained,
    matched evaluation), each keyed by seed."""
    seen = read("multiseed_seen_edges_test_v3fixed")["cells"]["uniform"]
    held = read("multiseed_auroc_test_v3fixed")["cells"]
    return {"A": seen["uniform"]["auroc"]["per_seed"],
            "B": seen["degree_matched"]["auroc"]["per_seed"],
            "C": held["uniform"]["uniform"]["per_seed"],
            "D": held["degree_matched"]["degree_matched"]["per_seed"],
            "E": held["uniform"]["degree_matched"]["per_seed"]}


def external_cells(graph: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {k: {} for k in "ABCD"}
    for s in grid.SEEDS:
        for key, regime, ev in (("A", "seen", "uniform"), ("B", "seen", "degree_matched"),
                                ("C", "held_out", "uniform"), ("D", "held_out", "degree_matched")):
            if ev == "uniform":
                f = COMP / f"survey_trained_grid_{graph}_{regime}_trainuniform_s{s}.json"
                k = "uniform"
            else:
                f = COMP / f"survey_trained_grid_{graph}_{regime}_s{s}_evalpolicy.json"
                k = f"degree_matched_{grid.MATCHED_POLICY}"
            out[key][str(s)] = json.loads(f.read_text())["results"][k]["auroc"]
    return out


def summarise(cells: dict[str, dict[str, float]], d_cell: str = "D") -> dict:
    seeds = list(cells["A"])
    per_seed = {s: contrast(cells["A"][s], cells["B"][s], cells["C"][s], cells[d_cell][s])
                for s in seeds}
    per_seed_logit = {s: contrast(cells["A"][s], cells["B"][s], cells["C"][s],
                                  cells[d_cell][s], logit) for s in seeds}
    v, w = list(per_seed.values()), list(per_seed_logit.values())
    return {"seeds": seeds,
            "cells": {k: st.mean(cells[k][s] for s in seeds) for k in ("A", "B", d_cell)
                      } | {"C": st.mean(cells["C"][s] for s in seeds)},
            "per_seed": per_seed, "mean": st.mean(v), "min": min(v), "max": max(v),
            "sd": st.stdev(v), "positive_seeds": sum(x > 0 for x in v), "n_seeds": len(v),
            "per_seed_logit": per_seed_logit, "mean_logit": st.mean(w),
            "positive_seeds_logit": sum(x > 0 for x in w)}


def row(label: str, r: dict) -> str:
    return (f"{label} & {r['mean']:+.3f} & {r['min']:+.3f} to {r['max']:+.3f} & "
            f"{r['positive_seeds']}/{r['n_seeds']} & {r['mean_logit']:+.2f} & "
            f"{r['positive_seeds_logit']}/{r['n_seeds']} \\\\")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger(__name__)

    own = own_graph_cells()
    out = {"own_published": summarise(own, "D"), "own_uniform_trained": summarise(own, "E")}
    for g in ORDER:
        out[g] = summarise(external_cells(g))
    for k, r in out.items():
        log.info(f"{k:<22} I {r['mean']:+.4f} ({r['min']:+.4f} to {r['max']:+.4f}), "
                 f"{r['positive_seeds']}/{r['n_seeds']} positive; "
                 f"logit {r['mean_logit']:+.3f}, {r['positive_seeds_logit']}/{r['n_seeds']} positive")

    (COMP / "interaction_contrast.json").write_text(json.dumps(
        out | {"generated_utc": datetime.now(timezone.utc).isoformat()}, indent=2))

    body = [row("D1, our graph (grid as published)", out["own_published"]),
            row("\\quad uniform-trained throughout", out["own_uniform_trained"])]
    body += [row(LABEL[g], out[g]) for g in ORDER]
    tex = r"""\begin{table}[!htbp]
\caption{The super-additivity contrast of \S4.6 of the article, per graph. For the four protocol
cells $A$ (seen edges, uniform negatives), $B$ (seen, degree-matched), $C$ (held out, uniform) and
$D$ (held out, degree-matched), $I = (A-D) - [(A-B)+(A-C)] = B+C-A-D$ is the amount by which the
joint AUROC drop exceeds the sum of the two separate drops. It is computed per seed, over the same
four seeds as Table~1 of the article, and then averaged. On our own graph the published grid trains
cell $D$ on degree-matched negatives and the other three on uniform ones; the second row instead
scores the uniform-trained model against degree-matched negatives on held-out edges, so that all
four cells come from one training arm. On the five external graphs training follows the evaluation
sampler in both rows of the grid. The last two columns repeat the contrast on a logit scale,
$\log\frac{p}{1-p}$, which does not compress near 1: it keeps the same sign on D2--D5 and changes it
on D1 and D6, the two graphs whose cell $A$ exceeds 0.98. The contrast is therefore reported on the
AUROC scale, the one this literature reports, and is not read as an interaction on a latent
discriminability scale. Computed by \texttt{analysis/interaction\_contrast.py}.}
\label{tab:interaction}
\footnotesize
\begin{tabularx}{\textwidth}{@{}Lccccc@{}}
\hline
 & \multicolumn{3}{c}{AUROC scale} & \multicolumn{2}{c}{Logit scale} \\
\cline{2-4}\cline{5-6}
Graph & Mean $I$ & Range over seeds & Positive & Mean $I$ & Positive \\
\hline
""" + "\n".join(body) + r"""
\hline
\end{tabularx}
\end{table}
"""
    p = Path("manuscript/jbi/tables/tableS4_interaction.tex")
    p.write_text(tex)
    log.info(f"Wrote {p} and {COMP / 'interaction_contrast.json'}")


if __name__ == "__main__":
    main()
