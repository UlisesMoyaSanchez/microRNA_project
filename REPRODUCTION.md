# Reproducing the eight experiments (E1–E8)

This file maps each experiment of the paper to the code that produced it: the entry point, the
configuration, the seeds, the result files, and where the number appears in the manuscript. It exists
so that a reader can reconstruct the protocol we actually ran rather than infer it from the article,
which is the failure mode the paper itself is about.

The experiments, their questions and their main results are listed in Table 2 of the manuscript
(`manuscript/jbi/tables/table_experiments.tex`). The graphs D1–D8 are its Table 1.

**The table filenames do not match the table numbers.** `table6_protocol_grid.tex` is Table 3,
`table5_hmdd_survey_audit.tex` is Table 4, `table_own_code.tex` is Table 5,
`table5_correct_protocol_checklist.tex` is Table 6. In the supplement, `tableS3_protocheck_cases.tex`
is Table S2 and `tableS17_e4_datasets.tex` is Table S3.
The numbers below are the ones the article prints; match on the label (`\label{tab:...}`), not on the
filename.

Companion files, which this guide does not duplicate:

| File | What it holds |
|---|---|
| `analysis/E4_RERUNS.md` | For each of the fourteen E4 papers: source repository, commit, licence, and what had to be bridged for its code to run |
| `analysis/E4_STEP_RESULTS.md` | The full correction sequence of every E4 rerun, step by step, with the floor at each step |
| `analysis/PROTOCHECK_AUDITS.md` | The case-by-case account behind Table S2, including what the tool cannot see in each case |
| `results/PROTOCOLO_Y_CIFRAS_VIGENTES.md` | Which figures are current and which were superseded |
| `BITACORA.md` | Dated log of every run, with job numbers |

---

## Before running anything

**Environment.** `bash envs/setup_env.sh`, then the `mirna_ms` environment. The E4 reruns are the
exception: each paper's code runs in its own environment, since several need old versions of Python,
MXNet or DGL. `analysis/E4_RERUNS.md` gives the requirement per paper.

**Data.** The graphs D1–D6 are built by `data/01_download/` and `data/03_build_graph/`; D7 and D8 are
downloaded by the OGB package at run time. The surveyed papers' own data, used by E4, is **not
redistributed here**: each rerun imports the released modules from a separate clone at the commit
`analysis/E4_RERUNS.md` names. Table S3 of the supplement records what data each paper runs on.

**The `sbatch` scripts are a record, not a working invocation.** Every `training/slurm_*.sh` targets
`--partition=dgx_large` and sources `/shared/apps/Python/Tensorflow/3.11.6/etc/profile.d/conda.sh`.
Since December 2026 `dgx_large` is reserved for administrators and that `conda.sh` no longer exists,
so the scripts record the resource profile each job was run under, not a command that will run today.
The `python ...` line inside each is the portable part, and is what this guide quotes. Paths inside
the configs are absolute under `/raid/home/umoya/`, and have to be repointed off that cluster.

**Seeds.** The two halves of the study use different seed sets, which is easy to get wrong:

| Where | Seeds | Defined in |
|---|---|---|
| Our own graph, D1 (E1, E7) | 7, 123, 777, 2024 | `training/aggregate_seeds.py` (`--seeds` default); one config per seed, `configs/config_v3fixed_*_s<seed>.yaml` |
| The five external graphs, D2–D6 (E1, E2, E3, E8 controls) | 42, 7, 123, 2024 | `analysis/aggregate_trained_grid.py::SEEDS` |
| The E4 reruns | three to five per paper, listed per paper | `analysis/E4_RERUNS.md` |

The base configs without a `_s<seed>` suffix carry `seed: 42` internally. For our own graph that
seed-42 run is **not** part of the published mean; the mean is over the four seeds above.

**Two implementation details the article now states explicitly**, because a reimplementation that
misses them will not match our numbers:

1. In the corrected protocol, 30% of the training edges are held out as supervision. On our graph
   those edges are also kept out of the encoder (`training/train.py:294`); on the five external
   graphs they re-enter the encoder's view (`training/train_survey_bipartite.py:176`), deliberately,
   so that supervision and scored pairs are identical between the two arms and the only difference is
   whether the scored edges are visible. Held-out test edges enter the encoder in neither case
   (`training/splits.py::assert_no_edge_leakage`).
2. The uniform negative sampler keeps the source node fixed on the external graphs
   (`training/eval_topology_baseline.py:63`) and in `protocheck` (`protocheck/checks.py:143`), but
   not in the conventional arm of our own graph, where `LinkSampler`'s uniform branch draws both ends
   of the pair (`training/splits.py:437`).

---

## E1 — Does the inflation occur on other graphs?

Our architecture retrained from scratch under both arms on D1–D6, four seeds, each arm against its
own model-free floor.

**The five external graphs (D2–D6).** One job per cell of the grid: graph × regime × negative type ×
seed.

```bash
# PAPER in: canonical5430 cksnp_gnn couplemda digamn meahne
# REGIME in: held_out seen        NEGATIVES in: degree_matched uniform
python training/train_survey_bipartite.py \
    --config configs/config_survey_<PAPER>_<REGIME>.yaml \
    --seed <42|7|123|2024> [--negatives uniform]
```

Prerequisite: `data/03_build_graph/build_survey_bipartite_graph.py --paper <PAPER>`, which writes
`data/graphs_survey/<PAPER>/hetero_graph.pt`. The graph and regime are fixed by the config; the seed
and the negative type are flags. `edge_regime` is the only difference between a config and its `seen`
sibling.

Outputs, in `results/comparison/`:
`survey_trained_grid_<graph>_<regime>[_trainuniform]_s<seed>[_evalpolicy].json`, where
`_trainuniform` marks the uniform-trained arm and `_evalpolicy` the rescoring with the exact
degree-matched sampler.

**Our own graph (D1).** See E7 below; D1's cells are the same runs.

**Aggregation.** `python analysis/aggregate_trained_grid.py` →
`results/comparison/trained_grid_summary.json`. Read its docstring before using it: every cell is
filled from the arm trained on the negatives it is scored against, and the file explains why the
looser convention used for the figures inverts two cells.

Manuscript: §4.1, Table 3.

---

## E2 — How much does each failure contribute without a trained model?

The four model-free heuristics across the protocol grid on D2–D6, no model involved.

```bash
python data/01_download/inspect_hmdd_survey_sources.py   # must pass first
python training/eval_hmdd_survey_topology_baseline.py \
    --config configs/config_hmdd_survey_<PAPER>.yaml \
    --edge-regime <held_out|seen> --seed <42|7|123|2024>
```

The prerequisite script writes `results/comparison/hmdd_survey_protocol_verification.json`; do not
trust a floor whose `all_checks_passed` is not `true`. Outputs are
`hmdd_survey_topology_baseline_<paper>[_seen][_s<seed>][_policyexactnb].json`. The `_seen` suffix
exists so a conventional-protocol run can never overwrite a corrected one.

`training/slurm_survey_floor_seeds.sh` records the loop that produced all four seeds of both regimes
for the five papers.

**Which sampler the floors use.** The published floors are computed with the exact degree-matched
sampler and a nearest-bin fallback (`policyexactnb`), adopted on 2026-11-03 after an independent
audit traced a 0.011–0.019 discrepancy to the previous 16-draw retry sampler
(`analysis/aggregate_trained_grid.py::MATCHED_POLICY`, `BITACORA.md` 2026-11-02/03). Files without
that suffix are the earlier sampler and are kept for provenance only.

Manuscript: §4.1, Table 3.

---

## E3 — How far above the model-free floor are published numbers?

The same script as E2, run with each paper's own negative ratio and its released code's sampler, read
against the number that paper published. The seven cases are the manuscript's Table 4
(`tables/table5_hmdd_survey_audit.tex`); the heuristics see held-out edges only.

Configs: `configs/config_hmdd_survey_<paper>.yaml`, one per paper, including the four MGCNSS fold
variants `_f71` to `_f74`. The per-paper negative sampler is set in the config, since it follows each
paper's released code (or its text, for MEAHNE).

Manuscript: §4.2, Table 4.

---

## E4 — Does a paper's own model clear the floor once its protocol is corrected?

Fourteen papers rerun with their own released code, in three cumulative steps: as released, then each
leak removed with the epoch chosen on validation, then scored against degree-matched negatives
without retraining.

One script per paper in `analysis/`, each with a `training/slurm_<paper>_rerun.sh` wrapper:

```bash
python analysis/nimgsa_rerun.py        # and: hybridgnn, couplemda, digamn, hlgnn, cksnp,
                                       # mgcnss, hmcda, higldp, saegraphdti, mhapr, hgdti,
                                       # ngcn, kmerpmtf
```

Outputs are `results/comparison/<paper>_rerun[_<variant>].json`, where the variant records a seed, a
species, a negative ratio or a dataset (for example `kmerpmtf_rerun_Oryza_sativa.json`,
`ngcn_rerun_r10.json`, `hgdti_rerun_s10.json`). Every rerun scores its floor with `protocheck` on the
same pairs as the model.

**Read `analysis/E4_RERUNS.md` before rerunning any of these.** It gives the source commit, the
licence, and the bridge each one needed: several do not import as published, one ships a module only
as Python 3.6 bytecode, and one runs under MXNet. No third-party code is vendored in this
repository, and no released module was modified.

Manuscript: §4.3, Table 5 (`tables/table_own_code.tex`), with the per-step detail in
`analysis/E4_STEP_RESULTS.md` and the data of each paper in Table S3 of the supplement.

---

## E5 — Does the model-free floor behave the same outside this literature?

One-hop forms of the same heuristics on OGB's `ogbl-ddi` and `ogbl-ppa`, scored in Hits@K against the
public leaderboards, leak-checked at run time.

```bash
python training/eval_ogb_topology_baseline.py --config configs/config_ogb_ddi.yaml --split test
python training/eval_ogb_topology_baseline.py --config configs/config_ogb_ppa.yaml --split test
```

Outputs: `ogb_<ddi|ppa>_topology_baseline_<valid|test>.json`, plus
`ogb_protocol_verification.json`. Both splits were run; the manuscript reports test.

Manuscript: §4.4.

---

## E6 — Why is the model-free floor high on some graphs?

Positives thinned from 100% to 10% within each graph, five seeds per point, plus D2 with empty
candidate columns added. The within-graph dose-response replaces a between-graph correlation on n=5
that could not carry a mechanism claim; the script's docstring states the prediction and its control
before the result.

```bash
python analysis/density_sweep.py --graph all --seeds 5
python analysis/graph_candidate_stats.py
```

Outputs: `density_sweep_<graph>.json` for each of the five graphs, `density_sweep_padding.json` for
the empty-column arm, and `graph_candidate_stats.json`.

Manuscript: §4.5.

---

## E7 — Does the inflation follow the protocol or the model?

Our graph, D1: the transformer over the 2×2 grid at four seeds, and four trained models over it at
one run each, with a random-score reference, all against the model-free floor.

**Training.** One config per cell and seed, `configs/config_v3fixed_<arm>[_uniform][_s<seed>].yaml`,
where `<arm>` is `transductive` (edges seen, the conventional protocol) or `edgesplit` (edges held
out, corrected), and `_uniform` selects uniform negatives through `training.hard_negatives`:

```bash
sbatch --export=ALL,CONFIG=configs/config_v3fixed_edgesplit_s7.yaml training/slurm_train.sh
# locally: torchrun --standalone --nproc_per_node=<n> training/train.py --config <config>
```

Each writes to its own `checkpoints_v3fixed_*` directory. The transductive arm logs a warning at
start-up naming itself as the deliberate leak.

**Evaluation and aggregation.**

```bash
python training/eval_heldout_grid.py --config <config> --checkpoint <ckpt> --split test
python training/aggregate_seeds.py --split test --checkpoint-prefix checkpoints_v3fixed
```

→ `multiseed_auroc_test_v3fixed.json` (held-out arm, trained/eval matched) and
`multiseed_seen_edges_test_v3fixed.json` (edges-seen arm). `analysis/make_manuscript_figures.py::load_headline_grid`
reads exactly these two files, in that split of roles.

**The four architectures and the random reference** come from
`python training/run_baselines.py --config configs/config_v3fixed_baselines_<arm>[_uniform].yaml` →
`comparison_table_checkpoints_v3fixed_baselines_*.json`.

One caveat is carried in `aggregate_seeds.py`'s own output and repeated here: the "edges seen in
training" reference pair hardcoded in `eval_heldout_grid.py` comes from the original single-seed
transductive run, so any attribution that subtracts from it inherits n=1. Table S1's architecture
grid is a single run per model, and its HGT row is a one-GPU retraining, not the four-GPU headline
model.

Manuscript: §4.6, Figure 2, Table S1 of the supplement.

---

## E8 — What does `protocheck` find, and does it flag what it is meant to?

Two halves: controls whose true state is known by construction, and seven published evaluations.

```bash
python -m pytest tests/test_protocheck.py -q      # parity with the torch scorers
python analysis/validate_protocheck.py            # D2-D6, 2x2 grid, 4 seeds: 80 audits
python analysis/validate_protocheck_ogb.py        # D7, homogeneous mode
```

Outputs: `protocheck_validation.json` and `protocheck_validation_ogb_ddi.json`. The published-work
audits are `protocheck_nimgsa.json`, `protocheck_mgcnss.json` and the per-paper audits embedded in
the E4 rerun files, written up case by case in `analysis/PROTOCHECK_AUDITS.md`.

The vendored `protocheck/` folder here is a frozen copy; the tool itself, with its own tests and CI,
is at <https://github.com/UlisesMoyaSanchez/protocheck>. Audits must be run with the version the
manuscript names, since 0.2.0 changed two verdicts: it adds the encoder's returned input to the floor
under leakage, and never reports a margin over a leaked floor as `ok`.

Manuscript: §4.7 and §5.1, Table S2 of the supplement
(`tables/tableS3_protocheck_cases.tex`, whose filename does not match its number).

---

## What this repository cannot reproduce on its own

- **The surveyed papers' data and code.** Neither is redistributed. E4 needs the clones listed in
  `analysis/E4_RERUNS.md`, and several of those repositories ship no licence, which is why they are
  not vendored.
- **The cluster.** Config paths are absolute under `/raid/home/umoya/`, and the `sbatch` headers
  name a partition that is no longer available to non-administrators.
- **Single-run cells.** Table S1's grid, and the four-architecture row of E7, are one run per model.
  The inflation is an order of magnitude above the seed spread where that spread was measured, but
  those particular cells carry no variance.
- **The MS cohort labels.** `mirna_meta.tsv` stores all 166 samples as `Control` because of a known
  bug in `preprocess_mirna.py:infer_condition`. No graph, feature or reported number reads that
  column; see the README's note before using it for anything.
