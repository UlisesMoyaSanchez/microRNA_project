# E4: reruns of published models with their own released code

This file records, for each of the fourteen papers of experiment E4, where its code came from,
under what licence, and what had to be bridged for it to run. The manuscript reports the results;
the execution details live here.

**No third-party code is redistributed in this repository.** Each rerun imports the released modules
from a separate clone at the commit given below. No released module was modified: where a repository
did not import as published, the missing piece is supplied in memory by the rerun script. Where a
repository ships no licence we say so, since that is the reason it is not vendored here.

`protocheck` scores the model-free floor on the same pairs in every rerun; see the
[protocheck repository](https://github.com/UlisesMoyaSanchez/protocheck).

## miRNA–disease

| Paper | Rerun script | Source, commit | Licence | What had to be bridged |
|---|---|---|---|---|
| NIMGSA | `nimgsa_rerun.py` | `zhanglabNKU/NIMGSA`, `5bf10a9` | none | Cross-validation script reproduced with the same random-number order. Five seeds of five folds, 300 epochs, the published hyper-parameters. |
| HybridGNN | `hybridgnn_rerun.py` | `mbasharatahmad/HybridGNN-miRNA-disease`, `f441278` | none | No tuned-parameter file is released, and its tuning routine also scores the test split, so the paper's Table 1 hyper-parameters were used. Five seeds of its five folds, 200 epochs. |
| CoupleMDA | `couplemda_rerun.py` | `lizhj39/CoupleMDA`, `c9128cb` | none | Does not import as published: two model modules and a notification helper are missing, and two files import the folder's earlier name. Supplied in memory; no file edited. 100 epochs, early stopping on validation AUROC with a patience of 30, on CPU. |
| DiGAMN | `digamn_rerun.py` | `yinboliu-git/GAMN`, `6695f4e` | none | Three modules import `global_args`; the file is `globel_args.py`, supplied in memory. Three seeds of its five folds, in the paper's case-study setting. |
| HLGNN-MDA | `hlgnn_rerun.py` | `LiangYu-Xidian/HLGNN-MDA`, `e3ac824` | none | Three compatibility shims: a stubbed embedding library its default path does not use, a NetworkX function renamed in version 3, and a PyTorch attribute removed in version 2. |
| CKSNP-GNN | `cksnp_rerun.py`, `cksnp_rerun_mx.py` | archive linked from the article (GAEMDA's model with CKSNAP miRNA features) | none | Runs under Python 3.7, MXNet 1.6 and DGL 0.4.3. 100 epochs of ten full-batch steps, last epoch reported, three seeds of five folds. |
| MGCNSS | `mgcnss_rerun.py` | `15136943622/MGCNSS`, `f8a87e6` | none | `src/Utils.py` ships only as Python 3.6 bytecode; the one function the rerun needs, `get_model`, was read from the bytecode and is supplied by the rerun script. Three seeds of its five released folds, 2,000 epochs (the README's setting). |

## Other RNA–disease

| Paper | Rerun script | Source, commit | Licence | What had to be bridged |
|---|---|---|---|---|
| HMCDA | `hmcda_rerun.py`, `hmcda_rerun_mg.py` | `shiyangl/HMCDA`, `4d9e8bb` | none | Preprocessing notebook ported. Runs under Python 3.6, PyTorch 1.2 and DGL 0.3.1. Adam, learning rate 1e-3, early stopping on validation loss with a patience of five. Only one of its five split rotations is released. |
| HiGLDP | `higldp_rerun_run.py`, `higldp_rerun.py` | `St0neWang/HiGLDP`, `9808ba8` (identical to its Zenodo archive) | none | Its preprocessing is in MATLAB, which the cluster lacks: its four scripts were ported to Python line by line, and its autoencoder, model and training loop run unmodified (Python 3.10, PyTorch 1.13.1, PyTorch Geometric 2.3.1, TensorFlow 2.10, as its README pins). **The port does not reproduce the shipped features exactly**: run on the full matrix it scores 3.4 points under the released ones, most likely because the autoencoder is unseeded and the intermediate random-walk vectors are not released. The leak is therefore measured from step 2, not step 1. |

## Drug–target and plant miRNA–target

| Paper | Rerun script | Source, commit | Licence | What had to be bridged |
|---|---|---|---|---|
| SaeGraphDTI | `saegraphdti_rerun_run.py`, `saegraphdti_rerun.py` | `SaltySugar-404/SaeGraphDTI`, `7c46710` | none | Runs unmodified, three seeds of its five folds, shipped configuration, last epoch as released. |
| DTI-MHAPR | `mhapr_rerun.py` | `Yang06092/MHAPR-DTI`, `e595e9b` | MIT | Its released `main.py` sets two epochs where the text says 500; the rerun uses 500. Three seeds of five folds. |
| HGDTI | `hgdti_rerun.py`, `hgdti_negatives_arm.py` | public folder linked from the paper (code, data and saved results, shared by its authors) | none | Its model module is released only as a compiled extension and Python 3.7 bytecode. **The bytecode was decompiled (`decompyle3`) into the module the rerun imports; the compiled binary was never run.** Folds rebuilt in the same random-number order: reliable-negative sampling at the released 10:1 ratio, ten stratified folds, a 10% validation split. Three seeds of ten folds, 1,000 epochs, epoch chosen by validation AUPR as released. |
| NGCN | `ngcn_rerun.py` | `Junyue28/NGCN`, `7924dbf` (two archives of code and data) | none | Runs unmodified: its split function, model class and loss are imported as released. Adam, learning rate 1e-3, weight decay 0.1, 3,000 epochs, on its released data (Luo et al.'s DTINet matrix, which HGDTI also uses). |
| kmerPMTF | `kmerpmtf_rerun.py` | `Weihankk/kmerPMTF`, `c4f9a3e`; data on figshare (24916023, CC BY 4.0) | none | Its preprocessing counts k-mers with one table lookup per k-mer and would take days per genome: it was reimplemented vectorised with the same outputs. Verified on peach with K=2 and its own seed, where the released training script run on the reimplemented preprocessing gives fold AUROCs within 0.009 of the rerun's (mean 0.875). 3,000 epochs, no validation, last epoch, three seeds of five folds per species. |

## Excluded

**ModulePred** is the least obvious of the exclusions for unreleased inputs, since it does ship a
runnable script: that script is a case study which trains on every association and never evaluates,
and the fold files and negative counts its cross-validation functions read are absent.

## Observations from the reruns not reported in the manuscript

These came out of the reruns but are not claims the manuscript makes. They are recorded here so the
runs are fully documented.

- **NIMGSA.** With the similarity recomputed from each fold's training rows, the model-free similarity
  vote (similarity times the training matrix) scores *above* the model. We do not explain this; the
  functional-similarity part the vote keeps may carry signal, or residual leakage.
- **HGDTI.** Its reliable negatives are scored with all interactions and drawn once, before the split,
  and 1,088 of its 1,512 proteins have no interaction at all, so 74% of its test negatives sit on
  proteins that a degree score already rules out.
- **NGCN.** The adjacencies the released model is passed are unused: the spectral graph convolution the
  paper describes as its feature update is not in the code, and the construction of the feature files it
  reads instead is not documented. This is why the manuscript records no *evaluation* flaw for NGCN
  while still reporting that its own features are undocumented.
- **HybridGNN.** Its text describes a `RandomLinkSplit` into 80/10/10 with a validation set and early
  stopping; the code has no validation set and keeps the epoch with the best test AUROC.
- **CoupleMDA.** On its negatives the paper says only that they "were sampled from node pairs that did
  not have any existing edges".
