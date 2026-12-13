# E4: step-by-step results of eight reruns

These are the full correction sequences for eight of the fourteen papers of experiment E4. The
manuscript reports the endpoints of every paper (published, as released, corrected, and against
degree-matched negatives) in its Table 8, and keeps the step tables of the six reruns its `protocheck`
validation audits: NIMGSA, HybridGNN, CoupleMDA, HGDTI, NGCN and kmerPMTF. The remaining eight are here.

Each table reads top to bottom: steps are cumulative unless a row says otherwise. "As released" is the
code's own split, negatives and epoch choice. The floor is `protocheck` 0.2.0's best model-free score on
the same pairs, the higher of the two orientations, which under leakage includes the input handed back.
A blank cell means the value above it spans both columns.

How each code was obtained and what had to be bridged is in [E4_RERUNS.md](E4_RERUNS.md).

## miRNA–disease

### DiGAMN

| Step | DiGAMN, test-selected | DiGAMN, last | Floor |
|---|---|---|---|
| 1. As released (node ids passed as edge ids to the edge removal) | 0.961 ± 0.001 | 0.961 ± 0.002 | 1.000 |
| 2. Every test edge removed in both directions | 0.943 ± 0.001 | 0.937 ± 0.001 | 0.920 |
| 3. Step 2, checkpoint chosen on a validation split | 0.942 ± 0.001 |   | 0.918 |
| 4. Step 3, miRNA kept, disease degree-matched | 0.517 ± 0.002 |   | 0.526 |

DiGAMN rerun on its Data1 (917 miRNAs × 792 diseases, 14,550 associations) in the setting of the paper's case study, AUROC as the mean ± SD over three seeds (its own, 521, and two more) of its five folds. "Test-selected": the checkpoint with the best fold-mean test AUPR, as released; "last": the last epoch. The paper reports 0.9635.

### HLGNN-MDA

| Test negatives | One hop | Four hops | Floor |
|---|---|---|---|
| As released | 0.923 ± 0.004 | 0.968 ± 0.011 | 0.891 |
| Same negatives, positives' order | 0.921 ± 0.004 | 0.783 ± 0.054 | 0.891 |
| miRNA kept, disease degree-matched | 0.535 ± 0.017 | 0.500 ± 0.009 | 0.539 |
| Disease kept, miRNA degree-matched | 0.522 ± 0.010 | 0.513 ± 0.008 | 0.524 |

HLGNN-MDA rerun on HMDD v2.0 (495 × 383, 5,430 associations; its single 90/10 split, last of 50 epochs as released), AUROC as the mean ± SD over five seeds, at one hop (the README's command) and at four (the paper's headline). Every row scores the same test positives. "Positives' order": the released test negatives, drawn as (disease, miRNA) pairs, scored as (miRNA, disease). The paper reports 0.9297 (one hop) and 0.9309 (four).

### CKSNP-GNN

| Step | CKSNP-GNN | Floor | Floor heuristic |
|---|---|---|---|
| 1. As released: disease GIP of the full matrix, full graph | 0.935 ± 0.006 | 0.940 | Adamic–Adar |
| 2. Released features, training graph | 0.940 ± 0.004 | 0.923 | preferential attachment |
| 3. Disease GIP from the fold's training positives, full graph | 0.932 ± 0.004 | 0.940 | Adamic–Adar |
| 4. Fold GIP, training graph | 0.935 ± 0.004 | 0.923 | preferential attachment |
| 5. Step 4, miRNA kept, disease degree-matched | 0.520 ± 0.002 | 0.525 | Adamic–Adar or disease degree |
| 6. Step 4, disease kept, miRNA degree-matched | 0.516 ± 0.003 | 0.528 | miRNA degree |

CKSNP-GNN rerun on HMDD v3.2 (901 × 877, 16,427 associations), AUROC as the mean ± SD over three seeds (its own, 2008, and two more) of its five folds, last epoch as released, scored on its own uniform 1:1 test negatives (rows 1–4) and on degree-matched ones (rows 5–6). "Full graph": every sampled pair, test positives and negatives alike, is an edge at test time, as released; "training graph": only the training pairs. Training collapsed in two of the 15 released runs (AUROC 0.609 and 0.500 over the full graph); rows 1–2 average the other 13, and with them the mean is 0.884. The paper reports 0.9371.

### MGCNSS

| Step | MGCNSS, test-selected | MGCNSS, last | Floor |
|---|---|---|---|
| 1. As released (its selected negatives) | 0.985 ± 0.002 | 0.982 ± 0.002 | 1.000 |
| 2. Negatives read with their real indices | 0.975 ± 0.003 | 0.973 ± 0.004 | 1.000 |
| 3. Test positives removed from the propagated network | 0.954 ± 0.006 | 0.926 ± 0.008 | 0.909 |
| 4. Interaction-profile kernels recomputed per fold | 0.948 ± 0.006 | 0.915 ± 0.010 | 0.909 |
| 5. Epoch chosen on a validation split | 0.945 ± 0.007 |   | 0.906 |
| 6. Uniform test negatives over every unknown pair | 0.870 ± 0.013 |   | 0.889 |
| 7. miRNA kept, disease degree-matched | 0.522 ± 0.008 |   | 0.534 |
| 8. Disease kept, miRNA degree-matched | 0.531 ± 0.009 |   | 0.524 |

MGCNSS rerun on the canonical HMDD matrix (495 × 383, 5,430 associations; its five released folds, 2,000 epochs), AUROC as the mean ± SD over three seeds of the five folds. Steps 6–8 score the step-5 model. "Test-selected": the epoch with the best test AUROC, as released. Step~4 zeroes the disease-to-miRNA block of its random-walk features, which were computed with association edges by a script that is not released. The paper reports 0.9874.

## Other RNA–disease

### HMCDA

|   | Released split |   | Five rotations |   |
|---|---|---|---|---|
| Step | HMCDA | Floor | HMCDA | Floor |
| 1. As released (uniform 1:1 test negatives) | 0.832 ± 0.040 | 0.849 | 0.835 ± 0.065 | 0.834 |
| 2. De-duplicated | 0.862 ± 0.044 | 0.853 | 0.819 ± 0.042 | 0.841 |
| 3. Step 2, circRNA kept, disease degree-matched | 0.506 ± 0.007 | 0.521 | 0.503 ± 0.008 | 0.515 |
| 4. Step 2, disease kept, circRNA degree-matched | 0.531 ± 0.009 | 0.510 | 0.521 ± 0.013 | 0.507 |

HMCDA rerun as released (a MAGNN adaptation; 1,556 circRNAs, 243 diseases), AUROC as the mean ± SD over five seeds of its one released 70/10/20 split, and over the five rotations of its split script with one seed each; checkpoint chosen by validation loss as released. "De-duplicated": distinct pairs only, a pair held out for test or validation removed from training, and negatives drawn from true non-positives. In row~1 the floor includes the 56 test positives that duplicate rows leave as training edges. The paper reports 0.9135, which the rerun does not reproduce.

### HiGLDP

| Step | HiGLDP, best test epoch | HiGLDP, last | Floor |
|---|---|---|---|
| 1. As released (its shipped features, graphs and folds) | 0.966 ± 0.004 | 0.952 ± 0.017 | 1.000 |
| 2. Its preprocessing ported to Python, full matrix | 0.932 ± 0.019 | 0.925 ± 0.021 | 1.000 |
| 3. lncRNA interaction-profile kernel from training pairs only | 0.890 ± 0.018 | 0.887 ± 0.019 | 0.905 |
| 4. Epoch chosen on a validation split | 0.875 ± 0.021 |   | 0.903 |
| 5. Step 4, lncRNA kept, disease degree-matched | 0.627 ± 0.074 |   | 0.671 |
| 6. Step 4, disease kept, lncRNA degree-matched | 0.654 ± 0.050 |   | 0.651 |

HiGLDP rerun as released (1,821 lncRNAs × 185 diseases; 11,311 associations and as many negatives, classified as pair nodes; its five released folds, 200 epochs), AUROC as the mean ± SD over three seeds (its own, 123, and two more). "Best test epoch": the maximum test AUROC over the epochs, as released. Step~2 runs its MATLAB preprocessing ported to Python, against which the leak is measured (Data availability). The paper reports 0.9696.

## Drug–target

### SaeGraphDTI

| Step | E | GPCR | IC | Davis |
|---|---|---|---|---|
| 1. As released (both directions split apart) | 0.950 ± 0.002 (0.886) | 0.776 ± 0.005 (0.794) | 0.924 ± 0.003 (0.865) | 0.949 ± 0.003 (0.979) |
| 2. Folds over unordered pairs | 0.929 ± 0.006 (0.808) | 0.742 ± 0.008 (0.643) | 0.906 ± 0.002 (0.793) | 0.918 ± 0.002 (0.861) |
| 3. Similarity networks from training interactions | 0.857 ± 0.006 (0.808) | 0.691 ± 0.004 (0.643) | 0.864 ± 0.008 (0.793) | 0.902 ± 0.001 (0.861) |
| 4. Epoch chosen on a validation split | 0.844 ± 0.005 (0.801) | 0.677 ± 0.004 (0.644) | 0.840 ± 0.003 (0.785) | 0.898 ± 0.004 (0.858) |
| 5. Step 4, drug kept, target degree-matched | 0.872 ± 0.001 (0.862) | 0.687 ± 0.009 (0.670) | 0.894 ± 0.001 (0.872) | 0.764 ± 0.014 (0.634) |
| 6. Step 4, target kept, drug degree-matched | 0.881 ± 0.004 (0.851) | 0.669 ± 0.010 (0.654) | 0.898 ± 0.004 (0.874) | 0.746 ± 0.018 (0.623) |

SaeGraphDTI rerun as released (its shipped configuration per benchmark, five folds, the last epoch), AUROC as the mean ± SD over three seeds, with the floor in parentheses. "As released" adds each pair in both directions before splitting, so about 80% of the test positives are also training edges and labels. Davis is not comparable with the other three in steps 5–6: its matrix is fully labelled, so its matched negatives are drawn among measured non-binding pairs, not among unknown ones. The paper reports 0.926 (E), 0.743 (GPCR), 0.854 (IC) and 0.947 (Davis).

### DTI-MHAPR

|   | DC |   |   | FSL |   |   |
|---|---|---|---|---|---|---|
| cline{2-4}cline{5-7}
Step | Forest | HAN | Floor | Forest | HAN | Floor |
| 1. As released (full-matrix graph and kernels) | 0.9949 ± 0.0004 | 0.980 | 1.000 | 0.9940 ± 0.0003 | 0.979 | 1.000 |
| 2. Graph and kernels from training positives | 0.8840 ± 0.0016 | 0.851 | 0.885 | 0.8890 ± 0.0020 | 0.866 | 0.869 |
| 3. Epoch chosen on a validation split | 0.8762 ± 0.0015 | 0.835 | 0.880 | 0.8819 ± 0.0009 | 0.855 | 0.864 |
| 4. Step 3, drug kept, target degree-matched | 0.6630 ± 0.0098 | –- | 0.745 | 0.6828 ± 0.0036 | –- | 0.744 |
| 5. Step 3, target kept, drug degree-matched | 0.6534 ± 0.0086 | –- | 0.732 | 0.6501 ± 0.0042 | –- | 0.713 |

DTI-MHAPR rerun with its single parameter setting over five folds, AUROC as the mean ± SD over three seeds. "Forest": the random forest on the PCA-reduced embeddings, the number the paper reports; "HAN": the network's own test AUROC, for reference. The paper reports 0.9950 (DC) and 0.9890 (FSL).
