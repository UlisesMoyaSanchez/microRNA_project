# Bitácora — miRNA-MS Project

Registro cronológico de decisiones y hallazgos. Entradas nuevas arriba.

**Qué va aquí:** decisiones que costaron trabajo tomar, hipótesis que se probaron y
fallaron, confounds encontrados, y cambios de alcance del paper. Una entrada por día de
trabajo, no por commit.

**Qué NO va aquí,** y dónde vive en su lugar:

| Contenido | Documento |
|---|---|
| Las cifras vigentes y sus reglas | [`results/PROTOCOLO_Y_CIFRAS_VIGENTES.md`](results/PROTOCOLO_Y_CIFRAS_VIGENTES.md) |
| Los hallazgos canónicos, con job IDs y artefactos | [`results/EVALUATION_AUDIT.md`](results/EVALUATION_AUDIT.md) |
| El plan y qué falta para someter | [`goal.md`](goal.md) §3 |
| Por qué el manuscrito dice lo que dice | comentarios `%% STAGE:` en `manuscript/jbi/main.tex` |
| El detalle de cada cambio de código | `git log` |

> **Nota sobre las entradas anteriores al 2026-09-07.** Están reconstruidas a partir de
> `git log` y de las notas fechadas en `goal.md` y `EVALUATION_AUDIT.md`, no escritas en su
> momento. Los hechos y las fechas son fiables; el razonamiento de cada día, solo hasta
> donde esos documentos lo registraron.

---

## 2026-11-16 — HMCDA (ref. 16) con su propio código; E4 exhaustivo; MGCNSS en curso

**Decisión (usuario):** E4 es exhaustivo (opción a): entra todo artículo encuestado con código publicado
ejecutable. Reglas para Métodos: (1) ejecutable = corre con su entorno fijado y arreglos mínimos de
compatibilidad, sin tocar modelo ni lazo de entrenamiento; (2) tope: se excluye con razón escrita si no corre
tras esos arreglos o le faltan datos/archivos no publicados; (3) los modelos sin grafo entran solo con
negativos emparejados contra el piso. MGCNSS se incluye.

**HMCDA** (job 4869; `analysis/hmcda_rerun{,_mg}.py`, entorno `hmcda_py36`: Python 3.6, torch 1.2 CPU,
DGL 0.3.1). Partición publicada (ex5, 5 semillas) y las 5 rotaciones de su `gendata.py` (random.seed(0)):

| Paso | ex5 (5 semillas) | piso | rotaciones | piso |
|---|---|---|---|---|
| tal como se publicó | 0.832 ± 0.040 | 0.849 | 0.835 ± 0.065 | 0.834 |
| sin duplicados | 0.862 ± 0.044 | 0.853 | 0.819 ± 0.042 | 0.841 |
| emparejados (enfermedad) | 0.506 | 0.521 | 0.503 | 0.515 |
| emparejados (circRNA) | 0.531 | 0.510 | 0.521 | 0.507 |

No reproduce el 0.9135 del artículo: su propio lazo (early stopping, paciencia 5) para casi siempre en la
época 6 con el mejor checkpoint en la época 0. Ya publicado queda en el piso de popularidad; la fuga por
duplicados (56/432) no cambia nada medible.

**MGCNSS** (job 4875, ~5 h; `analysis/mgcnss_rerun.py`): `src/Utils.py` solo como bytecode (get_model leído con
dis de Python 3.6). Hallazgos del código: la red propagada tiene las 5,430 asociaciones; A[1] y B[0] son
exactamente el GIP de la matriz completa; las features RWR tienen bloque enfermedad→miRNA no nulo; los
negativos (base 0) se leen como base 1 (desplazados); el bloque enfermedad→miRNA de la adyacencia está volteado
en ambos ejes; Adam se re-crea cada época; reporta la mejor época sobre prueba. Primer fold: 0.9872 (paper
0.9874).

## 2026-11-16 — E3: el piso estaba subestimado (negativos con miRNA fijo)

Las corridas de DiGAMN con su propio código (jobs 4688–4690, semillas 521/1/2) dieron un piso sin fuga de
0.920 (`pref_attach`), contra 0.871 en E3. Causa: `eval_topology_baseline.uniform_negatives` conserva el
miRNA del positivo y sortea la enfermedad, así que la popularidad del miRNA no separa. El código de los
artículos sortea sobre todos los pares desconocidos (HLGNN-MDA `sample_neg`, CKSNP-GNN `sample()`, DiGAMN
`torch.randint` sobre los ceros; NIMGSA evalúa sobre toda la matriz); CoupleMDA conserva la enfermedad.

Arreglo: `--uniform {keep_mirna,all,keep_disease}` en `eval_hmdd_survey_topology_baseline.py`; los modos nuevos
puntúan las heurísticas en ambas orientaciones (como protocheck). 4 semillas (42/7/123/2024), held_out y seen:
`results/comparison/hmdd_survey_topology_baseline_*_{unifall,unifkeepd}.json`.

| Matriz | antes (s42, miRNA fijo) | ahora (media 4) | publicado | brecha |
|---|---|---|---|---|
| canónica (NIMGSA/HLGNN) | 0.8680 | 0.8974 | 0.9354/0.9309 | −3.8/−3.3 |
| DiGAMN | 0.8714 | 0.9182 | 0.9635 | −4.5 |
| CKSNP-GNN | 0.8822 | 0.9235 | 0.9371 | −1.4 |
| CoupleMDA (enfermedad fija) | 0.9406 | 0.9461 | 0.9536 | −0.8 |
| MEAHNE | 0.9848 | 0.9838 | 0.9520 | +3.2 |

Media por artículo 4.7 → 2.5 puntos; por grafo 3.9 → 1.6. Concuerda con los pisos de las corridas con código
propio (DiGAMN 0.920, HLGNN 0.891 en su split, CKSNP ~0.92, CoupleMDA 0.946). La Tabla 6 (rejilla de
protocolo) y la Tabla 7 conservan negativos con miRNA fijo; su pie de tabla ahora lo dice.

DiGAMN (3 semillas): publicado 0.962 (piso 1.0, eco) → aristas quitadas 0.942 (piso 0.920) → validación
0.942 (0.918) → emparejados 0.517 (0.526). HLGNN-MDA h1: uniforme 0.923 vs piso 0.891; emparejados 0.535/0.522
vs 0.539/0.524; entrenado con emparejados: 0.604/0.553 vs 0.540/0.524, pero 0.485 contra uniformes.

## 2026-11-16 — DiGAMN (ref. 11): su "remoción de aristas de prueba" no quita las aristas de prueba

Repo github.com/yinboliu-git/GAMN @ `6695f4e` (sin licencia; Data1 = carpeta `MDA-CF`, 917×792, 14,550, la matriz
de E3). El artículo dice *"We masked 20% of the association information during cross-validation in the test set to
prevent information leakage"*. El código (`train_model.py`) hace `graph.remove_edges((_src, _tgt))` por cada positivo
de prueba, pero en DGL `remove_edges` recibe **IDs de arista**: borra las aristas cuyo ID es igual al índice de nodo.
Verificado con DGL 2.1.0 en un grafo de juguete (quitar (2,5) borra (1,4) y (3,0); (2,5) y (5,2) quedan).
Simulado en Data1: por fold se borran ~5,850 aristas m→d del frente de la lista, sin preferencia (≈40 % de las de
prueba y ≈40 % de las de entrenamiento); **las aristas d→m de todos los positivos de prueba quedan intactas**, así que
el 100 % de los positivos de prueba es adyacente en el grafo de paso de mensajes. Además: métricas de prueba cada
20 épocas hasta 5,000 y el script reporta la de mejor AUPR media de prueba; rejilla de 448 configuraciones sobre los
mismos folds; negativos uniformes 1:1 sorteados una vez y antes de fijar la semilla. Similitudes: secuencia y
semántica de enfermedad (no derivadas de asociaciones). Pendiente: rerun (decisión del usuario).

---

## 2026-11-16 — CoupleMDA y kmerPMTF: corridas completas

**CoupleMDA (job 4186, 3 semillas 5555/1/2, 100 épocas con early stopping, CPU).** Mismo checkpoint, cuatro juegos de
negativos de prueba (AUROC media ± sd; piso = el mayor de `protocheck` en ambas orientaciones):

| negativos | AUROC | piso | heurístico |
|---|---|---|---|
| suyos (enfermedad fija, miRNA al azar) | 0.949 ± 0.004 | 0.946 | grado del miRNA (input_echo) |
| uniformes 1:1 (lo que dice el texto) | 0.950 ± 0.010 | 0.970 | pref_attach |
| emparejados por grado de miRNA | 0.525 ± 0.003 | 0.537 | grado del miRNA |
| emparejados por grado de enfermedad | 0.515 ± 0.004 | 0.538 | adamic_adar |

Artículo 0.9536 → reproducido. **La fuente es el muestreo de negativos, no una fuga de aristas:** su muestreador
conserva la enfermedad y deja libre la popularidad del miRNA, y el grado del miRNA solo ya da 0.946. Con negativos
emparejados (de cualquier lado) el modelo queda en 0.52, debajo del piso. Las 43 aristas de prueba que también están
en `link.dat` (2.8 %) no pueden explicar 0.43 puntos. `results/comparison/couplemda_rerun.json`.

**kmerPMTF (jobs 4147–4150, 4 especies, semillas 123/1/2, 5 folds, 3000 épocas).** AUROC media:

| especie | artículo | K=2 grafo publicado, sus neg. | K=2 grafo de entrenamiento, sus neg. | K=2 entrenamiento, emparejados | K=1 sus neg. | piso (entrenamiento, sus neg.) |
|---|---|---|---|---|---|---|
| Arabidopsis | 0.84 | 0.855 | 0.396 | 0.510 | 0.544 | 0.561 |
| durazno | 0.82 | 0.865 | 0.500 | 0.507 | 0.624 | 0.643 |
| tomate | 0.80 | 0.883 | 0.566 | 0.517 | 0.719 | 0.569 |
| arroz | 0.91 | 0.909 | 0.644 | 0.501 | 0.743 | 0.689 |

**La fuente es el grafo de evaluación construido con las etiquetas de prueba** (como HGDTI): con el grafo publicado
`protocheck` da piso 1.0 (input_echo: las aristas de prueba están en la entrada). Solo ChebConv con K≥2 propaga sobre
ese grafo en prueba (GCNConv `cached=True` reutiliza el de entrenamiento), y por eso K=1 da lo mismo con ambos grafos
(diferencias < 1e-5) y queda en o debajo del piso salvo tomate y arroz. Con el grafo de entrenamiento, K=2 cae a
0.40–0.64 con sus negativos y a 0.50–0.52 con emparejados. Abierto: por qué Arabidopsis K=2 con el grafo de
entrenamiento queda debajo de azar (0.396). `results/comparison/kmerpmtf_rerun_*.json`.

---

## 2026-11-15 — CoupleMDA (ref. 9) con su propio código: inicio

Repo github.com/lizhj39/CoupleMDA @ `c9128cb` (sin licencia; datos de Zou en el repo) → DGX `external_code/CoupleMDA`.
DGL 2.1.0 **CPU** + torchdata 0.7.1 con `pip --target external_code/pydeps_dgl` (data.dgl.ai, que aloja las ruedas
CUDA, no responde); `PYTHONNOUSERSITE=1` para que `~/.local/datasets` no rompa torchdata con este pyarrow.
**El código publicado no importa tal cual:** faltan `model/MAGNN_nc.py`, `model/MAGNN_nc_mb.py`, `utils/com_reminder.py`,
y `MAGNN_lp.py`/`base_MAGNN.py` importan de `methods.CoupleGNN.*` (la carpeta se llama `CoupleMDA`). Puenteado en
`sys.modules` desde `analysis/couplemda_rerun.py`, sin editar sus archivos.
**Lectura del código:** prueba fija (`link.dat.test`), validación (~11%) borrada del grafo, meta-rutas sobre el grafo de
entrenamiento, early stopping con validación → split limpio por diseño, salvo que **43 de las 1,523 aristas de prueba
también están en `link.dat`** (2.8%; `protocheck`: heldout_in_encoder 42). Negativos (entrenamiento y prueba):
conservan la enfermedad y cambian el miRNA al azar (el texto dice "node pairs that did not have any existing edges").
**Prueba corta (job 4175, 1 época, semilla 5555):** sus negativos 0.950 (artículo 0.9536) vs piso grado-miRNA 0.948;
uniformes 0.953 vs pref_attach 0.968; emparejados por miRNA 0.525 (piso 0.537); por enfermedad 0.506 (0.533).
Corrida completa: job 4186 (3 semillas, 100 épocas con early stopping).

## 2026-11-15 — kmerPMTF: validación con su `step3_train.py` original (job 4158)

Su script, byte-idéntico (sha256 19a2edc394ccece1), sobre los `process_data/*.csv` escritos desde
`analysis/kmerpmtf_rerun.py` (peach, ChebConv K=2, lr 1e-4, 3000 épocas, 5 folds, su semilla 123; MKL_THREADING_LAYER=GNU
por un choque MKL/libgomp del entorno). AUROC por fold: 0.846 / 0.873 / 0.883 / 0.870 / 0.903 (media 0.875).
Mi reimplementación, misma semilla y K (job 4147): 0.838 / 0.868 / 0.889 / 0.875 → diferencias ≤ 0.009, del
orden del no-determinismo de GPU y del orden de aristas. **El rerun reproduce su script.**
`results/comparison/kmerpmtf_their_step3_Prunus_persica_K2.json`.

## 2026-11-15 — Orro (ref. 8): D2 de "yes" a "unclear"

El usuario bajó el PDF (`papers/Uncovering miRNA–Disease .pdf`, Biomedicines 14(2):289). Partición por miRNA
(la más fuerte del survey), pero: "all associations involving training miRNAs are removed from the validation
graph" ("symmetrically") y las aristas patrón–enfermedad se construyen "(and symmetrically for the validation
graph)" → leído literalmente, el grafo de validación contiene las asociaciones de los miRNAs held-out (como el
código de HGDTI y kmerPMTF); "message passing over the remaining graph structure" admite la otra lectura.
Además: AUC ~0.98 con miRNAs nunca vistos (alto para cold-start), early stopping con la pérdida de validación
= el conjunto reportado, negativos uniformes, y la prueba de enfermedad held-out dice "no negative samples were
generated" pero reporta AUC. **Sin código** ("included in the article").
**Cambios (a pedido del usuario):** Tabla 3 → "unclear§" con nota; `orro2026mirnadisease` annote; conteos del
texto (11→12 de 19 unclear; 7→6 que quitan aristas; "Five of the six…", "four of the six…");
`results/literature_survey.tsv`, fila nueva en `literature_survey_adjudication.tsv`, `LITERATURE_SURVEY.md`.
**Correo enviado al autor (2026-11-15, por el usuario):** 4 preguntas (¿el grafo de validación contiene las
asociaciones miRNA–enfermedad de los miRNAs de validación?; ¿aristas patrón–enfermedad desde ellas?; ¿early
stopping y AUC sobre el mismo conjunto?; ¿qué negativos en la prueba de enfermedad held-out?) y petición de
código o folds. Si responde: D2 → yes (no las contiene) o no (las contiene); actualizar Tabla 3 y nota §.

## 2026-11-15 — NGCN con su propio código: sin fuga, pero el examen es fácil

**Materiales.** `cao2024ngcn` (JCMM 2024, fármaco–blanco; PDF `papers/NGCN_2024.pdf`). Repo
github.com/Junyue28/NGCN @ `7924dbf`: solo `NGCN.rar` y `data.rar`, sin licencia → extraídos fuera del repo
(DGX `external_code/NGCN`). Mismo dataset de Luo et al. (DTINet) que HGDTI (matriz 708×1512 idéntica; 1,088
proteínas sin DTI). Control: rasgos publicados por DTINet (GPL-3; `run_DCA.m` los construye solo con redes
fármaco–fármaco/enfermedad/efecto/similitud y proteína–proteína/enfermedad/similitud, sin DTI).

**Lo que hace el código publicado (`main.py`).**
- negativos uniformes (ratio × positivos, por defecto 1:1) de todos los pares desconocidos; un solo split
  80/20 por semilla (el artículo dice CV de 10 folds, 90/10);
- el modelo es `sigmoid(rasgos_fármaco · W_D · W_P · rasgos_proteína^T)` sobre rasgos **precalculados**
  (`feature/*.txt`, origen no documentado; correlación 0.90 con los de DTINet); las adyacencias se pasan pero
  no se usan → **la GCN espectral que describe el artículo no está en el código**;
- AUROC de prueba en cada época (3000), impresa cada 5; sin validación.
- **Tabla 2 (Yamanishi: Enzyme, IC, GPCR, NR; 0.944–0.975):** no reproducible. No hay datos ni rasgos ni
  ruta de código de NGCN para esos datasets (solo `blm.py`/`MOLIERE.py`, baselines, leen `e_admat_dgc.txt`
  de una ruta Windows `D:\...` con CV sobre todos los pares). Además Yamanishi solo trae DTIs y similitudes
  química/secuencia: no tiene las redes de enfermedad, efectos secundarios ni PPI con las que NGCN construye
  sus rasgos, y el artículo no dice cómo los obtuvo ahí.

**Rerun** (`analysis/ngcn_rerun.py`, `training/slurm_ngcn_rerun.sh`; jobs **4134** (1:1) y **4135** (1:10);
5 semillas, 3000 épocas; `results/comparison/ngcn_rerun_r{1,10}.json`):

| paso | 1:1 | 1:10 |
|---|---|---|
| tal cual (última época / mejor época de prueba) | 0.924 / 0.924 | 0.924 / 0.925 |
| época por validación, negativos uniformes | 0.918 | 0.920 |
| piso (grado de proteína) | 0.886 | 0.885 |
| negativos emparejados | **0.671** | **0.753** |
| piso emparejado (adamic_adar) | 0.725 | 0.725 |
| con rasgos de DTINet (uniformes / emparejados) | 0.924 / 0.694 | 0.924 / 0.771 |

- Reproduce el 0.910 de su Tabla 1 (1:1): 0.924. Elegir la época con prueba no infla (≤0.0004).
- **No hay fuga**: el modelo no recibe aristas fármaco–blanco y los rasgos de DTINet, sin DTI, dan lo mismo
  o más. `protocheck`: fuga ok 10/10.
- **La inflación es el examen**: 74% de los negativos uniformes caen en proteínas sin ninguna DTI; el grado de
  la proteína solo da 0.886, margen 3.2–3.5 pts (`warn` 8/10). Con emparejados cae 17–25 pts: con 1:1 queda
  5.3 pts debajo de adamic_adar (fail 5/5); con 1:10 lo supera por 2.8 (warn 5/5). Es el caso menos inflado
  de los cuatro: aprende algo real, pero mucho menos de lo que el 0.91 sugiere.

**Integrado al manuscrito (a pedido del usuario; "vale la pena mencionar los negativos emparejados": sí, es el
único caso sin fuga, así que aísla el efecto de los negativos).** Resumen ("four papers' models fell from
0.92--1.00 to 0.52--0.75, at most 2.8 points above the floor"; 295 palabras), §4.2 (NGCN: sin fuga, 74% de
negativos en proteínas muertas, matched cuesta 17–25 pts; cierre: las tres evaluaciones con fuga quedan en o
bajo el piso, la que no fuga conserva ≤2.8), Discusión, Conclusión, Limitación (iv) (el modelo publicado omite
la GCN), Apéndice B → "Four surveyed papers" + párrafo NGCN (incluye Tabla 2 / Yamanishi no verificable) y
Tabla B.4 (`tableS6_ngcn_rerun.tex`), Apéndice C → "five published evaluations" + párrafo y 4 filas, Tabla 3
(‡: el código confirma su fila), E3, disponibilidad. Nueva referencia `luo2017dtinet` (verificada en Crossref).

## 2026-11-14 (madrugada del 15) — HGDTI: el grafo de evaluación se construye con las etiquetas de prueba

**Qué es.** HGDTI (`yu2022hgdti`, *BMC Bioinformatics* 2022, fármaco–blanco, en el survey; PDF en
`papers/hgdti_yu.pdf`). El artículo dice que "dataset, code and materials" están en un Google Drive
(`1go6xZXRR6gFosogrGzNkzWiEzD4WSy9Z`) y un servidor de la universidad (no responde). El usuario bajó
la carpeta completa → `papers/HGDTI_drive/` y `papers/HGDTI_drive.zip` (gitignored; sin licencia).

**El modelo no tiene código fuente publicado.** `src/` trae `HGDTI.py`, `args.py`, `utils.py`,
`setup.py`, pero el módulo del modelo (`tools`) solo está compilado: `tools.so` (Cython) y
`tools.cpython-36/37.pyc`. El `readme.ipynb` lista `src/tools.py` y un `run.ipynb` que no están; el
enlace de Colab del readme pide sesión. **Reconstrucción:** `tools.py` descompilado con decompyle3
3.9.3 desde `tools.cpython-37.pyc` (sha256 `da4e0532b9494fb4…`), limpio, sin cambios salvo un
encabezado; vive solo en `external_code/HGDTI/src/tools.py` (DGX), no en el repo. No se ejecutó el
binario.

**Lo que hace el código:**
1. **Grafo de evaluación = etiquetas de prueba.** `train_and_evaluate` llama
   `model(DTItest, *DTI_normalize(DTItest))`, y `DTI_normalize` pone en la matriz fármaco–proteína
   cada par de prueba con su etiqueta: todo positivo de prueba es una arista. El modelo agrega con
   esa matriz (`node_het_agg`: `d_p_agg = matmul(drug_protein_normalize, protein_agg)`, 10 rondas).
   En entrenamiento usa la matriz de entrenamiento; en validación, la de validación (misma fuga
   en la selección de época).
2. **Negativos "confiables":** el 50% de los pares desconocidos menos parecidos a las interacciones
   conocidas (`exp(-(s^DT + s^TD))`), calculado con **todas** las DTIs (prueba incluida); luego 10
   por positivo, muestreados **una vez antes** del `StratifiedKFold` (cambian también la prueba).
3. **Columnas muertas:** 1,088 de 1,512 proteínas (72%) sin ninguna DTI; 72.5% de los negativos
   confiables caen ahí.
4. Bueno: época elegida por AUPR de validación (10% del entrenamiento), no por la prueba.
5. Sus resultados guardados en el Drive: AUROC 0.988–0.9999 por fold (artículo: 0.979).

**Controles sin modelo (local, sus datos):** su propio puntaje de similitud separa positivos de
sus negativos confiables con AUROC **0.937**, y de negativos uniformes con **0.824**; el grado de la
proteína (sin contar el propio par) da 0.89 contra ambos.

**Figura 8** ("random sampling" baja 3.4 pts de AUROC → "the importance of negative sampling
technology is self-evident"): **no se sigue.** Como los negativos se muestrean antes del split,
cambiar el muestreo cambia el examen, no solo el entrenamiento; y sin modelo el examen ya es 11 pts
más fácil con negativos confiables, más que los 3.4 que "pierde" el modelo. Además la selección usa
las DTIs de prueba, el eje empieza en 0.8, y "as expected / self-evident" es circular.

**Figura 9** (ablación de redes y características): medida dentro de la evaluación con fuga y con
negativos fáciles; **nunca quita la red fármaco–proteína**, que es la que filtra las etiquetas, así
que las caídas pequeñas (0.5–1.2 pts en a–c) son "sobre un grafo con fuga". "Significantly reduced"
sin prueba estadística; los "10 trials" parecen los 10 folds de una sola CV (no independientes).
El panel d (sin huella ni PseAAC: 0.87 y mucha varianza) es el más informativo. **Figura 10:** con
0 capas (sin pasar mensajes por el grafo) ya da 0.958; con 1 capa salta a 0.99. Compatible con que
casi todo el puntaje sea examen fácil y el salto sea la entrada de la red con fuga (interpretación;
la mide el paso 2 del rerun).

**Experimentos en curso** (`analysis/hgdti_rerun.py`, jobs 3772–3774, semillas 10/11/12;
`analysis/hgdti_negatives_arm.py`, jobs 3779–3781):
- rerun: (1) tal cual; (2) todas las pasadas con el grafo de entrenamiento; (3) negativos de prueba
  uniformes; (4) emparejados por grado; `protocheck` en cada paso.
- brazos de negativos (responde la Fig. 8 con su código): B = entrenado con negativos al azar,
  evaluado en los **mismos** tres exámenes (confiables, uniformes, emparejados); C = su barra de
  "random sampling" con el flujo publicado.
- Pruebas cortas (local, 20–30 épocas, 1 fold): tal cual **0.989** (piso 1.000 = eco), grafo de
  entrenamiento 0.885 (piso 0.896), uniformes 0.811 (piso 0.895), emparejados 0.534 (piso 0.748);
  brazo B 0.842 / 0.782 / 0.556; brazo C 0.963 (Fig. 8: 0.953). Cifras definitivas: pendientes.
- Detalles: cada época ~2.5 s (su `forward` recorre los pares en Python); una tarea por semilla.

**Resultados finales (2026-11-15; 3 semillas × 10 folds, 1000 épocas; media ± DE entre semillas;
`results/comparison/hgdti_rerun_s1{0,1,2}.json`, `hgdti_negatives_arm_s1{0,1,2}.json`).**

| paso | AUROC | piso sin modelo | margen | `protocheck` (30 folds) |
|---|---|---|---|---|
| 1 tal cual (grafo con etiquetas de prueba) | 0.9995 ± 0.0000 (AUPR 0.994) | 1.000 (eco) | −0.0005 | fuga error 30/30; piso error 30/30 |
| 2 grafo de entrenamiento | 0.946 ± 0.007 | 0.887 (grado proteína) | +0.060 | fuga ok; piso ok 22, warn 7, error 1 |
| 3 + negativos de prueba uniformes | 0.880 ± 0.001 | 0.885 (grado) | −0.004 | piso error 17, warn 13 |
| 4 + emparejados por grado | **0.573 ± 0.008** | 0.740 (adamic_adar) | **−0.167** | piso error 30/30; TV 0.00 |

- Paso 1: el piso corregido (sin eco) sería 0.887; TV de negativos vs positivos 0.68; 74% de los
  negativos de prueba caen en proteínas sin ninguna DTI (columnas muertas).
- Con negativos emparejados el modelo queda **17 pts por debajo** de un puntaje sin aprendizaje
  (`protocheck`: los negativos de entrenamiento —"confiables"— difieren de los de evaluación, TV 0.70).
- **Brazo B** (entrenado con negativos al azar, mismos exámenes): confiables **0.923 ± 0.004**,
  uniformes **0.902 ± 0.004**, emparejados **0.663 ± 0.012**. Frente al brazo con negativos
  confiables (0.946 / 0.880 / 0.573): solo gana en su propio examen (+2.3 pts) y pierde en los otros
  dos (−2.2 y −9.0 pts). Los negativos "confiables" no hacen un mejor modelo; hacen un examen más fácil.
- **Brazo C** (barra "random sampling" de la Fig. 8 con su flujo publicado): **0.998 ± 0.001**
  (AUPR 0.965), no 0.953. Con el grafo de prueba dentro, ambos muestreos dan ≈0.998–0.9995; la
  diferencia 0.987 vs 0.953 de la Fig. 8 no se reproduce con el código publicado.

**¿Por qué el piso con negativos emparejados es 0.740 (vs ~0.52 en miRNA)?** (`analysis/hgdti_floor_diagnostic.py`,
split propio de 10 folds, mismo muestreador; reproduce 0.75.) No es fuga: el emparejado conserva el fármaco y la
clase de grado de la proteína (grado 0.51, pref_attach 0.51), y lo que separa es la señal de 3 caminos
(common_neigh 0.743, adamic_adar 0.751): el 70% de los positivos de prueba tiene un camino fármaco→proteína→fármaco→
proteína contra 29% de los negativos. Esa señal es **familias de blancos**: la homología de secuencia de la proteína
con los blancos conocidos del fármaco, sola, da 0.774, y correlaciona con adamic_adar (Spearman 0.71); en fármacos
sin blancos de entrenamiento (~9%) ambas dan 0.50. Es biología legítima que un modelo debería aprender (los
inhibidores de cinasas pegan a muchas cinasas), por eso el piso es más alto que en miRNA–enfermedad. Que HGDTI
(0.573) y aun el brazo B (0.663) queden debajo hace el resultado más fuerte, no más débil.

**Integrado al manuscrito (2026-11-15, a pedido del usuario):** resumen ("three papers' models fell to
0.52--0.57, at or below the floor"; 291 palabras), §4.2 (párrafo "Fourth": HGDTI en ~95 palabras), Discusión,
Conclusión, Limitación (iv) (módulo reconstruido desde bytecode), Apéndice B → "Three surveyed papers" con
párrafo de HGDTI (incluye la explicación del piso 0.740) y Tabla B.3 (`tables/tableS5_hgdti_rerun.tex`),
Tabla 3 (‡ en la celda D2 de HGDTI), E3 en las tablas resumen, disponibilidad de datos. Compila (46 págs.).
El cuerpo sube ~135 palabras: el recorte a 6,000 sigue pendiente (ahora ~525 de exceso).
**Apéndice C (mismo día, a pedido del usuario):** HGDTI como cuarto caso de `protocheck` ("on four published
evaluations"): párrafo y 4 filas en `tableS3_protocheck_cases.tex` (rangos sobre 30 folds). Tal cual: fuga fail
30/30, negativos warn (TV 0.63–0.75), columnas muertas warn, margen fail contra el eco (1.000); grafo de
entrenamiento: margen −0.5 a +9.2 (22 ok, 7 warn, 1 fail); uniformes: 13 warn, 17 fail; emparejados: margen
−22.1 a −12.5 (fail 30/30), negativos warn por desajuste entrenamiento–evaluación (TV 0.63–0.74). El usuario
pidió no preocuparse aún por el límite de palabras: se corrige al final.
**Lo que los autores de HGDTI reconocen (pp. 12–13; no hay sección de limitaciones):** (1) posibles "easy
predictions" por proteínas homólogas y fármacos similares, probado quitando positivos redundantes (Figs. 4b–e,
5b–e: "still remarkably outperforms"); el examen no cambia, así que no puede ver la fuga; (2) AUPR
"unsatisfactory" en DTIs únicas (Fig. 4f); (3) arranque en frío ("cannot aggregate the multi-source
information"). No mencionan: adyacencia de prueba, negativos antes del split, 72% proteínas sin DTI, baseline
sin aprendizaje, pruebas estadísticas. Agregado como frase en el Apéndice B (a pedido del usuario).

---

## 2026-11-14 (noche) — HybridGNN con su propio código: 0.976 reproducido; corregido, debajo del piso

**Por qué.** El usuario encontró el repo de HybridGNN (`ahmad2026hybridgnn`, ref. 4):
github.com/mbasharatahmad/HybridGNN-miRNA-disease, commit `f441278`, sin licencia → clonado fuera
del repo (`/raid/home/umoya/scripts/external_code/`), `cv_mirna_split.py` importado sin modificar
(con `optuna` sustituido por un módulo vacío: solo lo usa la ruta de tuning, que no corremos).
El artículo (PDF en `papers/hybridGNNpdf`, no versionado) se comparó con el código.

**El código no implementa el protocolo que describe el artículo:**

| | artículo | código |
|---|---|---|
| partición | `RandomLinkSplit` 80/10/10, validación | KFold 5 sobre positivos (80/20), sin validación |
| grafo | aristas de entrenamiento | **matriz completa**, una vez para todos los folds |
| características | promedio secuencia + GIP + funcional | solo GIP **de la matriz completa** → PCA; MDMF **reconstruye la matriz completa** |
| selección | Optuna y early stopping sobre validación | **mejor época por AUC de prueba** ("We'll use test_mask … as the validation") |
| negativos | 20% / 10% dinámicos | uniformes 1:1 fijos |
| datos | 728 × 175, 18,738 | `alldata.xlsx` (HMDD v4.0) da 1,911 × 2,360, 31,461 |

Explica por qué su "cold-miRNA" (0.968) casi no cae: las asociaciones de esos miRNA siguen en el
grafo y en las características. En la Tabla 3, HybridGNN es "yes" en D2 por su texto; su código
lo contradice (mismo tratamiento que NIMGSA: fila intacta + nota).

**Experimento** (`analysis/hybridgnn_rerun.py`, jobs 3727 y 3730; el 3726 falló por un lock de
git al compartir el clon con el 3727; 5 semillas × 5 folds, 200 épocas, hiperparámetros de su
Tabla 1). Pasos: (1) su función tal cual; (2) mejor época por validación (1/8 de los positivos de
entrenamiento + tantos negativos); (3) grafo, GIP, PCA y MDMF solo con positivos de entrenamiento;
(4) el modelo del paso 3 con negativos emparejados (exacto; 0 fallback uniforme, ~3% al bin vecino).
Piso = `protocheck` 0.2.0 sobre los mismos pares (con fuga incluye `input_echo`).

| AUROC (media ± DE entre semillas) | HMDD v4.0 (sus datos) | piso | HMDD canónica (5,430) | piso |
|---|---|---|---|---|
| 1. tal cual | **0.9762 ± 0.0009** | 1.000 (eco) | 0.9523 ± 0.0047 | 1.000 (eco) |
| 2. selección por validación | 0.9759 | 1.000 | 0.9477 | 1.000 |
| 3. sin fuga en grafo ni características | 0.9302 | 0.9225 | **0.8643** | **0.8919** |
| 4. + negativos emparejados | **0.5180** | **0.5230** | 0.5357 | 0.5334 |

**Lectura.**
- El paso 1 reproduce su cifra: 0.9762 frente a 0.9765 del README y de su ablación (el resumen dice
  0.9715). En la canónica da 0.9523 frente a su 0.9625 (Tabla 2); usamos los hiperparámetros de su
  Tabla 1, no unos ajustados a esa matriz.
- Elegir la época con la prueba vale poco (−0.03 y −0.5 pts).
- Las fugas de grafo y características valen 4.6 pts (v4) y 8.3 pts (canónica). Sin ellas el modelo
  queda +0.8 pts sobre el piso en v4 y **2.8 pts debajo** en la canónica.
- Con negativos emparejados queda en el piso: −0.5 pts (v4) y +0.2 (canónica). Total:
  0.976 → 0.518 (−46 pts) en sus propios datos.
- `protocheck` en cada paso: (1, 2) fuga `fail` (100% de los positivos de prueba en el grafo), margen
  `fail` contra el eco; (3) fuga `ok`, margen `warn` (v4) / `fail` (canónica); (4) margen `fail`
  (v4) / `warn`–`fail` (canónica), y el aviso de negativos correcto (entrena uniforme, evalúa emparejado).

**Reparto sin orden de las tres fugas** (`hybridgnn_leak_factorial.py`, jobs 3749 canónica y 3750
v4; 8 combinaciones grafo × GIP × MDMF, época por validación, cada modelo con negativos uniformes y
emparejados; Shapley sobre los 24 órdenes). Total desde "todas las fugas, uniformes" hasta "ninguna,
emparejados":

| factor | HMDD v4.0 (45.8 pts) | canónica (41.1 pts) |
|---|---|---|
| negativos uniformes | **40.6** | **30.5** |
| grafo con aristas de prueba | 2.9 | 5.9 |
| similitud GIP de la matriz completa | 2.3 | 4.7 |
| MDMF de la matriz completa | 0.0 | 0.0 |

DE entre semillas ≤ 0.6 pts. MDMF no aporta nada (con o sin fuga da lo mismo). Interacción: con
negativos emparejados las fugas pesan más (canónica: 0.672 con grafo+GIP con fuga contra 0.537 sin
ninguna; con uniformes 0.948 contra 0.864): cuando la popularidad ya no separa, el modelo usa la fuga.

**Integrado al manuscrito** (mismo día): §4.2 "Fourth" cubre ahora los dos artículos; Apéndice B
pasa a "Two surveyed papers rerun with their own code" con la Tabla B.2 (`tableS4_hybridgnn_rerun.tex`);
nota ‡ también en la fila de HybridGNN de la Tabla 3; HybridGNN como tercer caso del Apéndice C y de la
Tabla C.1; resumen, Discusión, Conclusión, Limitación (iv), §4.1, tablas E3 y Data availability.
Resumen en 299 palabras (conteo estricto). **El cuerpo sube a ~6,390 palabras** (límite 6,000): el
recorte es ahora obligatorio antes de someter. `2047580`

---

## 2026-11-14 (tarde) — `protocheck` 0.2.0 y el ejemplo detallado de NIMGSA y MGCNSS (Apéndice C)

**Por qué 0.2.0.** En NIMGSA publicado (job 3711, versión 0.1.0) la fuga salía `fail` pero el
margen salía `ok` a +7 pts, porque ninguna de las cuatro heurísticas puntúa un par por su propia
arista (la diagonal de co-vecinos se anula a propósito), mientras que devolver la entrada da
0.970. **Cambio:** si hay positivos evaluados dentro de la entrada del encoder, el piso "as
evaluated" incluye `input_echo` (1 si el par está en la entrada; grado como desempate) y el margen
nunca sale `ok` (`margin_interpretable: false`). El mensaje ahora nombra la heurística de la que
sale el piso (antes nombraba la del piso corregido). Sin fuga no cambia nada. 28 tests (4 nuevos).
Repo público: commit `e1d082d`, CI verde, etiqueta `v0.2.0`; copia congelada idéntica a la etiqueta.

**Validación repetida con 0.2.0** (jobs 3716 y 3719, idénticos): 40/40 fugas, 40/40 negativos,
0 falsas alarmas; x-check del piso igual (0.0114, 0.0002, 0.0106, 0.0008, 0.0018; Welch |z| ≤ 1.69);
ogbl-ddi 2/2, paridad 7.35e-10. Ningún estado cambió; solo el piso de referencia de las 40 celdas
con fuga (ahora 1.000 por `input_echo`), que el manuscrito no reporta.

**MGCNSS cambia de lectura:** con la red del encoder, `input_echo` = 1.000 (todos los positivos de
prueba están en la entrada, ningún negativo) → margen −1.3 pts, `fail`. Las cuatro heurísticas
siguen 2.6–4.1 pts debajo de 0.9874, como decía el texto.

**NIMGSA con 0.2.0:** publicado + entrada → fuga `fail` (77–83%), eco 0.966–0.974, margen −2.9 a
−3.9 `fail`; solo filas de prueba → todo `ok`, margen +6.1 a +8.8 (el punto ciego: fuga por la
similitud); corregido → margen −1.7 a +1.2 (3 warn, 2 fail).

**Manuscrito:** §5.1 condensa el párrafo de MGCNSS en uno que cubre los dos casos y remite al
**Apéndice C** (texto detallado por escenario + Tabla C.1, `tables/tableS3_protocheck_cases.tex`).
Una frase nueva en la descripción de la herramienta (eco y margen bajo fuga), la validación dice
"re-run again with version 0.2.0, with the same counts", Data availability cita 0.2.0.
**Aviso de extensión:** el cuerpo (sin tablas, figuras ni apéndices) ya estaba en ~6,240 palabras
contra el límite de 6,000 de JBI; este cambio suma 11. Hay que recortar antes de someter.

---

## 2026-11-14 — NIMGSA con su propio código: el 0.9354 se reproduce exacto y cae al piso de popularidad

**Por qué.** Hasta hoy, de NIMGSA (`jin2022nimgsa`) solo usábamos su matriz; el manuscrito no
podía decir que *NIMGSA* se infla, solo que su protocolo tiene los ingredientes. El usuario
dio el repo (github.com/zhanglabNKU/NIMGSA, commit `5bf10a9`, sin licencia → clonado fuera
del repo en la DGX, `/raid/home/umoya/scripts/external_code/NIMGSA`; solo se importa su
`models.py` sin modificar).

**Lo que revela su código y el artículo no dice:**
1. Los 5 folds son **por filas de miRNA** (cold-start): cada fold pone en cero las filas de
   20% de los miRNA. Las asociaciones de prueba sí salen de la entrada.
2. `show_auc` puntúa **la matriz completa** (495 × 383) contra `m-d.txt`: el 80% de las filas
   evaluadas son de entrenamiento.
3. `m-m.txt` es fija para los 5 folds y **73.6% de sus entradas son exactamente la GIP de la
   matriz completa**: los vecinos de un miRNA "de prueba" se eligen con sus asociaciones
   verdaderas (`d-d.txt`: 17.3%; las enfermedades nunca se ocultan).
4. Negativos: todos los ceros (uniformes). `m-d.txt` es idéntica a nuestra matriz.

**Experimento** (`analysis/nimgsa_rerun.py`, job 3704, 5 semillas × 5 folds, 300 épocas,
sus hiperparámetros). Reproduce `fivefoldcv.py` con el mismo orden de RNG; semilla 1, fold 1
da **0.9354, la cifra publicada**. Luego, por fold: evaluar solo filas de prueba; recalcular
la parte GIP de las similitudes con la matriz del fold (`refit`; aproximación: la similitud
funcional restante también sale de HMDD y no se puede recalcular); y negativos emparejados por
grado (muestreador exacto, 0 fallbacks uniformes, 603 de 27,150 al bin vecino).

| AUROC (media de semillas) | Matriz completa (su evaluación) | Filas de prueba, negativos uniformes | Filas de prueba, emparejados por grado |
|---|---|---|---|
| NIMGSA, similitud publicada | **0.9366** | 0.9210 | 0.5417 |
| NIMGSA, similitud `refit` | 0.8971 | **0.8559** | **0.5264** |
| Grado de la enfermedad (sin modelo) | 0.8647 | 0.8517 | 0.5254 |
| Eco de la entrada (sin modelo) | **0.9702** | 0.8517 | 0.5254 |
| Propagación por similitud publicada (sin modelo) | 0.9211 | 0.8860 | 0.5637 |
| Propagación por similitud `refit` (sin modelo) | 0.9263 | 0.8917 | 0.5531 |

DE entre semillas ≤ 0.0024; entre folds 0.004–0.013.

**Lectura.**
- Evaluar sobre filas de entrenamiento cuesta poco (−1.6 pts), pero devolver la entrada sin
  modelo da 0.970 con su evaluación: **más que NIMGSA**. Esa evaluación no distingue un
  modelo de una copia de sus datos.
- La fuga grande es la similitud: recalcular su parte GIP baja 6.5 pts en filas de prueba
  (0.921 → 0.856), y deja a NIMGSA **0.4 pts sobre el grado de la enfermedad**.
- Con negativos emparejados, NIMGSA queda en 0.526, **+0.1 pts sobre la popularidad**. Total:
  0.9366 → 0.5264 (−41 pts).
- No explicado aún: la propagación sin modelo con la similitud `refit` (0.892 / 0.553) supera al
  modelo `refit`. Puede ser señal real de la similitud funcional o la fuga residual de esa
  parte (sale de anotaciones HMDD); no se distingue con estos archivos.
- Cambio respecto a la Tabla 3: el *artículo* sigue siendo `unclear` en D1/D2 (el codebook
  clasifica el texto), pero el *código* muestra folds por nodo y entrada enmascarada.

**Integrado al manuscrito** (§4.2, Apéndice B, nota ‡ en Tabla 3) en `d5913c3`.

**Reparto sin orden (job 3753, 2026-11-14, `nimgsa_rerun.py --full-matched`).** Se reentrenó con el
mismo orden de RNG (todas las cifras del job 3704 salen idénticas) y se agregó la celda que faltaba:
matriz completa con negativos emparejados (0.5416 con la similitud publicada, 0.5343 recalculada).
Shapley sobre los tres factores, de 0.9366 a 0.5264 (41.0 pts):
**negativos uniformes 36.5 pts, similitud con fuga 3.0, evaluar la matriz completa 1.5** (DE entre
semillas ≤ 0.2 pts). Con negativos emparejados, evaluar las filas de entrenamiento ya casi no cambia
nada (0.5416 frente a 0.5417): la ventaja de esas filas con negativos uniformes era popularidad.
La similitud funcional no recalculable deja los 3.0 pts como cota inferior. `caaf2f1`

**`protocheck` sobre NIMGSA** (`analysis/protocheck_nimgsa.py`, job 3711, semilla 1, 5 folds;
AUROC del modelo por fold desde el job 3704):

| escenario | edge_leakage | negative_matching | model_free_baseline |
|---|---|---|---|
| publicado, solo los pares (lo que ve un lector) | unchecked | warn (TV 0.58) | ok, +0.070 a +0.074 |
| publicado + entrada del modelo (A0) | **fail** (83.2% de los positivos evaluados están en la entrada) | warn | ok, +0.070 a +0.074 |
| solo filas de prueba | ok | warn (TV 0.57) | ok, +0.061 a +0.088 |
| corregido (emparejados, similitud recalculada) | ok | warn (entrena con todos los ceros, evalúa emparejados) | **warn** en 3 folds (+0.005 a +0.012), **fail** en 2 (−0.002, −0.017) |

Dos límites de la herramienta que este caso deja a la vista:
1. **La fuga por similitud no se ve** (está en su alcance declarado): "solo filas de prueba" sale
   con fuga `ok` y margen de 6–9 pts, y 6.5 de esos puntos desaparecen al recalcular la similitud.
2. **Con fuga, el piso no captura el eco.** Las heurísticas ven las mismas aristas filtradas pero
   ninguna puntúa "la arista ya está en la entrada", así que el piso queda en 0.865 (grado) y el
   margen sale `ok` (+0.07), cuando devolver la entrada da 0.970. El `fail` de fuga sí lo cubre,
   pero el margen aislado engaña. Posible mejora para 0.2.0: una heurística "eco" en el piso.


---

## 2026-11-03 — Adoptado el muestreador emparejado exacto; tablas actualizadas; llega la fase 3 del auditor

### El muestreador exacto, adoptado para evaluar

Decisión del autor: los negativos emparejados de **evaluación** se sacan con
`training/splits.py::sample_degree_matched_negatives_exact(neighbour=True)`. Enumera los candidatos válidos del contenedor y,
si está agotado, toma el contenedor vecino más cercano; nunca cae a uniforme. El entrenamiento sigue con el muestreador por
batch (16 intentos y fallback uniforme), así que los modelos no cambian. Los dos son negativos emparejados por grado y solo
difieren en el 3–4 % de positivos con contenedor agotado de los grafos externos. Métodos lo dice, y aclara que lo que
coincide entre entrenamiento y evaluación es el *tipo* de negativo.

**Código:**
- `analysis/aggregate_trained_grid.py` (`e638549`): las celdas emparejadas entrenadas salen de los `_evalpolicy`
  (`degree_matched_exactnb`) y **todos los pisos son la media de las 4 semillas del grid**, no la partición única de la
  semilla 42.
- `trained_grid_summary.json` regenerado.
- Fig. 4 regenerada.
- `make_manuscript_tables.py::table6_protocol_grid` lee las celdas emparejadas de los `_s42_policyexactnb`.
- `analysis/hmdd_hidden_positives.py --policy exactnb` (job 670, `27f0204`).

**Manuscrito:**
- **Tabla 6** (grid de pisos, sigue en una partición, semilla 42): celdas emparejadas de los 5 externos 0.5244–0.5497
  (antes 0.5580–0.5789). Inflación +0.335 a +0.464 (antes +0.316 a +0.426); la nuestra, +0.342, sigue dentro.
- **Tabla 7:** corregido entrenado 0.612–0.634 (antes 0.618–0.641); pisos (4 semillas) 0.524–0.541; márgenes corregidos
  **+0.070 a +0.107** (antes +0.043 a +0.083); márgenes convencionales −0.006 a +0.003, detrás en 2 (antes en 3).
- **Texto:**
  - Banda "0.618–0.641" → **0.612–0.633** en Abstract, Resultados, Discusión, Conclusión, caption de la Fig. 4 y tabla resumen.
  - Pérdida "0.26–0.37" → 0.26–0.38. Highlight 1 y contribuciones "0.62–0.64" → 0.61–0.63.
  - Eje de negativos "0.29–0.41" → 0.30–0.45. "Every heuristic falls to 0.55–0.58" → 0.52–0.55.
  - Banda "0.023-wide" → 0.022.
  - Ruido de etiquetas: 23 % → 25 % de negativos emparejados registrados en v3.2, y la caída "0.30 → 0.25" → **0.31 → 0.26**.
    La fracción explicada no cambia: **un sexto** (16.4 % contra 16.2 %).
  - Discusión de la asimetría: "within 1.3 points, behind on three, 4.3–8.3" → 0.7, two, 7.0–10.7.
- **Sin cambio:** nuestro grafo (0.6276, 0.5912, +0.036; fallback 0 %), la Tabla 5 y el "4.7 points" (pisos uniformes),
  MGCNSS (sus propios negativos).
- Compila limpio.

La anomalía de la Tabla 7 se agranda: nuestro margen se cierra (+0.053 → +0.036) mientras los externos se abren a +0.07–0.11.
Sigue declarada como abierta.

### La fase 3 del auditor (`audit_result/AUDIT_REPORT_Abraham_Sanchez_fase3.zip`)

Compara su fase 2 contra nuestros artefactos. Hallazgos:
- **F3-1** (muestreador con 16 intentos): lo mismo que encontramos y ya está resuelto arriba. Él lo cuantificó por su lado:
  con nuestros 16 intentos, sus 10 celdas emparejadas pasan la regla.
- **F3-2 (media–alta, NUEVO):** `analysis/protocheck_mgcnss.py` lee los folds de MGCNSS con base 1 **para los negativos
  también**, cuando son base 0 (su E-3). Así, dos cifras del manuscrito son **falsas**: "11–14 evaluation negatives are known
  associations" (con la base correcta son 0) y "TV 0.52–0.56" (el valor correcto es 0.529–0.578). Pendiente: corregir.
- **F3-3** (ModulePred) y **D** (adjudicación): ya resueltos el 2026-11-02.
- **F3-4:** su GCN da 0.605–0.624 corregido; sin cambio.
- **F3-5:** con los márgenes viejos, `margin_warn = 0.05` habría avisado en 2 de 5 grafos sobre el protocolo corregido. Con
  los nuevos (+0.070 a +0.107) ya no avisa en ninguno.
- **F3-6:** el control sin entrenar no tenía sensibilidad demostrada. Ya lo cambiamos: corrimos HGT y GCN sin entrenar y
  pusimos la salvedad de arquitectura. Él sugiere además un **control positivo** (algo sin entrenar que sí suba con la fuga),
  que queda como opción.
- **F3-7 (baja):** la Fig. 2 de Métodos dice que el emparejado "empata en 0.5"; en realidad es ≈0.5, porque 8 contenedores
  dejan señal de grado dentro de cada uno.
- **F3-8 (baja):** reproducibilidad del grafo propio. `01_download` usa `mygene.info` en vivo, sin versión, y su
  reconstrucción da 44,158 aristas miRNA→gen contra nuestras 44,186 (−28).
- **Grafo propio reconstruido (5e):** el resto del grafo coincide exacto. Su pista A sobre él reproduce nuestro piso con
  diferencias ≤ 0.005 (gene_degree 0.873/0.513 contra 0.8712/0.5126; Adamic–Adar 0.867/0.593 contra 0.8630/0.5912). Su GCN
  (pista B) va de 0.900 a 0.686 y es super-aditiva, así que **C1 y C2 se sostienen en nuestro grafo con un modelo
  independiente**. Su GCN sin entrenar sí se mueve en nuestro grafo (0.67 uniforme contra 0.51 emparejado), coherente con la
  salvedad de arquitectura.

### F3-2 y F3-7, corregidos

**F3-2.** `analysis/protocheck_mgcnss.py` (`be7c54a`) ahora lee los folds con positivos en base 1 y negativos en base 0, y
**verifica las dos bases por fold** antes de auditar. Hubo que copiar `result.mat` a la DGX con `scp`; el SHA-256 coincide.
Job 672 (`e2a6cca`):
- Con base 0, **0** negativos son asociaciones conocidas y ninguno queda fuera de rango.
- Con base 1, como estaba, 11–14 eran asociaciones conocidas y además **1–9 negativos por fold tenían índice −1**, que numpy
  toma en silencio como la última fila o columna.

Cifras corregidas en el manuscrito (párrafo de MGCNSS en la sección de `protocheck`):
- Se quitó "11–14 evaluation negatives are known associations".
- TV 0.52–0.56 → **0.53–0.58**; TV entrenamiento-contra-evaluación 0.02–0.06 → **0.02–0.04**.
- Margen sobre el piso que ve las mismas aristas: 2.2–2.9 → **2.6–4.1 puntos**.
- Una frase nueva dice que esos archivos necesitan bases separadas (`--neg-index-base`).

Las conclusiones no cambian (fuga del 100 %, aviso de negativos, margen chico). Las cifras de su fold 0 (TV 0.5635, piso
0.9567) coinciden con las del auditor.

**F3-7.** El caption de la figura del mecanismo de popularidad ya no dice que el negativo emparejado "empata": dice que
empata aproximadamente, y que con 8 contenedores un scorer de solo grado llega a ~0.51–0.55.

### Documentos internos y láminas, alineados con el manuscrito

- **`results/PROTOCOLO_Y_CIFRAS_VIGENTES.md`:**
  - La regla 3 ahora precisa que lo que coincide entre entrenamiento y evaluación es el *tipo* de negativo; la evaluación usa
    el muestreador exacto, y siempre hay que reportar la tasa de fallback.
  - En la tabla de arquitecturas, `random` queda marcada como "no es un control" y se agregan las filas de HGT y GCN sin
    entrenar.
  - Sección nueva con los 5 grafos externos (Tabla 7) y la lista de cifras retiradas: la banda 0.618–0.641, los márgenes
    4.3–8.3, los pisos ~0.55–0.58 y las cifras de MGCNSS con la base equivocada.
- **`results/EVALUATION_AUDIT.md`:** los cuatro pasajes que citaban el "untrained control" ahora llevan la corrección y las
  filas sin entrenar.
- **`audit_independent/INDEPENDENT_AUDIT_GUIDE.md`:** **no se reescribió**, porque es el registro de lo que recibió el
  auditor. Se le agregó un apéndice posterior a la auditoría con lo que cambió en C1–C5.
- **Láminas:**
  - `01_context`: "el control sin entrenar no se mueve" pasa a "las mismas redes sin entrenar se quedan en el azar". Además
    se corrigió un dato viejo de semanas: "0/7 artículos publican una línea base" → "15 de 21 no la publican".
  - `05_estado_actual`: las tres menciones; la fila aleatoria ahora se presenta como verificación de la métrica, no como
    control.
  - `03_model_results`: solo cambia la etiqueta.
  - `analysis/make_slide_figures.py`: etiqueta y anotación ("azar por construcción"); las tres figuras de las láminas se
    regeneraron.
  - El deck compila.
- `RESUMEN_AUDITORIA.md` no se tocó: solo trata de nuestro grafo y no repite ninguna de las afirmaciones corregidas.

### `protocheck` sale a su propio repositorio

Para que otros lo usen, `protocheck` se separó en **https://github.com/UlisesMoyaSanchez/protocheck**: público, licencia
**MIT**, etiqueta **v0.1.0**, clon local en `~/Documents/personal/scripts/protocheck`.
- **Empaquetado:** `pyproject.toml` con layout `src/`; el nombre de distribución es `lp-protocheck` porque `protocheck` ya
  existe en PyPI; el import y el comando siguen siendo `protocheck`. Se agregaron `--version`, un README para usuarios
  externos, `CITATION.cff`, `CHANGELOG.md` y un notebook de Colab que instala la etiqueta v0.1.0.
- **CI de GitHub Actions** con Python 3.9–3.12, en verde (las acciones van en v7).
- **Pruebas:** la instalación desde GitHub en un entorno limpio y los 5 ejemplos funcionan.
- La creación del repo público la bloqueó el clasificador de permisos; el autor corrió `gh repo create` él mismo.

**En este repo:**
- `protocheck/` queda como **copia congelada de v0.1.0**, sincronizada desde la etiqueta. Respecto de la versión anterior
  solo cambian docstrings, la entrada de la CLI, `--version` y la carpeta de salida de los ejemplos; **la lógica de los
  checks es idéntica**, así que la validación (job 565) sigue valiendo. Los 24 tests pasan, incluidas las 2 comparaciones
  contra torch.
- `protocheck/README.md` dice que no se edite aquí y explica cómo actualizar la copia.
- `notebooks/protocheck_colab.ipynb` es el mismo del repo nuevo.
- El README raíz apunta al repo nuevo.
- **Manuscrito, "Data availability":** cita `protocheck` en su repositorio (MIT, v0.1.0, `pip`, Colab) y el repo de análisis
  con su copia congelada. El `[STAGE]` ahora pide reemplazar las dos URL por DOIs de Zenodo antes de someter.

**Pendiente:** el DOI de Zenodo, que tiene que activar el autor, y opcionalmente PyPI.

---

## 2026-11-02 — La auditoría independiente: cuatro afirmaciones tocadas y una regla de falsación disparada

**Qué llegó.** Abraham Sánchez (con Claude Sonnet 5.5 como asistente) entregó el reporte de la auditoría independiente como
`audit_result/AUDIT_REPORT_Abraham_Sanchez_paquete.zip` (sin trackear). Trae el reporte en Markdown, su código (`trackA/B/C/E.py`
y otros), los lanzadores SLURM, los JSON de cada número y los logs (jobs 528–547 en `dgxa100jal`). Siguió la guía
`audit_independent/INDEPENDENT_AUDIT_GUIDE.md` en `abd0025`, cubrió las pistas A–E y entregó la Fase 2 sin ver nuestras cifras.
Respetó la independencia: no leyó `results/`, `protocheck/` (hasta después de escribir sus expectativas), `BITACORA.md` ni el
manuscrito más allá del Abstract. **No le enviamos el grafo propio**, así que C1 quedó probada en 5 de 6 grafos y C2 solo con
su GCN, no con nuestros cuatro modelos ni con el confound DDP/1-GPU. Hoy se hizo la Fase 3 (comparar contra lo nuestro); no se
ha editado nada todavía.

Notas de proceso que reportó él mismo: el commit de congelamiento de la guía está vacío (usó el HEAD); una vez corrió `python3`
en el login de la DGX en vez de por SLURM (sin efecto, rehecho como job 534); la descarga de `cksnp_gnn` desde
`public.aibiochem.net` se cuelga desde la DGX (H1, la terminó desde su equipo y el hash coincide); PMC bloquea con reCAPTCHA el
acceso automatizado a 11 de 21 papers y lo resolvió con E-utilities `efetch` (H7).

### Lo que se reprodujo

- **Datos.** Los hashes y formas de los seis grafos externos coinciden con `DATA_ACCESS.md`, incluido el hash parseado de
  `canonical5430` (`78f1a3cd…77d04e`).
- **C1 (fenómeno), 5/5 grafos externos.** Con su propia GCN bipartita (2 capas, 3 semillas, 1000 épocas, selección por
  AUROC de validación): convencional → corregido 0.906→0.611 (canonical5430), 0.886→0.605 (digamn), 0.942→0.624 (couplemda),
  0.990→0.621 (meahne), 0.893→0.615 (cksnp_gnn). Caída de 0.28–0.37 (la regla pedía ≥0.15) y corregido a 0.050–0.064 del piso
  (regla ≤0.10). Nuestro rango corregido es 0.618–0.641 con otra arquitectura; la guía solo exige el fenómeno.
- **C2 (super-aditividad), 5/5 con su modelo.** Ejemplo: canonical5430 caída(ambas)=0.295 > 0.175 (solo negativos) + 0.045
  (solo partición). Su lectura del mecanismo (H3) coincide con la nuestra: la parte de "solo partición" es chica (0.003–0.045)
  porque bajo negativos uniformes el piso de grado tapa la fuga; la fuga rinde cuando los negativos ya están emparejados.
- **C3, 5/5.** Mejor heurística (vistas, uniformes) 0.885–0.992 y (retenidas, emparejados) 0.547–0.562; regla >0.85 y <0.65.
  OGB ddi y ppa medidos de forma determinista (AUROC, no Hits@K, así que no se compara con nuestra Tabla 5).
- **Margen del modelo sobre el piso (H6):** 5.0–6.4 puntos; nosotros 3.6–8.3. Mismo mensaje.
- **C5, "reproducida con reservas".** 17 tests pasan; 4 de 5 ejemplos sintéticos disparan exactamente su check; MGCNSS falla
  leakage con 1,086/1,086 en los 5 folds por dos formatos de entrada; la rejilla 2×2 en 5 grafos acierta 40/40; la paridad en
  ddi da diferencia máxima de 2.6e-10 (regla ≤1e-3). **No encontró ningún conjunto con fuga por aristas que saliera `ok`**
  con los insumos correctos.
- **Pista C (mecanismo, opcional).** En un grafo sin estructura, una GCN *sin entrenar* sube de 0.50 a 0.69–0.73 solo por
  dejar las aristas de prueba en la propagación, monótonamente con la fracción visible. Y un desajuste de muestreadores
  (entrenar con negativos más populares que los positivos) invierte el signo del peso de grado y da AUROC 0.236, bajo el azar.
  Esto lo construyó él; no afirma que algún paper lo haga.

### Problema 1 (el más grave): C4 dispara su propia regla de falsación — ModulePred

La regla de la pista D dice que C4 es falsa si algún paper supera a su baseline sin aprendizaje por **≥10 puntos de AUROC**.
El auditor extrajo de la leyenda de la Fig. 2D de ModulePred (BMC Bioinformatics 2024;25:214, imagen incrustada leída a 300 ppi):
ModulePred 83.43 %, RWRH 69.76 %, RWR 68.16 %, DADA 65.64 %. Margen sobre el mejor sin entrenar: **13.7 puntos** (15.3 si se
excluye RWRH). El texto del paper confirma dos de esos números ("from 0.752 to 0.834; Fig. 2D", contra HerGePred), lo que da
confianza en la lectura de la figura. Encontró además que la referencia [28] de RWRH en el paper apunta a un artículo de
resumen de documentos con redes neuronales recursivas, no a RWRH; no cambia nada porque RWR también supera los 10 puntos.

En nuestra encuesta el margen de ModulePred estaba **en blanco** ("figure only", `results/literature_survey_d4_reaudit.tsv`), y
`main.tex:375` dice "In the five papers whose numbers can be read from the text, the headline clears the comparator by 1.7 to
7.4 AUROC points". La frase es literalmente cierta, pero deja fuera el único caso que la contradice. **Pendiente:** verificar
la cifra contra el PDF nosotros mismos (regla de citas: fuente primaria) y, si se confirma, reportar el rango hasta 13.7 o dejar
de decir que los que reportan baseline "le ganan por pocos puntos". Matices a decir: la tarea es priorización gen–enfermedad,
y en el conjunto externo (Fig. 3) RWR y RWRH superan a ModulePred en precisión Top@3.

### Problema 2: los conteos de la encuesta difieren más de lo permitido

La regla de C4 tolera diferencias de ≤2 papers por dimensión. Comparando su calificación final (21/21 con texto literal de PMC)
contra `results/literature_survey.tsv`:

| Dimensión | Nosotros | Auditor | Papers en desacuerdo |
|---|---|---|---|
| D1 (CV sobre aristas) = yes | 19 | 15 | GONNMDA, DGNMDA, HiGLDP, SaeGraphDTI: nosotros `yes`, él `unclear` (diferencia 4) |
| D2 (prueba fuera del encoder) = yes | 7 | 6 | SaeGraphDTI (`yes` → `unclear`); MGCNSS: nosotros `no` (por el código), él `unclear` (solo texto) |
| D3 (negativos de pares no anotados) | 17 | 12 `uniform_unlabeled` | HMCDA, NIMGSA, HybridGNN, MEAHNE, SaeGraphDTI: él `not_described` (diferencia 5) |
| D4 (baseline sin aprendizaje) = yes | 6 | 4 | CKSNP-GNN y Orro: nosotros `yes`, él `unclear`; DTI-MHAPR: nosotros `unclear`, él `no`; HGDTI: nosotros `no`, él `unclear` |

La dirección no cambia (casi todos validan sobre aristas; la mayoría no reporta baseline sin aprendizaje), pero D1 y D3 rebasan
la tolerancia. En D4 los dos `yes` que él no ve los obtuvimos en la re-auditoría de D4 leyendo las tablas y las citas reales de
los comparadores (en Orro, los nombres de la Tabla 2 están revueltos; ver la entrada del 2026-09-06 y
`literature_survey_d4_reaudit.tsv`); su lectura no recuperó esas tablas. En D3 el desacuerdo parece de criterio (si "1:1" sin
decir cómo se eligen los negativos cuenta como "uniforme"). **Pendiente:** adjudicar cada paper contra la fuente con el codebook
ciego y corregir los números de `main.tex:373–386` donde corresponda.

Él señala también (H9) que CKSNP-GNN se compara contra "the optimal AUC recorded in each paper", es decir, cifras copiadas de
otros trabajos con otras particiones; ya lo teníamos anotado en la re-auditoría de D4.

### Problema 3: "an untrained control does not move" depende de la arquitectura

Su control (la misma GCN con pesos aleatorios) **sí se mueve** entre los protocolos completos: canonical5430 0.83→0.53, digamn
0.80→0.54, couplemda 0.70→0.53, meahne 0.66→0.53 (H2). No se mueve al cambiar solo la visibilidad con el muestreador fijo
(digamn 0.800→0.787 con uniformes). El motivo: propagar embeddings aleatorios con A+I normalizada filtra el grado del nodo, y
bajo negativos uniformes el grado basta. Nuestro control (HGT sin entrenar, Tabla S1) se queda en 0.49–0.51 en las **cuatro**
celdas, incluida la convencional donde el grado solo da 0.87: no puntúa nada, así que "no se mueve" es cierto pero poco
informativo. Las dos cosas no se contradicen en datos (grafos y arquitecturas distintos), pero nuestra frase se lee como
general. Aparece en el Abstract (l. 127), el highlight 4 (l. 149) y `main.tex` 279, 685, 728 y 806. **Pendiente:** acotarla a
"our untrained HGT", y considerar citar el resultado del auditor como evidencia de que el paso de mensajes sin entrenar ya
cosecha grado y fuga.

### Problema 4: hallazgos sobre `protocheck`

- **E-2 (media).** Si no se pasa `encoder_edges`, el check de leakage queda `unchecked` (bien, nunca `ok`), pero el CLI
  devuelve **código de salida 0**. El README recomienda "stop on exit status 1", así que un pipeline con esa guarda aceptaría
  MGCNSS con 100 % de fuga. Arreglo propuesto: un código de salida distinto de 0 cuando el check de leakage no corre, o un flag
  explícito `--allow-unchecked`.
- **E-4 (media).** El umbral de 0.10 en la distancia de variación total entre histogramas de grado no considera el tamaño
  de muestra. Con un protocolo limpio y negativos emparejados, `negative_matching` avisa en 40/40, 35/40, 20/40, 3/40 y 0/40
  semillas con 10, 30, 100, 300 y 1,200 positivos de prueba. Con 0 positivos falla con un error poco claro de sklearn; con 1,
  devuelve un piso de 1.0000 como `info`. Esto **choca con "with no false alarms" del Abstract**, que solo vale para nuestras 80
  auditorías con conjuntos de prueba grandes. Arreglo: umbral dependiente de n (o prueba con nulo por remuestreo) y un mínimo
  de positivos.
- **E-6 (baja–media).** `dead_candidates` avisa en meahne (92.4 % de columnas muertas) y couplemda (55.7 %) incluso con
  negativos emparejados, donde solo 6 % y 5 % de los negativos caen en columnas muertas; el mensaje ("a scorer that ranks by
  degree separates these negatives for free") es falso ahí. Debería mirar dónde caen los negativos de evaluación, no solo la
  fracción de columnas.
- **E-1 (baja).** El README dice que cada ejemplo dispara "its own check and no other"; `dead_columns` dispara tres (su propio
  test lo admite). Corregir el README.
- **E-3 (baja–media).** Los folds de MGCNSS tienen positivos en base 1 y negativos en base 0 dentro del mismo archivo;
  `--index-base` es único. Base 0 falla con error; base 1 pasa en silencio y desplaza los negativos una columna. Documentarlo o
  admitir bases separadas.
- **E-5 (alta por la regla de la guía, magnitud chica).** La fuga por *features* derivadas de etiquetas de prueba (p. ej.
  grado calculado sobre toda la matriz) sale `ok`. Está declarada en la nota de alcance que se imprime en cada reporte; su
  demostración es sintética (+0.018 AUROC). No requiere cambio, pero hay que mantenerlo en Limitaciones.
- **Umbral de margen.** `margin_warn = 0.05` cae justo donde están los modelos honestos: su GCN corregida queda a 0.048–0.068
  del piso, y digamn recibe `warn` por 0.002.

### Discrepancia numérica: nuestro piso corregido está ~0.01–0.02 arriba del suyo

La guía acepta |Δ| ≤ 0.015 o |z| ≤ 2. Adamic–Adar en (retenidas, emparejados), nosotros contra él (media ± DE de 5 particiones):
canonical5430 0.5683 vs 0.5501 ± 0.0065 (Δ 0.018); digamn 0.5580 vs 0.5468 (0.011); couplemda 0.5789 vs 0.5596 (0.019);
meahne 0.5648 vs 0.5533 (0.012); cksnp_gnn 0.5591 vs 0.5478 (0.011). Dos grafos rebasan el |Δ|, y el sesgo va en la misma
dirección en los cinco, así que no es solo ruido. Causas candidatas, sin probar:
1. Nuestro piso es **una sola partición** (semilla 42, `results/comparison/hmdd_survey_topology_baseline_*.json`, 543 positivos
   en canonical5430); el suyo es la media de 5. Con DE ≈ 0.0065, 0.018 son ~2.8 DE.
2. Los **contenedores de grado** se definen distinto. Nosotros (`training/splits.py::degree_bins`) los ponemos log-lineales de
   0 al máximo y probamos 16 candidatos; él de mínimo a máximo con 50 intentos (`trackA.py::make_bins`). Él mismo señala la
   ambigüedad en H5.

Un piso más alto nos perjudica (achica nuestro margen), así que no infla ningún resultado nuestro. **Pendiente:** recalcular
nuestro piso con 5 particiones y, si el sesgo persiste, correr su muestreador contra el nuestro en la misma partición.

### Otros hallazgos, menores

- **H4.** La cifra corregida depende del número de épocas, que la guía no fija: con 300 épocas su corregido fue 0.578–0.624
  y la mejor época caía en el tope.
- **H5.** Ambigüedades de la pista A: `gene_degree` en grafos no bipartitos (OGB), límites de los 8 contenedores, y si
  "uniforme" incluye columnas muertas.

### Plan, en orden

(a) ~~Verificar ModulePred contra el PDF y reescribir C4 en `main.tex:373–378`~~ **hecho el mismo día**, ver abajo. (b) Adjudicar D1, D3 y D4 contra las fuentes y
corregir los conteos. (c) Acotar "untrained control" en Abstract, highlights y cuerpo. (d) Arreglar `protocheck` (E-2, E-4,
E-6, README) y matizar "no false alarms". (e) Recalcular el piso con 5 particiones en la DGX. Decidir aparte si se le manda el
grafo propio al auditor para cerrar C1 en 6/6 y C2.

### (a) hecha: ModulePred verificado y C4 reescrita

**Verificación contra la fuente primaria.** PMC bloquea la descarga directa de la imagen y Springer devuelve AccessDenied,
pero el paquete de archivos de Europe PMC (`webservices/rest/PMC11549817/supplementaryFiles`) trae
`12859_2024_5841_Fig2_HTML.jpg`. La leyenda del panel D dice, en AUROC %: DADA 65.64, RWR 68.16, **RWRH 69.76**, Dgn2vec
77.09, HerGePred 75.20, **ModulePred 83.43**. El texto (XML de E-utilities) repite dos de ellos ("from 0.752 to 0.834; Fig. 2D").
Las referencias del XML confirman el error de cita que vio el auditor: [26] DADA (Erten et al. 2011) y [27] RWR (un libro
sobre PageRank) son correctas en espíritu, pero **[28] RWRH es Cao et al., AAAI 2015**, sobre resumen de documentos con redes
recursivas. La cifra del auditor era correcta: margen de **13.7 puntos** sobre RWRH (15.3 sobre RWR).

**Lo que cambió:**
- `main.tex` (Encuesta, ~l. 373): "none remarks on how narrow its margin…" pasa a "none states its margin over that
  comparator". Se conserva el rango 1.7–7.4 para los cinco papers que imprimen sus cifras en texto o tabla, y se añade
  ModulePred: "0.834 against 0.698 for RWRH, the best of its three untrained comparators, or 13.7 points on a gene-disease
  ranking task. A narrow margin is common but not universal." Un comentario `%% STAGE` documenta por qué y prohíbe volver a
  "few points/narrow" como afirmación general.
- `tables/table3_literature_survey.tex`: el comparador de ModulePred pasa de "RWR" a "RWR, RWRH".
- `references.bib`: nueva entrada `li2010rwrh` (Li y Patra, Bioinformatics 2010;26(9):1219–1224,
  doi 10.1093/bioinformatics/btq108), verificada en Crossref, porque la cita del propio ModulePred para RWRH es errónea.
- `results/literature_survey.tsv` y `literature_survey_d4_reaudit.tsv`: margen de ModulePred 0.1367 (antes en blanco), con
  la evidencia anexada. Solo cambió esa fila.
- El manuscrito compila sin citas indefinidas.

**Qué no cambió y por qué.** La frase de la Discusión (l. ~733, "A headline within a few points of the floor is hard to read")
y el highlight 3 (4.7 puntos) hablan del **piso que medimos nosotros** sobre los datos de siete papers, no de los márgenes que
reportan los papers, así que siguen en pie. Por la regla de la guía, C4 queda **refutada en su condición de margen** y
**reproducida en su dirección** (la mayoría no reporta baseline sin aprendizaje); el texto nuevo ya no afirma la condición
refutada.

### (b) hecha: las celdas de la encuesta en disputa, adjudicadas contra la fuente

Se bajó el texto completo de los 13 papers en disputa por E-utilities (`efetch db=pmc`, XML) y, donde hizo falta, las figuras
desde el paquete de Europe PMC. Cada celda se resolvió con el codebook ciego y una cita textual, y quedó registrada como fila
nueva en `results/literature_survey_adjudication.tsv` (15 filas, columna `upheld` = `ours` o `auditor`).

**Dos celdas nuestras cambian (el auditor tenía razón):**
- **SaeGraphDTI, D3: `all_unlabeled` → `not_described`.** Nuestra cita ("the rest as negative examples") la contradice la
  Tabla 1 del propio paper: E 2,920/2,920, GPCR 3,098/3,099, IC 1,475/1,475, conjuntos balanceados heredados de Bian et al.
  Así que "el resto" no puede ser el régimen evaluado, y el paper no dice cómo se eligieron los negativos.
- **DTI-MHAPR, D4: `unclear` → `no`.** FSI se nombra en el texto como comparado, pero no está en las Tablas 2–3, que solo
  traen siete modelos entrenados. D4 cuenta lo que hay en una tabla o figura, y `unclear` es para comparadores que no se pueden
  identificar.

**Se sostienen las nuestras, con la cita ahora registrada:**
- **D4, CKSNP-GNN y Orro (`yes`):** los comparadores sin entrenar están en sus tablas (PBMDA 91.72 y LLCMDA 91.90; TCRWMDA
  92.09, WBSMDA 81.85 e ICFMDA 90.23). El `unclear` del auditor vino de no haber recuperado las tablas.
- **D4, HGDTI (`no`):** "six predictive models" incluye al propio HGDTI; la Fig. 5 muestra exactamente los cinco comparadores
  nombrados, todos entrenados.
- **D1, GONNMDA, DGNMDA, HiGLDP y SaeGraphDTI (`yes`):** el "dataset" que se divide en folds está definido como pares
  positivos y negativos. En GONNMDA es limítrofe porque la unidad se define en otra sección (3.1) que la partición (2.1).
- **D2, SaeGraphDTI (`yes`):** cita explícita de que la red se construye con un subconjunto B < A "porque incluir todos los
  pares inflaría el rendimiento". **D2, MGCNSS (`no`):** se sostiene la adjudicación del 2026-09-06 (M = [IM A; Aᵀ ID] con
  la A completa); la pista E del propio auditor midió 1,086/1,086 positivos de prueba en el grafo.
- **D3, NIMGSA, HMCDA, HybridGNN y MEAHNE:** se mantienen como negativos de pares no anotados. En NIMGSA y HMCDA es
  **diferencia de lectura**: el paper describe solo un régimen (la pérdida sobre toda Y; el muestreo 5:1 de entrenamiento) y
  nosotros leemos que la regla 1 del codebook ("clasificar el régimen evaluado") solo aplica cuando se describen dos. El auditor
  exige que el régimen de evaluación esté dicho. En HybridGNN la uniformidad viene del comportamiento documentado de
  `RandomLinkSplit`, no de la prosa (limítrofe).

**Tolerancia de la guía (≤2 papers por dimensión), después de adjudicar:**
- D2 y D4 quedan dentro.
- D1 sigue en 4, pero son papers donde la unidad está dicha en otra sección.
- D3 sigue en 4 (NIMGSA, HMCDA, HybridGNN y MEAHNE), por la diferencia de lectura de la regla 1. Si se adoptara la lectura
  estricta del auditor, nuestro conteo bajaría de 16 a 14.

Lo dejamos documentado en vez de forzar la coincidencia.

**Cambios en el manuscrito:**
- Introducción (l. ~247) y encuesta (l. ~373, ~394): "14 report no model-free baseline" → 15; "17 draw their negatives from
  unlabeled pairs" → 16; "two papers never say" → three.
- Párrafo "Getting the split right…": "All seven papers that strip held-out edges still draw their negatives from unlabeled
  pairs" → seis de siete, y SaeGraphDTI no dice cómo. "Cuatro de los siete sin baseline" no cambia.
- Tabla 3: la celda de SaeGraphDTI pasa a "not described (balanced sets inherited from prior work)".
- `literature_survey.tsv` (SaeGraphDTI D3, DTI-MHAPR D4) y `literature_survey_d4_reaudit.tsv` (DTI-MHAPR D4).
- Comentario `%% STAGE` en `main.tex`.
- Compila limpio.

Los demás conteos (D2: 7 yes / 1 no / 11 unclear de 19; seis con baseline) no cambian.

### (c) hecha: el "control sin entrenar" no era un control

Al revisar el código para acotar la frase apareció algo más grave que lo que señaló el auditor. La fila "Untrained (control)"
de la Tabla S1 y la Fig. 2 es `models/baselines.py::RandomBaseline`, que **devuelve `torch.randn` por cada par y nunca lee
el grafo ni las features**. No es una red con pesos aleatorios, aunque el manuscrito la llamaba "untrained random-weight
control". Su AUROC es 0.5 bajo cualquier protocolo por construcción, así que "does not move" era una tautología: no podía
moverse y no prueba nada sobre el protocolo. El comentario `%% STAGE` del highlight 4 incluso decía que era "lo que muestra
que la inflación es un artefacto del protocolo", lo cual era falso.

La evidencia real de "el efecto sigue al protocolo, no al modelo" es el **MLP sin grafo**, que también infla (+0.24). El
auditor muestra además (H2, pista C) que una GCN de verdad sin entrenar **sí** se mueve (0.83→0.53), porque la propagación
filtra el grado: la inflación no necesita aprendizaje.

**Cambios:**
- `main.tex`: Abstract (Methods y Results), highlight 4, contribuciones, Modelos, Resultados (§ arquitecturas), caption de
  la Fig. 2, Discusión y Conclusión. "an untrained control does not move" pasa a "a graph-free MLP included", y la fila se
  describe como "random-score reference that ignores its input and marks chance level". En Resultados se dice explícitamente
  que "does not test the protocol". El highlight quedó en 82 caracteres.
- Tablas: `tableS1` (la etiqueta pasa a "Random scores (reference)"), `table_experiments` y `table_results_summary` (fila E6).
- Figuras: etiqueta cambiada en `analysis/make_manuscript_figures.py` y `make_manuscript_tables.py`. Se regeneraron
  **solo** la Fig. 2 y la Fig. 3 (llamando a sus funciones, no a `main()`), y la anotación "no change" pasó a "chance level by
  construction". La Tabla S1 se editó a mano porque su generador tiene un caption viejo que pisaría el recortado.
- `goal.md` (l. ~445) corregido. Comentario `%% STAGE` nuevo que prohíbe reintroducir el control como evidencia.
- Compila limpio.

**Sin tocar:** `presentation/beamer_ms_project/` (01_context l. 28; 05_estado_actual l. 171, 187, 348) repite la afirmación.
Hay que corregir las láminas antes de volver a presentarlas.

**Abierto:** si se quiere un control de verdad, hay que correr el HGT (o la GCN) con pesos aleatorios congelados en las
cuatro celdas en la DGX. Por lo que midió el auditor, lo esperable es que **se mueva** por el grado, lo que apoyaría el paper
(la inflación aparece sin aprendizaje) pero cambiaría la narrativa de esa sección.

### El control de verdad, corrido: no se mueve en nuestro grafo (y la predicción de arriba falló)

`run_baselines.py` ganó dos filas opt-in, `hgt_untrained_s<k>` y `homo_gcn_untrained_s<k>`: las mismas arquitecturas en
su inicialización aleatoria, sin entrenar, evaluadas por el mismo evaluador sobre la misma partición (semilla 42), con cinco
semillas de inicialización (0–4). Se activan con `--only`, que además pone un sufijo a la tabla para no pisar la del grid
(`f8ff47c`). Jobs **561–564** en `dgxa100jal`, una celda por job, unos 25 s cada uno. Resultados en
`results/comparison/comparison_table_checkpoints_v3fixed_baselines_<celda>__only-hgt_untrained-homo_gcn_untrained.{tsv,json}`
(`29f57ce`).

Un primer envío (jobs 557–560) solo corrió `hgt_untrained_s0`, porque `sbatch --export=A=..,B=..` parte en las comas y
`RUN_ARGS` las lleva. Se borraron esas salidas y se relanzó pasando las variables por el entorno con `--export=ALL`; el
launcher documenta ahora esa forma (`5e2bb57`).

AUROC, media ± DE de 5 semillas de inicialización, con la convención de celdas de la Tabla S1:

| Arquitectura sin entrenar | Seen+uniform | Seen+matched | Held+uniform | Held+matched | Inflación |
|---|---|---|---|---|---|
| HGT | 0.4947 ± 0.0150 | 0.5003 ± 0.0015 | 0.4950 ± 0.0156 | 0.4985 ± 0.0036 | −0.0038 ± 0.0128 |
| GCN homogénea | 0.4939 ± 0.0272 | 0.4980 ± 0.0039 | 0.5009 ± 0.0277 | 0.4995 ± 0.0038 | −0.0057 ± 0.0244 |

Las mismas arquitecturas entrenadas inflan +0.29 a +0.31. **Sin entrenar se quedan en el azar en las cuatro celdas.** La
dispersión es mayor con negativos uniformes (±0.015–0.027; la GCN con semilla 0 llega a 0.53), que es donde el grado podría
colarse por casualidad, pero la media no se mueve.

**Lectura.** La predicción que escribí arriba ("lo esperable es que se mueva") **falló**. La GCN sin entrenar del auditor
(embeddings por nodo, A+I normalizada, decodificador de producto punto, sobre matrices bipartitas miRNA–enfermedad) sí
cosechaba el grado. Las nuestras, en nuestro grafo (centrado en células, con features de expresión y vecindarios muestreados
desde las células), no. Así que en nuestro grafo **la afirmación "un control sin entrenar no se mueve" es cierta con un
control de verdad**, pero depende de la arquitectura y no se generaliza a "las redes sin entrenar no inflan". El
`RandomBaseline` sigue sin probar nada y no debe volver a citarse como control.

**Decisión (mismo día): alternativa mínima.** Las dos filas entran **solo** en la Tabla S1 (separadas por una línea, con la
media de 5 inicializaciones y el caption explicando el diseño) y en una frase de Resultados (§ arquitecturas), con la
salvedad de que depende de la arquitectura. Abstract, highlights, contribuciones, Discusión y Conclusión siguen apoyándose
en el MLP sin grafo. Razón: el MLP ya sostiene el argumento, y no sabemos por qué nuestras redes sin entrenar no captan el
grado mientras la GCN bipartita del auditor sí. No conviene poner en el resumen algo cuyo mecanismo no entendemos. Un
`%% STAGE` en `main.tex` lo deja dicho. La Fig. 2 no cambia. Si un revisor lo pide, el experimento que lo contestaría es
correr la GCN del auditor sobre nuestro grafo, o la nuestra sobre `canonical5430`.

### (d) hecha: los hallazgos del auditor sobre `protocheck`, arreglados y revalidados

Código en `f091c10`; validación en `b621390`.

- **E-2 (código de salida).** Si no se pasan `encoder_edges`, la fuga queda `unchecked` y la CLI ahora sale con **3**, no
  con 0, salvo con `--allow-unchecked`. Así un pipeline que se detiene con cualquier código distinto de 0 ya no acepta
  MGCNSS. Códigos: 0 limpio, 1 falla, 2 uso, 3 fuga sin revisar.
- **E-4 (falsas alarmas con pocos positivos).** Cada distancia TV entre histogramas de grado se compara además con el
  percentil 95 de su **nulo por remuestreo**: TV entre dos histogramas multinomiales del mismo perfil combinado, con los
  mismos n, 500 sorteos. Avisa solo si supera **el umbral fijo y también el nulo**; si supera solo el umbral, queda como nota
  `info` con ambos números. Con menos de 30 positivos de prueba, `model_free_baseline` avisa que el piso no se puede leer, y
  un conjunto vacío de positivos o de negativos da un `ValueError` claro en vez del error de sklearn.
  Costo: con muestras chicas el check pierde potencia para detectar un desajuste real. Es la contraparte honesta de no
  disparar por ruido.
- **E-6 (columnas muertas).** Con `eval_neg`, `dead_candidates` juzga **dónde caen esos negativos**: si caen en columnas
  muertas, `warn`; si la matriz tiene muchas columnas muertas pero los negativos las evitan, `info` con los dos números. Sin
  `eval_neg` sigue avisando por la fracción de columnas.
- **E-3 (bases mixtas).** `--neg-index-base` (y `load_labeled_pairs(..., neg_index_base=)`) para los archivos
  (fila, col, etiqueta) como los de MGCNSS.
- **E-1 (README).** Ya no dice que cada ejemplo dispara solo su check; explica por qué `dead_columns` dispara tres. El README
  documenta además el código 3, el nulo y el mínimo de 30.
- **E-5** (fuga por features) no se toca: está declarada en el alcance y sigue en Limitaciones.
- **Tests:** 7 nuevos, uno por arreglo. Entre ellos, el caso de pocos positivos del auditor: grafo 300×250, negativos
  emparejados, 20 semillas con 10, 30 y 100 positivos de prueba, que debe dar ≤2 avisos de 20. Los 24 pasan, en el laptop
  y en la DGX.

**Validación de las 80 auditorías, relanzada (job 565).** `edge_leakage` y `negative_matching` siguen en 40/40 detectadas
y 0 falsas alarmas; ogbl-ddi 2/2; paridad 7.35e-10; cruces del piso iguales (Welch |z| ≤ 1.69). **El único cambio** son 16
celdas de `dead_candidates` que pasan de `warn` a `info`: las celdas con negativos emparejados de MEAHNE y CoupleMDA.
Las uniformes siguen en `warn`. Es exactamente el efecto buscado en E-6.

**Manuscrito:** el párrafo de `protocheck` describe el nulo, el mínimo de 30 y el código de salida. El de validación añade
que una prueba de estrés independiente no encontró ningún conjunto con fuga reportado como limpio (dados los
`encoder_edges`), y que las falsas alarmas con pocos positivos se corrigieron antes de revalidar, sin cambios en los
conteos. El Abstract ("no false alarms") sigue siendo cierto para la validación y no se tocó.

### (e) hecha: por qué nuestro piso corregido estaba ~0.01 arriba del del auditor

**Paso 1, promediar particiones (job 566, `4ea3507`).** `eval_hmdd_survey_topology_baseline.py` ganó `--seed`, y
`training/slurm_survey_floor_seeds.sh` corre los 5 grafos × 2 regímenes × semillas 42, 7, 123, 2024 (las del grid
entrenado). La semilla 42 reproduce **exactamente** los artefactos publicados. Mejor heurística, media de 4 particiones,
contra el auditor (mejor de los mismos 4 heurísticos, 5 particiones):

| Grafo | Corregido: publicado (s42) | Nuestro, 4 particiones | Auditor | Δ | Welch z |
|---|---|---|---|---|---|
| canonical5430 | 0.5683 | 0.5572 ± 0.0074 | 0.5501 ± 0.0065 | +0.007 | +1.5 |
| cksnp_gnn | 0.5591 | 0.5545 ± 0.0032 | 0.5478 ± 0.0036 | +0.007 | +3.0 |
| digamn | 0.5580 | 0.5582 ± 0.0031 | 0.5472 ± 0.0064 | +0.011 | +3.4 |
| meahne | 0.5648 | 0.5640 ± 0.0013 | 0.5533 ± 0.0040 | +0.011 | +5.6 |
| couplemda | 0.5789 | 0.5760 ± 0.0030 | 0.5596 ± 0.0032 | +0.017 | +8.0 |

En la celda convencional coincidimos (|Δ| ≤ 0.007). Promediar particiones solo explicó canonical5430, que con una sola
partición había caído alto por azar (+0.011 sobre su media). En los otros cuatro el sesgo es sistemático.

**Paso 2, aislar el muestreador (`analysis/compare_matched_samplers.py`, job 568, `92bc6c6`).** Mismas 5 particiones por
grafo, variando una cosa a la vez:
- **Contenedores:** los nuestros (de 0 al máximo) y los del auditor (del mínimo al máximo, `np.digitize`) dan **resultados
  idénticos**. No era eso.
- **Intentos por positivo antes de caer a un negativo uniforme:** **esa es la causa.** Con 16 intentos (el default de
  `training/splits.py::sample_degree_matched_negatives`) el fallback es 3.1–6.2 %; con 50 baja a 1.8–5.2 %, y con 1000 ya
  no baja más (el resto son contenedores realmente agotados para miRNAs muy conectados). Ese 1.2–1.6 % extra de negativos
  uniformes, fáciles de separar, sube el piso **0.008–0.011**. Con 50 intentos nuestro piso coincide con el del auditor:
  0.5497 vs 0.5501, 0.5470 vs 0.5478, 0.5462 vs 0.5472, 0.5528 vs 0.5533. En CoupleMDA queda 0.5695 vs 0.5596, +0.010,
  dentro de la tolerancia.

**Qué implica.** El mismo muestreador con 16 intentos se usó para **todas** las celdas emparejadas del paper: los pisos y
también los AUROC corregidos de los modelos entrenados (0.618–0.641 y el 0.6276 del titular). Así que los números
corregidos absolutos están levemente inflados, porque ~1.5 % de sus negativos son uniformes. Eso va **en la dirección
conservadora**: la caída real entre protocolos sería algo mayor, no menor. Los márgenes modelo-sobre-piso usan el mismo
muestreador en los dos lados, así que se afectan menos. No cambia ninguna conclusión, pero los decimales absolutos no son
exactos.

**Decisión pendiente:** (i) documentarlo como sesgo conservador sin cambiar cifras, o (ii) subir el default a ≥50 intentos
y re-evaluar los checkpoints existentes. Re-evaluar es barato (solo inferencia); re-entrenar no haría falta, porque los
negativos de entrenamiento no cambian la evaluación de un checkpoint ya entrenado.

### Opción (ii) ejecutada: re-evaluación con 64 intentos

**Código** (`10e5d82`, `2c1eb24`). `LinkSampler` acepta `n_tries` (default 16, el publicado). `eval_heldout_grid.py`,
`train_survey_bipartite.py` y `eval_topology_baseline.py` aceptan `--eval-n-tries 16,64`: 16 se evalúa siempre con la clave
de siempre, para comprobar la reproducción, y cada valor extra agrega `degree_matched_ntries<N>`. Los negativos de
entrenamiento no cambian y las salidas llevan el sufijo `_evalntries`. `eval_hmdd_survey_topology_baseline.py` acepta
`--n-tries` (sufijo `_ntries<N>`). De paso se arregló `slurm_heldout_grid.sh`: hacía `cat` de un nombre fijo y habría fallado
en falso con `seen_grid_*` o con el sufijo nuevo.

**Jobs** (resultados en `df22096`):
- **569–576:** los 8 checkpoints de nuestro grafo (retenidas y transductivo, semillas 7, 123, 777, 2024) re-evaluados con 16,
  17 y 64 intentos. El 17 sirve para medir el ruido del submuestreo: en nuestro grafo la evaluación toma 256 positivos por
  batch con el mismo generador que los negativos, así que cambiar `n_tries` cambia también los positivos.
- **577:** piso de nuestro grafo con 16 y 64, y pisos de los 5 grafos externos con 64 (4 semillas × 2 regímenes).
- **578–617:** reentrenamiento del brazo emparejado del grid externo (40 corridas de ~14 s), evaluado con 16 y 64 sobre el
  mismo modelo. Comparación pareada; con 16 reproduce lo publicado con |Δ| ≤ 0.004.

**Nuestro grafo: sin efecto.** El fallback es **0 %** con 16, 17 y 64 intentos (los contenedores de genes son grandes y no
se agotan). El piso da 0.5912 idéntico con 16 y con 64. La re-evaluación retenida da 0.6236 ± 0.0097 (16), 0.6229 ± 0.0118
(17) y 0.6258 ± 0.0090 (64), contra 0.6276 ± 0.0070 publicado. Las diferencias son ruido del submuestreo (la propia condición
16 se mueve hasta ±0.01 respecto de lo publicado) y no hay sesgo que corregir. **0.6276 y 0.5912 se quedan.**

**Grafos externos, media de 4 semillas** (celda corregida = retenidas + emparejados):

| Grafo | Entrenado 16 | Entrenado 64 | Piso 16 | Piso 64 | Margen 16 | Margen 64 |
|---|---|---|---|---|---|---|
| canonical5430 | 0.6187 | 0.6240 | 0.5572 | 0.5487 | +0.062 | +0.075 |
| cksnp_gnn | 0.6228 | 0.6170 | 0.5545 | 0.5430 | +0.068 | +0.074 |
| digamn | 0.6406 | 0.6325 | 0.5582 | 0.5473 | +0.082 | +0.085 |
| meahne | 0.6267 | 0.6237 | 0.5640 | 0.5524 | +0.063 | +0.071 |
| couplemda | 0.6218 | 0.6199 | 0.5760 | 0.5697 | +0.046 | +0.050 |

- Los pisos bajan de forma consistente, −0.006 a −0.012, en las dos celdas emparejadas.
- Los AUROC entrenados se mueven poco y en ambas direcciones (−0.008 a +0.005).
- La banda corregida pasa de 0.618–0.641 a **0.617–0.633**, y los márgenes **crecen** +0.003 a +0.014.

El modelo entrenado no aprovechaba tanto los negativos uniformes de relleno como las heurísticas de grado. **Ninguna
conclusión cambia**; el sesgo iba en contra de nuestros márgenes, no a favor.

**Pendiente:** decidir si el manuscrito pasa a estas cifras (4 semillas para el piso, 64 intentos) o se queda con las
publicadas más una nota.

### Pruebas de la política de fallback: el residuo pesaba más que los intentos

Pregunta del autor: ¿estamos seguros de los valores nuevos de la Tabla 7? Con 64 o 1000 intentos queda un 2–5 % de positivos
cuyo contenedor está **agotado**: su miRNA ya está ligado a todas las columnas del contenedor. Esos positivos siguen
recibiendo un negativo uniforme.

**Prueba 1 (`analysis/test_fallback_policy.py`, job 618, numpy, 5 particiones).** Tres políticas sobre las mismas
particiones: la publicada (16 intentos y luego uniforme), la **exacta** (enumera los candidatos válidos del contenedor; si
está agotado, uniforme) y la **exacta con fallback al contenedor vecino** más cercano (nunca uniforme).
- La exacta coincide con 50 o 1000 intentos.
- **El fallback al vecino baja el piso otros 0.011–0.037**, a ~0.526–0.536 en los cinco grafos. La TV entre perfiles de grado
  casi no cambia (0.033 → 0.031): los negativos del vecino siguen emparejados, pero dejan de ser columnas de grado bajo o
  muertas que cualquier positivo supera.
- **El +0.010 de CoupleMDA contra el auditor queda explicado:** él no usa la partición del paper, sino una aleatoria del 10 %
  sobre la matriz completa (su `loaders.py::load_couple` junta train y test). Con partición aleatoria, nuestro piso exacto da
  0.5584 contra su 0.5596, y el fallback 3.8 % contra su ~4 %.

**Prueba 2 (jobs 619–659, `09c3dc0`).** Se implementó `training/splits.py::sample_degree_matched_negatives_exact` (con
`neighbour=True/False`). Los 40 modelos del brazo emparejado se reentrenaron y evaluaron con las tres
políticas, y los pisos se recalcularon con las dos exactas (4 semillas × 2 regímenes). Con 16 intentos se reproduce lo
publicado con |Δ| ≤ 0.003.

Celda corregida (retenidas + emparejados), media de 4 semillas:

| Grafo | Entrenado publicado | Entrenado exacta+vecino | Piso publicado (s42) | Piso 16, 4 sem. | Piso exacta+vecino | Margen 16 | Margen exacta+vecino |
|---|---|---|---|---|---|---|---|
| canonical5430 | 0.6181 | 0.6118 ± 0.014 | 0.5683 | 0.5572 | 0.5414 | +0.061 | +0.070 |
| cksnp_gnn | 0.6221 | 0.6170 ± 0.007 | 0.5591 | 0.5545 | 0.5238 | +0.067 | +0.093 |
| digamn | 0.6408 | 0.6335 ± 0.011 | 0.5580 | 0.5582 | 0.5269 | +0.083 | +0.107 |
| meahne | 0.6266 | 0.6124 ± 0.015 | 0.5648 | 0.5640 | 0.5252 | +0.063 | +0.087 |
| couplemda | 0.6222 | 0.6157 ± 0.007 | 0.5789 | 0.5760 | 0.5300 | +0.046 | +0.086 |

En la celda "vistas + emparejados", el entrenado baja ~0.005 y el piso 0.016–0.047.

**Lectura:**
- Los **AUROC entrenados son robustos**: bajan 0.002–0.014. La banda corregida de los externos pasa de 0.618–0.641 a
  **0.612–0.634**.
- Los **pisos corregidos estaban inflados** 0.016–0.046 por ese 2–5 % de negativos uniformes. Con un emparejamiento sin
  fallback uniforme quedan en **0.524–0.541**, no en "~0.55–0.58".
- Los **márgenes crecen**: +0.046–0.083 → **+0.070–0.107**.
- **Nuestro grafo no cambia** (fallback 0 %): 0.6276 y 0.5912, margen +0.036. Con esto, la anomalía de la Tabla 7 (nuestro
  margen se cierra mientras los externos se abren) se vuelve **más marcada**.

**Ninguna conclusión del paper cambia.** Lo que cambia es el nivel del piso corregido en los grafos externos y, por lo
tanto, los números derivados de él: Tabla 7, Tabla 6 o grid de protocolo, la frase "~0.55–0.58" y el reparto
"negative sampling carried 0.29–0.41 of the heuristics' loss".

---

## 2026-10-27 → 10-28 — MGCNSS en sus cinco folds, y cuánto del efecto de negative sampling es ruido de etiquetas

**MGCNSS (27-oct).** Su AUROC de 0.9874 es una media de 5-fold CV, pero el piso model-free se había medido en un solo fold
(`test7_1`). El repo trae los otros cuatro (el fold 75 está vacío); con los cinco (SLURM 498–505) la mejor heurística da
0.9169 ± 0.0072 held-out y 0.9619 ± 0.0026 seen. Las medias apenas se mueven (−0.047 por paper, −0.039 por grafo). En
Related Work se dice cómo infla el propio protocolo de MGCNSS su número (su ablación pasa de 0.9874 a 0.9437; el código deja
las asociaciones de test en el grafo propagado y elige la época por AUROC de test). `protocheck` sobre sus archivos falla
leakage en los cinco folds (1,086/1,086 positivos held-out en la entrada). `e9c4f9f`…`3c0843d`

**Ruido de etiquetas (28-oct).** La objeción: los negativos degree-matched caen en columnas populares, justo donde se
concentran las asociaciones aún no registradas, así que parte de la caída que atribuimos a negative sampling podría ser ruido
de etiquetas. **Solo se puede medir en un grafo**: la matriz canónica de HMDD (495 × 383; MGCNSS, NIMGSA, HLGNN-MDA) sale de
HMDD v2.0 y tiene una versión posterior (v3.2) con la que cruzar nombres. En nuestro grafo las etiquetas son predicciones de
miRDB y no hay contra qué cruzar. `analysis/hmdd_hidden_positives.py`:
- Los 5,425 positivos de la matriz reaparecen en v2.0 (valida el mapeo índice → nombre). v3.2 empareja los 495 miRNAs pero
  solo 201 de 380 enfermedades (v3 renombró muchas); en esas, recupera el 99.5% de los positivos de la matriz.
- La celda canónica del grid de protocolo se regenera exacta; 21 seeds.
- v3.2 registra como asociación el **23%** de los negativos degree-matched frente al **10%** de los uniformes. Quitándolos,
  la caída uniforme → degree-matched de las heurísticas pasa de **0.295 a 0.248**: lo conocido hoy explica **~1/6**.
- Es cota inferior y **no hay cota superior útil**: los positivos ocultos que v3.2 sí registra puntúan *por encima* de los
  positivos held-out, así que una cota analítica que suponga empate no es conservadora.

En el paper: limitación (vii), una frase en Resultados y menciones de una línea en Abstract, Conclusión y la fila E2 de la
tabla resumen. El claim sobrevive: el ruido de etiquetas es una fracción, no la mayor parte. El JSON se generó en el DGX; antes
del commit se volvió a correr el script final y salió idéntico salvo el timestamp. HMDD v4.0 se descartó a propósito (ver el
docstring de `download_hmdd_versions.py`).

---

## 2026-10-26 (tarde) — Revisión de referencias: notas internas impresas y una cita a OGB que no decía lo citado

Segunda pasada sobre las 55 entradas de `references.bib` (detalle en `manuscript/jbi/CITATION_REVIEW.md`, Parte 3).
**El hallazgo grave no era de contenido sino de composición:** 52 de las 53 referencias impresas llevaban su `note` de
verificación interna ("verified via Crossref API…", "one of the seven papers in this study's pilot literature survey
(Table 2)", con un número de tabla viejo), porque `elsarticle-num.bst` imprime `note`. Se renombró todo a `annote`; el PDF
pasó de 39 a 35 páginas. Seis títulos perdían las mayúsculas (CoupleMDA, GONNMDA, …, Bellman-Ford): protegidos con llaves.

**Contenido:** `hu2020ogb` sostenía dos frases que el paper de OGB no dice ("OGB already reports such heuristics" en la
Discusión, "publishes heuristic baselines on its leaderboards" en la Tabla 1). El paper no menciona ninguna heurística; las
filas del leaderboard las subieron terceros en 2021. Se creó `ogb2026leaderboard` (URL, consultado 2026-10-26) para esas
frases y los puestos; los puestos no cambiaron (30º de 32, 14º de 27). Las otras 14 claves nuevas desde agosto se sostienen.

**Metadatos:** 38 coinciden con Crossref; se añadieron 7 DOIs verificados (MGCNSS, NIMGSA, HGDTI, NGCN, kmerPMTF, Toutanova,
Krichene) y el `eprint` de Kotnis (KBCOM'18 confirmado). Brière sigue como preprint (v3). DBLP no se pudo usar (pide
verificación anti-bot). Quedan en el bib sin citar `almusawi2023review` y `yun2021neognn`, que no se imprimen.

**Tabla para revisión humana:** `manuscript/jbi/references_review.csv` (56 filas, en el orden del PDF) con link, sección y
frase citante actuales, veredicto y columnas vacías para el revisor; se regenera con `build_references_review.py`. Se comprobó
que `CITATION_REVIEW.md` estaba desfasado: sus números de línea ya no sirven y 10 de sus frases citadas fueron reescritas
(los veredictos se sostienen contra el texto nuevo). Sigue abierto el detalle del test de permutación de Brière: el texto
completo no se pudo leer (bioRxiv 403 en agosto, 429 hoy).

**Primera frase de la Introducción.** Se leyeron completas las dos fuentes. Vidal 2011 respalda mapear interactomas y las redes
miRNA–diana de forma literal, pero no menciona fármacos; Barabási y Oltvai 2004 solo nombra microRNA y fármacos dirigidos como
direcciones futuras. **El autor decidió quitar Barabási 2004 y mantener la frase tal cual**, con "drug targets" sin fuente que lo
respalde (queda como `open_issue` en el CSV). Las referencias se renumeran: 53 impresas.

---

## 2026-10-26 — D3 cerrada: el error de etiquetas de GSE289530 se declara en Métodos

El autor decidió declararlo con una frase en Métodos (párrafo "Our graph", tras la de la etiqueta de enfermedad como
procedencia). Al revisarlo contra el código y `ms_specificity_audit.json` (job 5716), el error resultó **más amplio** que
"37 diabéticos archivados como controles": `infer_condition` (`preprocess_mirna.py:132`) devuelve `"Control"` por defecto y
`mirna_meta.tsv` guarda **las 166 muestras** como Control, incluidas las 51 de MS. Lo verdadero, según `Sample_description`,
es 78/51/37. La frase dice eso, no la versión de julio. No mueve ninguna cifra: `mirna_expr.tsv` no tiene lectores y los
nodos miRNA salen de miRDB (miRNAs con al menos una diana entre los 3,000 genes, `build_heterograph.py:151-154`), no de GEO.

Mismo commit (`1ab3710`, subido a `origin/feat/lp-audit`), fuera del paper:
- `README.md:31` decía que los nodos miRNA eran "hsa probes in GSE289530, filtered to miRDB" (2,578); es al revés y son
  2,460. Corregido, con las dos tablas de GEO y una nota "Known label error".
- Las 18 configs viejas (`config.yaml`, `v2*`, `v3`, `v4`, `mirtarbase*`, `ablation*`) aún describían GSE289530 como "CD14+
  monocytes, CD8+ T cells, neutrophils; MS vs HC"; se cambió a la descripción de las `v3fixed`. La cadena no entra en
  `config_fingerprint` ni en `_build_code_hash` (que solo hashea `build_heterograph.py`), así que ningún grafo en caché queda
  inválido. Comentario de aviso en la línea del default de `infer_condition`; el bug **no** se arregló (no hay lectores).

Con D3 cerrada, siguen abiertos: autores y afiliaciones, CRediT/funding/ética, URL/DOI y merge o tag de `feat/lp-audit`.

---

## 2026-10-12 — Verificación de la Tabla 9; 4.4, Discusión, Conclusión y Abstract alineados con las contribuciones

Sesión larga. Commits `bdf6d29`, `192bf21`, `127b42a`, `7d03d85`, `e0a202c`, `de0cfcc` y el de esta entrada, todos en
`feat/lp-audit`. Primero se contrastó la Tabla 9 (§4.2, E3/E4) con
`results/comparison/*.json`, `PROTOCOLO_Y_CIFRAS_VIGENTES.md`, `literature_survey_d4_reaudit.tsv`
y el leaderboard oficial de OGB (consultado hoy, 2026-10-12).

**Coincide:**
- Los siete model-free de los papers (`hmdd_survey_topology_baseline_*.json`): MGCNSS 0.9136,
  NIMGSA y HLGNN-MDA 0.8680, DiGAMN 0.8714, CoupleMDA 0.9406, MEAHNE 0.9848, CKSNP-GNN 0.8822.
- Nuestro grafo: 0.5912 (Adamic--Adar, pareado, `topology_baseline_v3fixed_test.json`) y 0.6276
  (`PROTOCOLO_Y_CIFRAS_VIGENTES.md`).
- Gaps y medias recalculados: por paper 0.9514 / 0.9041 / −0.0473; por grafo (promediando antes
  las tres matrices HMDD) 0.9515 / 0.9124 / −0.0390.
- OGB: 0.1861 (ddi) y 0.4933 (ppa) coinciden con nuestros JSON. Leaderboard: Adamic--Adar 30º de
  32 en ddi (HyperFusion 0.9972 primero); Resource Allocation 14º de 27 en ppa, con BUDDY 13º en
  0.4934.
- Comparadores sin entrenar citados en §4.2: 0.8960 (NIMGSA), 0.85648 (HLGNN-MDA), 91.90
  (CKSNP-GNN) en `literature_survey_d4_reaudit.tsv`; 0.8842 y 0.8924 salen de los JSON `_seen`.

**Pendiente / a decidir (RESUELTO al final de la sesión, ver más abajo):**
1. `PROTOCOLO_Y_CIFRAS_VIGENTES.md:92` avisa que la misma arquitectura da 0.6080 en otro cuadro y
   0.6276 en el vigente. Confirmar que la Tabla 9 usa el que corresponde (hoy usa 0.6276).
2. El caption dice "test edges held out and uniform negatives" pero no que, salvo MGCNSS, la
   partición del heurístico es una aproximación propia (90/10 o 80/20 aleatoria), no la del paper
   (HLGNN-MDA es 10-fold en el paper). Los `caveat` de los JSON ya lo dicen. Se propuso añadir una
   nota al caption; **no se hizo, falta decidir**.
3. **Sigue sin verificar:** cómo se aplican los heurísticos a OGB (grafo no bipartito) y si el
   sampler uniforme excluye aristas verdaderas.

**Después de la verificación (misma sesión).** Se quitó la tabla de la rejilla headline (era redundante con
la Figura 5) y las tablas posteriores se renumeraron: la rejilla model-free es ahora la **Tabla 10**, la de
heurísticos contra el modelo entrenado la **11**, cell typing la **12** y la checklist la **13**. Los
"Tabla 11 / Tabla 12" de la entrada del 2026-10-10 → 11 son los de entonces; hoy los comentarios pendientes del
autor sobre "la rejilla model-free" se refieren a la Tabla 10. §4.4 recortada; §4.5/E7 aclarada
(circularidad de la etiqueta, brecha contra el mejor control); Figura 6 con la leyenda fuera del gráfico.
`protocheck`: la checklist se queda en la Discusión, en la subsección 5.1 (`sec:standard`), con un párrafo de
validación (80 auditorías 40/40 y 40/40, paridad 7e-10 en ddi, piso a ≤0.011 AUROC, el criterio previo falló en
DiGAMN y CoupleMDA y se cambió a Welch). Cifras reverificadas contra `protocheck_validation*.json`. No se fusionó
con la Tabla 1 de precedentes (vive en Related Work). El AUPRC de la rejilla headline ya no aparece en el paper.

**Resto de la sesión.**
- **Discusión** reescrita alrededor de las cinco contribuciones: se quitó el párrafo de literatura que repetía Related
  Work, abre con el atajo y la inflación compuesta, un párrafo de generalidad (seis grafos, cuatro modelos, cell typing,
  pisos publicados), 5.1 estándar y `protocheck`, y 5.2 Limitaciones en seis frases. Se quitó "A related check" (cabeza
  de scoring ciega al tipo celular). Pasó de ~155 a ~45 líneas fuera de 5.1.
- **`protocheck`** presentado como herramienta que verifica el estándar sobre los datos del usuario, no sobre el modelo;
  dice que toma las aristas como vienen (puede dar un `ok` falso si `encoder_edges` no es lo que el código usa). README con
  "Using it in your own project" (cinco pasos). El notebook de Colab clonaba `feat/protocheck`, que ya no existe en
  `origin`; ahora usa `feat/lp-audit` y lleva el botón "Open in Colab". `protocheck/` y `notebooks/` **solo están en
  `feat/lp-audit`, no en `main`**.
- **Conclusión** corregida: cell typing es una tarea distinta (no "similar"), añade OGB y el margen de 3.6 puntos con el
  protocolo corregido. **Apéndice A** acortado y retitulado "Results for each architecture under the four protocol cells";
  se quitó el ablation sin miRNA (smoke test) de la tabla y de 3.4; corregido "Appendix Appendix A".
- **Abstract** (299 palabras): tres modelos entrenados más el control, cell typing con su margen de 32 puntos; highlight 4
  recortado a 85 caracteres.
- **AUPRC:** ya no aparece en ninguna parte del paper (se quitó de la frase de 3.3). Los valores siguen en
  `results/comparison/multiseed_auprc_test_v3fixed.json`. La Tabla 10 nunca lo tuvo; el comentario pendiente de la entrada
  anterior se refería a una versión vieja y queda cerrado.

**Cifras de 4.1 a 4.4 verificadas (misma sesión, tarde).** Contra `trained_grid_summary.json`,
`topology_baseline_*`, `graph_candidate_stats.json`, `density_sweep_*`, `multiseed_*_v3fixed.json`,
`celltype_baseline_*`: coinciden las Tablas 8, 10 y 11, el Apéndice A, E5 (relleno 0.859±0.014 → 0.982±0.006, 0.979 al
92.9 %; Spearman 0.70/p=0.12 y 0.77/p=0.07), las cifras de 4.4 y E7. Se corrigieron tres frases: el eje de negativos
es **0.29--0.41** (no "≈0.30"; también en el Abstract); en nuestro grafo los dos ejes no son "comparables" (model-free
0.210 contra 0.062) sino que suman 0.272 contra un total de 0.342; el relleno llega a 0.979 con 92.9 % de columnas
vacías, "cerca" del 92.4 % de MEAHNE. El "0.023 de ancho" de la banda sale de extremos redondeados (exacto 0.0224); se
dejó. **La divergencia de loss en los seis grafos** se verificó corriendo `analysis/compare_overfit_curves.py`: 6/6
con la firma. La historia de nuestro grafo se trajo del DGX
(`checkpoints_v3fixed_edgesplit/history.json`, 112 épocas, pico en la 87, semilla 42) y se guardó como
`results/comparison/history_own_graph.json`; que sea la del job 6214 se deduce por fecha (2026-08-28) y contenido, no
se encontró el log del job. `ssh dgxum` funciona hoy (nodo `dgxa100jal`; el proyecto está en
`/raid/home/umoya/scripts/microRNA_project`).

**Cierre de los casos abiertos (misma sesión, noche).**
- **Tabla 9:** los 0.6276 son correctos (titular de cuatro semillas, igual que la Tabla 8); los 0.6080 son del HGT de una GPU
  y solo valen para comparar arquitecturas (Apéndice A, que ya lo dice). El caption ahora dice en qué partición se puntúan los
  heurísticos (la del paper donde se publica: MGCNSS con sus negativos, los positivos de CoupleMDA; aleatoria con negativos
  uniformes en el resto) y que OGB usa sus negativos oficiales.
- **OGB y sampler (leídos `training/eval_ogb_topology_baseline.py`, `eval_topology_baseline.py` y los JSON):** en OGB los
  heurísticos son las formas de un salto sobre las aristas de entrenamiento simetrizadas, más Resource Allocation (quinto
  heurístico solo para OGB); compuerta de fuga en ejecución (0 solape válido/test con el grafo de entrenamiento); negativos
  pareados excluyen train+val+test y lazos propios (fallback 2.2 % ddi, 0 % ppa); reproducen el leaderboard a 4 decimales en
  las 5 entradas disponibles. El sampler uniforme bipartito excluye train+test con 32 intentos; devolver una arista verdadera
  exige que los 32 caigan en positivos (~densidad^32, despreciable). Se añadió una frase en 3.4 y "One-hop forms of the same
  heuristics" en E4.
- **Citas:** primera mención de cada paper/dataset citada por sección, y en las Tablas 5, 7, 8 y 10 (commit `ae4f1c9`). Quedan
  sin cita las heurísticas (Adamic--Adar, etc.), Katz y PageRank: faltan sus entradas en `references.bib`.
- `to_review.md` (comentarios de revisión del Abstract): atendidos el 3 y el 4; el 1 (encuesta de 21 contra auditoría de 7) y
  el 2 (definir model-free en el Abstract) siguen abiertos.

**Abstract realineado (misma sesión, final).** Se reescribió para seguir las cinco contribuciones y los experimentos
E1--E7 y para incluir la validación de `protocheck` (antes solo aparecía en la Conclusión): Objective de una oración,
Methods con los experimentos, Results en el orden C1, C2, C3, C4 y `protocheck`, Conclusion con estándar y verificación.
274 palabras de 300. "Model-free" se define en Methods ("parameter-free scores from graph topology alone"); la encuesta de
21 se nombra una vez, como origen de los siete papers auditados; "checks" pasó a "verifies"; el highlight 3 dice "7 of 21
papers' own data". Se quitó la oración de OGB (el 30º de 32 y el 14º de 27 quedan en 4.2 y en la Conclusión) y la cláusula
"to help correct how link prediction is evaluated" del Objective (la del 2026-09-09). Los comentarios `%%` viejos tras
`\end{abstract}`, que describían la redacción anterior, se sustituyeron por una nota corta con estas decisiones.
Con esto quedan cerrados los cuatro comentarios de `to_review.md`.

**Autores y afiliaciones (misma sesión, final).** `main.tex` tiene ahora cinco autores en este orden: Asareel Yañez Esparza
(CUCBA, Universidad de Guadalajara), Alejandro Zarate, Abraham Sánchez y Renato Arroyo (IIEG), y Ulises Moya Sánchez (IIEG y
TSJ Mario Molina, Zapopan), último autor y de correspondencia (commit `0800858`). Nombres tal como se dieron; Abraham Sánchez
confirmado por el autor. **Faltan más autores**: el autor de correspondencia dará nombres, orden y afiliaciones (hay un
`%% TODO` en `main.tex`); Moya Sánchez sigue de último salvo que diga otra cosa. También por confirmar: ciudad del IIEG
(hoy "TODO city" visible en el PDF), nombre completo de "TSJ Mario Molina", y acentos y apellidos completos de Zarate y
Arroyo. Las instituciones CUCBA e IIEG se expandieron de memoria del asistente, no de un documento del proyecto: revisar.
El apartado CRediT sigue en `TODO` hasta cerrar la lista de autores.

**Dos autoras más (2026-10-13).** Se añadieron Nancy Ruiz y Miriam Díaz (acento confirmado por el autor), ambas de TSJ Mario Molina
(aff3), antes del último autor; ahora son siete autores. Siguen sin confirmar su nombre completo y segundos apellidos, y
puede haber más autores (el `%% TODO` de `main.tex` pasó a "MAY"). El PDF compila (39 páginas).

También hecho: definición de Empty y Gini en 3.1 y caption de la Tabla 10 más corto; citas en 2.2 y 3.1 (commit `1fc162b`).

**Dónde nos quedamos.** El manuscrito está revisado de la 2 a la Conclusión, más Abstract y highlights. Siguen abiertos:
1. Decidir D2/D3 de `goal.md` (D2 quedó fuera al quitar "A related check"; D3, la
   etiqueta de los 37 diabéticos, no está en el paper).
2. Verificación de cifras: cerrada (4.1 a 4.4, Tabla 9, OGB y sampler).
   Citas de las heurísticas, Katz y PageRank: dadas de alta y verificadas (commit `6ef017f`).
3. Cierre del paquete: `pyproject.toml` para `protocheck` (lo prueba el autor antes; no hacerlo sin avisar), merge a `main` o
   etiqueta de versión, URL/DOI en Data availability, y los `[STAGE/TODO]`: **autores restantes (si hay más)**, ciudad del IIEG y nombre
   completo de TSJ Mario Molina, CRediT (roles por persona), funding, acknowledgements y ethics.
4. Nada pendiente del Abstract: "model-free" ya se define y la Conclusión dice "verifies" (ver arriba).

---

## 2026-10-10 → 11 — Pulido del manuscrito: secciones 2 a 4 revisadas, hasta 4.4

Sesión larga sobre `manuscript/jbi/main.tex`. Commits `0cfe262`…`84e81a1` (más el de cierre de
captions de 4.4 y de esta entrada), todos en `feat/lp-audit`.

### DÓNDE NOS QUEDAMOS

- **Revisadas y recortadas, sección por sección:** 2.2, 3.1 a 3.4, 4.1, 4.2, 4.3 y 4.4 (incluidos
  los captions de 4.4). La 3.5 (protocolo de la encuesta) se eliminó por completo.
- **Siguiente en la fila:** **4.5** (control de cell typing, E7), luego **Discusión**,
  **Conclusión**, y una pasada final de Abstract/highlights contra las cifras que quedaron.
- **El autor tiene comentarios pendientes de dar sobre la Tabla 11 y sobre el AUPRC.** Tabla 11 =
  la rejilla model-free (cuatro celdas por grafo, columnas Empty/Gini/Inflation), que ahora vive
  en 4.3. AUPRC aparece solo en la Tabla 12 (rejilla headline); el texto de Resultados habla solo
  de AUROC. **Retomar por ahí: pedirle los comentarios antes de tocar nada.**
- **Decisiones abiertas:** (1) dónde va la checklist del estándar mínimo (hoy en Discusión, con un
  comentario `%% PENDING` en `main.tex`): dejarla, fusionarla con la Tabla 1 de precedentes o
  quitarla; (2) fijar URL/DOI del repositorio en Data availability.
- **Sin verificar contra los resultados originales** (se tomaron del texto previo del paper): las
  cifras de la tabla "Results at a glance" y de 4.1 a 4.4; que E5 use las cinco matrices externas
  para el adelgazamiento; cómo se aplican los heurísticos a OGB (grafo no bipartito); si el
  sampler uniforme excluye aristas verdaderas.

### Qué se hizo hoy

**Terminología (volver aquí si reaparece la duda).** *Heurístico* = cada una de las cuatro reglas
(gene in-degree, preferential attachment, common neighbours, Adamic--Adar); *model-free baseline*
= el papel que cumplen; *model-free floor* = el AUROC del mejor de ellos en un grafo dado;
*margin* = AUROC del modelo menos ese piso. Se eliminó "no-learning" (quedan dos usos legítimos
en el control de cell typing), "cost" y casi todo "collapse" como nombre del fenómeno: ahora es
*inflation*. "Scorer" solo en la definición. La definición de baseline ya no dice "sin etiquetas
de entrenamiento" (era falso: los heurísticos usan las aristas de entrenamiento); los controles
de cell typing son *graph-free*, no model-free. "Dead" pasó a "empty" en todo el paper.

**"Seis arquitecturas" era falso.** La rejilla tiene seis filas, pero solo **cuatro modelos
entrenados** inflan (HGT, GCN, HGT sin co-expresión, MLP); el control sin entrenar no se mueve y
el smoke test sin miRNA no tiene cabeza de enlace.

**Estructura de Métodos y Resultados.** 3.1 Datasets (tabla de los ocho grafos, con citas);
3.2 Evaluation protocol (dos brazos, rejilla 2x2, tabla de qué difiere y la ecuación del negativo
pareado, con notación general (u,v)); 3.3 Experimental design (tabla de E1--E7); 3.4 Baselines
and models (definición corregida y tabla de los cuatro heurísticos). Resultados abre con una
tabla "Results at a glance" y cada subsección lleva su etiqueta E. Se descartó separar los
resultados por factor (held-out / negativos / model-free): los dos primeros son ejes de la misma
rejilla y el tercero es un método. Títulos de Resultados neutros y cortos.

**Hechos verificados al rehacer Datasets.** La matriz canónica de 5,430 asociaciones es **HMDD
v2.0** (no v3.2; corregido en `results/HMDD_TOPOLOGY_AUDIT.md`). Las células salen de una
consulta al **CZ CELLxGENE Census, release 2025-11-08** (job 5012, 2026-05-28; el script lo fija
en la línea 113), no de una "cohorte". GSE289530 es un accession de miRNA de GEO y no es la
fuente de las células. RWR se cita con Tong et al. 2006 por elección nuestra (la referencia de
ModulePred para RWR es un artículo sobre PageRank).

**Qué es cada sección de Resultados** (para no volver a confundirlas). 4.1 (E1, E2) cambia el
protocolo y deja el modelo fijo: nuestra arquitectura reentrenada en seis grafos. 4.2 (E3, E4)
no toca nada: lee los números ya publicados contra un piso model-free. 4.3 (E5) explica por qué
el piso es alto en algunos grafos: las columnas vacías (enfermedades sin ninguna asociación
conocida regalan negativos fáciles). 4.4 (E6) es el análisis sobre nuestro grafo: la
super-aditividad (0.062 + 0.177 = 0.239 < 0.359), que el modelo aprende popularidad (0.8712 del
grado contra 0.8056 del modelo) y que no es solo del transformer.

**Confound de DDP, resuelto.** Al compactar 4.4 se incorporó lo que estaba aparcado: el spread de
seeds (0.005--0.02) se midió en el modelo headline de 4 GPU, no en el driver de 1 GPU de la
rejilla, así que es solo una escala indicativa; la diferencia GCN vs HGT (0.016, corridas únicas)
ya no se lee como un orden; el detalle del driver (0.9222 vs 0.9867; 0.00004 entre val y test)
está en el Apéndice A.

**Tablas.** Se eliminó la tabla "floor convergence" (duplicaba la Tabla 8 y la de diez casos), la
Tabla S1 pasó a Apéndice A, la rejilla model-free pasó de 4.1 a 4.3, y todos los captions se
acortaron moviendo las notas de lectura al texto. La numeración cambia cada vez que se mueve algo;
usar siempre `\ref`.

**Notas de herramienta.** Compilar con `manuscript/jbi/compile.sh` (no hay `latexmk`). Si cambia
algo con `hyperref`, borrar `main.aux` y `main.bbl` antes. La clase `elsarticle` ya añade el punto
tras `\paragraph{...}`: no ponerlo en el título. Un `_` en una `note` del `.bib` rompe la
compilación. **Al editar captions por script, anclar cada uno a su `\label` y no buscar el primer
`\caption`**: una regex ingenua borró media sección en una pasada (se detectó y se revirtió
antes de commitear).

---

## 2026-10-05 (noche) — Las contribuciones realineadas, `protocheck`, y la sección 2

Sesión larga sobre `manuscript/jbi/main.tex`. Commits `0a1b13d`, `99136f9`, `73df540`
(más `92c5920` del renombrado), todos pusheados a `feat/lp-audit`.

**El problema de fondo.** Las siete contribuciones seguían contando el paper desde nuestro
grafo: "los dos fallos se componen" y "seis modelos" solo se demostraron ahí, y la auditoría
de los 21 papers no figuraba. Además "se componen" no generaliza: en los otros cinco grafos
los negativos aportan ≈0.30 y el split solo 0.01--0.02 (rejilla sin aprendizaje, Tabla 6).
Decisión del autor: nuestro grafo es **un caso más de seis**, y la auditoría no es solo
leer papers sino cuantificar cuánto cambia y por qué.

**Cinco contribuciones** (lista numerada en la Introducción): (1) el costo en seis grafos,
0.26--0.37 AUROC cada uno, todos a 0.62--0.64; (2) de dónde viene: reparto entre los dos
fallos según el grafo y columnas candidatas muertas (el piso sube de 0.859 a 0.982 solo
añadiendo columnas vacías); (3) el piso sin aprendizaje sobre datos ajenos, 7 papers + 2 OGB;
(4) protocolo-no-modelo, en el único grafo instrumentado (seis arquitecturas, control sin
entrenar, cell-typing); (5) estándar de tres requisitos + `protocheck`. La encuesta de 21
papers quedó como motivación en la frase de apertura, no como contribución. Abstract
(Results), Introducción, Conclusion y los cinco highlights se reescribieron a esa lista; la
oración 0.9867→0.6276 salió del Abstract. Abstract en 300 exactas con etiquetas.

**Un solo vocabulario para el estándar**, mismo nombre y orden en todo el paper y en la
Tabla 5: *leak-free edge split*, *matched negative sampling*, *model-free baseline with its
margin stated* (dos correcciones de protocolo + un requisito de reporte). La Conclusion
listaba como tercer elemento un "cross-architecture protocol grid" y omitía los negativos:
era texto viejo.

**`protocheck`** (antes `lp_audit`): contribución explícita, párrafo en Discusión con sus
límites (solo ve los pares que recibe, no detecta fuga que no pase por aristas exactas, no
prueba que un número publicado esté inflado, umbrales heurísticos), Conclusion, Data
availability, pie de la Tabla 5. Las columnas muertas son un cuarto check diagnóstico, fuera
del estándar. Nombre: `protocheck` libre como usuario/repo en GitHub, **tomado en PyPI**
(0.1.0, otro dominio); decisión del autor: no publicar en PyPI.

**Sección 2.** Cifra corregida: 19/21 hacen CV sobre aristas, **NIMGSA es unclear** y Orro
no (el texto nombraba solo a Orro). Quitados "implicit admission" (inferencia sin fuente) y
"up from 3 of the original 6" (piloto muerto). Se reemplazó `;` por `.` en toda la prosa
(preferencia del autor) y se quitó "and one more names one without printing a result" de la
Introducción. Las Figuras 1 (fuga de aristas) y 2 (negativos) pasaron de Methods a §2.1,
redibujadas con nodos neutros y paneles "Leaky/Leak-free" (los nombres de la rejilla entre
paréntesis); la 1 ahora muestra la relación inversa; la tabla de la 2 se plegó al dibujo
(se salía del margen) y los pies se acortaron. Tabla 1 ganó una tercera fila, el baseline
faltante, marcada como omisión de reporte (no falla), con Gelato, OGB y Crichton como
antecedentes; pie de dos frases. Se cargó `array` en el preámbulo.

**Pendientes, sin tocar:**
- La DGX sigue con `lp_audit/` y sin estos commits: ssh falló al negociar (`ssh-rsa` como
  único host key); hay que traer los commits y hacer rsync de `protocheck/`.
- La validación de `protocheck` (80 auditorías, 40/40 fugas y negativos, paridad 7e-10 en
  ddi) **no está en el paper**; el cuerpo está al tope de 6000 palabras.
- Highlight 4 dejó fuera el cell-typing por el límite de 85 caracteres. Los highlights 2 y
  5 llevan `;`. El comentario `%% STAGE` de los highlights describe la versión anterior.
- Quedan `;` en celdas y pies de `tables/*.tex` (~11) y varios ` -- ` en la prosa.
- La Discusión no se reescribió con la nueva lista (su párrafo del efecto compuesto ya
  dice "en este grafo", así que no contradice); falta releerla.
- Methods (§3) y lo que sigue de la revisión: sin hacer. Siguiente paso natural.
- Sin verificar de nuevo contra la fuente primaria: `crichton2018realistic` y
  `huang2023gelato`, ahora citados también en la Tabla 1.

---

## 2026-10-05 (cont.) — `lp_audit` pasa a llamarse `protocheck`

Renombrado en todo el repo (directorio, tests, notebook, scripts de validación, JSON de
resultados, README, manuscrito), incluidas las entradas anteriores de esta bitácora, que
ahora dicen `protocheck` aunque en su día se llamaba `lp_audit`.
La DGX no estaba accesible por ssh al hacer el cambio: allí el directorio sigue como
`lp_audit/` hasta el próximo rsync, y el job 428 corrió con ese nombre.

---

## 2026-10-05 — Dos fallas de protocolo y una omisión de reporte: un solo vocabulario

Al revisar la Introducción se vio que el paper nombraba lo mismo de varias formas y que
mezclaba, bajo "tres errores", cosas de naturaleza distinta. Vocabulario canónico, ya
aplicado en `main.tex` y la Tabla 5:

- **Dos fallas de protocolo** (inflan el número; son los dos ejes del grid 2×2):
  *transductive edge leakage* y *popularity-biased negative sampling*.
- **Una omisión de reporte** (no infla nada, es lo que hace visible el resto):
  *missing model-free baseline*. No es un "failure mode".
- `target-link inclusion` queda solo como término atribuido a Zhu et al.; `degree bias` /
  `popularity bias` como nombres que la literatura da a la segunda falla. Los niveles del
  grid (`edges seen`, `held-out`, `uniform`, `degree-matched`) no cambian.

**Un error que había en la Discusión.** La frase sobre auditar "target-link inclusion *or*
a model-free baseline, but not both" atribuía la super-aditividad a fuga × baseline.
El experimento solo probó fuga × negativos. Se reescribió, y el rol del baseline se dice
aparte: no entra en la interacción, pero es lo que la hace visible.

**Corrección de cifras (misma fecha).** Al reverificar contra `results/literature_survey.tsv`
y `literature_survey_d4_reaudit.tsv`: "15 de 21 no reportan baseline" era inexacto. Son **14
sin ninguno**, 1 (DTI-MHAPR) que nombra un comparador sin entrenar (FSI) pero no imprime
resultado, y 6 que sí lo reportan. Se corrigió en la Introducción y en Related Work. Las
otras dos cifras sí cuadran: 17/21 negativos de pares sin etiqueta (14 uniformes + 3 "todos
los no etiquetados") y 11/19 sin aclarar si quitan las aristas de prueba (el denominador es
19 porque iNGNN-DTI y GPS-DTI no propagan sobre un grafo de interacciones; 7 sí, 1 no).
Se quitaron las tres citas de la frase de los 17 papers: respaldaban la literatura sobre
negativos, no el conteo, que sale de la Tabla 3.

`results/LITERATURE_SURVEY.md` también estaba desfasado: su tabla de evidencia conservaba
las llamadas del primer calificador en 11 celdas que la adjudicación del 2026-09-06 cambió
(held-out de HGDTI, NGCN, kmerPMTF, HiGLDP, GPS-DTI, SaeGraphDTI, iNGNN-DTI; CV de Orro,
HLGNN-MDA, NIMGSA; negativos de NIMGSA, DGNMDA, HiGLDP, GPS-DTI), aunque los conteos del
resumen ya eran los correctos. Se sincronizó con `literature_survey.tsv` (0 discrepancias
al recontar), se corrigió el mismo "15 de 21" sin baseline y se quitó una nota que decía que
las discrepancias seguían sin adjudicar.

Además: la Introducción describía la auditoría con dos "omisiones" (baseline, negativos) y
dejaba fuera la fuga (11 de 19 papers no aclaran si quitan las aristas de prueba); ahora
la describe en los tres ejes. La Tabla 5 decía "the two failure modes" sobre tres filas;
ahora separa las dos fallas de la omisión. El estándar sigue siendo de **tres**
componentes (protegido en el highlight 5, la Conclusion y la Discusión). No cambió
ninguna cifra. Commits en la rama `feat/protocheck`, junto al trabajo de `protocheck`.

---

## 2026-10-02 (cont.) — `protocheck`: el reporting standard como herramienta ejecutable

**Estado (corregido el 2026-10-05).** Esta entrada se escribió antes de commitear y decía
"nada commiteado"; ya no es cierto. Vive en la rama `feat/protocheck` (creada desde
`fix/verify-gates`, no pusheada), en tres commits: `e22bbfb` (herramienta, tests y notebook
`notebooks/protocheck_colab.ipynb`), `a9e7467` (esta entrada) y `01c58f6` (scripts y JSON de
validación). En la DGX los archivos se copiaron con rsync, no por git.

**Qué es.** El autor pidió una contribución nueva al paper: código que revise los datos de un
usuario y le advierta de los errores que el paper describe. Es el pendiente "herramienta
ejecutable del reporting standard" del 2026-09-09. Decisiones del autor: varias formas de
entrada; entrega = notebook Colab + script en el repo con ejemplos; cuatro checks (fuga de
aristas, negativos no emparejados, baseline model-free con margen, columnas candidatas
muertas); validación corriéndola sobre los grafos del paper.

**Diseño.** `protocheck/` en la raíz, solo numpy/scipy/scikit-learn (sin torch ni PyG). La
exploración previa mostró que nada de `training/` era reusable por un tercero (PyG,
YAML del repo, sin paquete ni tests), así que la lógica se **extrajo y reescribió**:
`pair_keys`/`isin` y `degree_bins` de `splits.py`, `build_scorers` de
`eval_topology_baseline.py`, las fórmulas OGB de `eval_ogb_topology_baseline.py`, `stats` y
`gini` de `graph_candidate_stats.py`. Los scorers se calculan por pares (sparse), no como
matriz densa. Un check sin su insumo se reporta `unchecked`, nunca `ok`. Los umbrales son
heurísticos y están documentados así; el 0.25 de columnas muertas cae en el hueco entre los
grafos del paper (0% o 47--92%), no es una rodilla medida. La herramienta imprime siempre
una nota de alcance: no detecta fuga que no pase por aristas exactas, no distingue un
sampler correcto con otra semilla, y **no prueba que ningún número publicado esté
inflado** -- coherente con la limitación 7 y con la corrección de la Introducción de hoy.

**Un bug propio, encontrado antes de gastar cómputo.** Al escribir la validación de OGB
vi que en modo homogéneo los checks de negativos y de columnas muertas contaban solo el
extremo `col` de cada arista; en un grafo no dirigido cuentan ambos. Corregido con un test.
El caso bipartito no cambió (17 tests, misma validación).

**Validación** (`analysis/validate_protocheck.py`, `analysis/validate_protocheck_ogb.py`,
job SLURM **428** en `dgxa100jal`; los 17 tests de `tests/test_protocheck.py` pasaron también
en el entorno `mirna_ms` de la DGX). Cuatro celdas por grafo, con la verdad conocida *por
construcción*: aristas {seen, held-out} × negativos {uniform u oficiales, degree-matched}.

- 5 grafos HMDD/CoupleMDA × 4 celdas × 4 seeds = 80 auditorías. Fuga: 40/40 detectadas, 0
  falsas alarmas. Negativos: 40/40, 0 falsas alarmas. Ninguna alarma de protocolo en el
  brazo corregido.
- ogbl-ddi (homogéneo, 1 seed, 4 celdas): fuga 2/2 y negativos 2/2, 0 falsas alarmas; los
  negativos oficiales de OGB disparan el warning (se midió, no se asumió). Floor 0.9619
  (resource_alloc) con negativos oficiales y 0.8607 con degree-matched.
- **Paridad con el repo en ddi: |ΔAUROC| máximo 7e-10** contra
  `ogb_ddi_topology_baseline_valid.json`, en las 5 heurísticas. Es la evidencia más fuerte
  de que la reescritura reproduce el baseline original, porque ahí nada es aleatorio.

**Lo que NO demuestra, y debe decirse así en el paper.** La detección de fuga es una
comparación de conjuntos de aristas y la de negativos compara histogramas de grado: el
40/40 valida la *implementación*, no un descubrimiento. `dead_candidates` solo recalcula la
fracción de columnas muertas que ya reporta `graph_candidate_stats.py`; no está validado de
forma independiente. No se entrenó ningún modelo, así que el margen solo se ejercitó como
cálculo del piso.

**Una decisión de criterio que conviene dejar escrita.** El cross-check del piso contra
`density_sweep` tenía un criterio fijado antes de correr: "dentro de 2 sd del sd por split
del repo". **Falló en dos de cinco grafos**: digamn (diferencia 0.0106 AUROC) y couplemda
(0.0018). El criterio era mal diseño -- comparaba el promedio de 4 splits con el sd de
splits individuales (0.0009 en couplemda). Se añadió una comparación de Welch sobre las dos
medias (|z| ≤ 1.7 en los cinco). **Se cambió el criterio después de ver el fallo**, y por
eso los dos quedan en el JSON y en el docstring: si el paper reporta esto, debe decir que
el primer criterio falló y que la diferencia máxima es 0.011 AUROC, frente a brechas de
~0.3 que son lo que el paper mide.

**Etiqueta corregida.** El primer reporte llamaba "falsas alarmas" al `dead_candidates`
disparado en MEAHNE y CoupleMDA en el brazo corregido. No lo son: es propiedad del grafo y
se espera en cualquier brazo. Ahora se lista aparte y la tabla de confusión cuenta solo los
checks de protocolo.

**DGX.** Estaba limpia y 14 commits atrás; se hizo `git pull --ff-only` (ahora en
`7270c47`). Los archivos nuevos se copiaron con rsync. `sacct` falló durante la consulta (la
base de SLURM no resolvió), pero el log del job 428 cierra con "validation complete" y el
JSON de ddi se trajo a `results/comparison/protocheck_validation_ogb_ddi.json`.

**Fuera de alcance de esta pasada:** ogbl-ppa (el baseline original ya necesitó ~31 GB de
RSS y el scorer por pares no cabe), node classification (el control de cell-typing), y
cualquier edición de `main.tex`.

**Pendientes abiertos.**
1. **Decisión del autor, bloquea el manuscrito:** la Tabla 5 (`tab:correct_protocol`) tiene
   3 filas y **no** incluye columnas muertas ni el margen explícito. Meterlas cambia el
   estándar de 3 a 4--5 componentes, que está protegido en el highlight 5, la Conclusion y
   la Discusión. Alternativa recomendada: que la herramienta los marque como diagnósticos
   adicionales sin tocar el estándar.
2. ~~Commitear la rama `feat/protocheck`~~ Hecho (ver arriba). Falta pushearla y decidir el merge a `main`.
3. El notebook clona `github.com/UlisesMoyaSanchez/microRNA_project`; si el repo es
   privado, falla en Colab. Sin verificar. Tampoco se abrió el notebook en Colab; solo se
   ejecutaron sus dos primeras celdas en local.
4. Integrar al manuscrito: subsección de Methods, tabla de validación generada desde
   `make_manuscript_tables.py`, y la lista de contribuciones de la Intro (hoy "sixfold").

**Guía de auditoría independiente (`audit_independent/`, añadida 2026-10-05).** Se redactó el
2026-10-02 sobre el commit base `01c58f6`: guía, codebook ciego de la encuesta y plantilla
de calificación. Pide a terceros rehacer a ciegas las afirmaciones C1–C5 por fases
(pre-registro, implementación ciega, revelación). **Campos en blanco que deben llenar los
mantenedores antes de enviarla:** commit de congelamiento, contacto, fecha límite y acceso al
grafo propio (§3).

**`DATA_ACCESS.md` (2026-10-05).** Comandos `curl` con el commit fijado y los hashes para
bajar los datos de la auditoría; la guía lo enlaza desde §3. Se reverificaron corriendo los
comandos: digamn, las tres matrices de `canonical5430` (hash parseado idéntico), los
conteos de CoupleMDA (13,509 / 1,523 / 43 solapados) y el zip de CKSNP (112 MB, SHA-256
coincide). **Un error propio corregido:** el hash de HLGNN-MDA del manifiesto era el de
nuestra versión normalizada a comas; el archivo original va separado por espacios y su
hash es `095a11be…`. No verificado: forma y 17,972 positivos de MEAHNE. El grafo propio
lo entregan los autores; faltan en la guía el medio de entrega, SHA-256, commit de
congelamiento, contacto y fecha límite.

**Publicado.** La rama `feat/protocheck` se pusheó a GitHub (repo público) el 2026-10-05,
con la guía y `DATA_ACCESS.md` accesibles en
`github.com/UlisesMoyaSanchez/microRNA_project/blob/feat/protocheck/audit_independent/`.
Como los links de rama cambian, hay que fijar un commit o tag antes de enviarlos.

**Pendientes al cierre de 2026-10-05.**
1. Llenar los campos en blanco de la guía y fijar el commit de congelamiento.
2. Verificar el abstract contra el límite de 300 palabras de JBI (estimado ~290).
3. Decisión del autor sobre si la Tabla 5 incorpora columnas muertas y margen (ver
   2026-10-02 cont.).
4. Verificar que el notebook de Colab funciona con el repo público.
5. Decidir el merge de `feat/protocheck` a `main`.

---

## 2026-10-02 — La primera frase de la Introducción afirmaba más de lo medido

**El hallazgo.** El autor preguntó si era correcto afirmar, en la apertura de la
Introducción, que los papers de GNN "report inflated performance" con 21 citas, y si ya
se había comprobado que todos tenían resultados inflados. **No se había comprobado.** Las
21 citas son los papers de la encuesta de literatura, que midió *prácticas de reporte*
(split, negative sampling, baseline model-free), no si cada número está inflado: sus AUROC
headline se toman como reportados y nunca se intentó reproducirlos (ver la entrada del
2026-09-07). Los siete papers cuya matriz se reentrenó prueban que el protocolo
convencional infla *un* modelo entrenado sobre esos grafos, no que las cifras de esos
papers estén infladas. La propia Discusión (limitación 7, `main.tex` ~1091) lo declara
explícitamente, así que la Introducción contradecía al resto del paper. Además, 6 de 21
sí reportan baseline model-free y lo superan por 1.7--7.4 puntos: para esos, "inflado" es
difícil de sostener aun con la lectura laxa.

**La decisión.** De tres redacciones ofrecidas (hecho verificable con el rango AUROC;
"high performance, often without a model-free baseline"; "performance that may be
inflated"), el autor eligió la segunda y luego pidió quitar la cláusula "often without a
model-free baseline" para no repetir la oración siguiente, que ya dice que la auditoría
encontró que la mayoría omite el baseline. Resultado: *"...report high performance
\cite{...}."*

**Efecto en cadena, corregido en el mismo commit.** Sin "inflated" antes, la frase de
cierre del párrafo ("whether the inflated numbers are a property of the evaluation
protocol") había perdido el antecedente y presuponía justo lo que ya no se afirma. Pasó a
*"whether these high numbers are inflated by the evaluation protocol, rather than
reflecting any one model or dataset"*: la inflación deja de ser premisa y vuelve a ser la
pregunta del paper. Compila limpio (44 pp., 0 refs indefinidas). `2240581`

**Costo aceptado a sabiendas.** "A literature audit found methodological omissions
*behind* those numbers" sigue sonando más causal que la hipótesis del cierre. Se ofreció
cambiar "behind" por "in" y el autor no lo pidió; queda como está.

**Mismo día, housekeeping.** Se borró `manuscript/jbi/result_verify.txt` (obsoleto) y se
pusheó `fix/verify-gates` (`149e8cc..7270c47`), con lo que la entrada del 2026-09-17
dejó de decir "nada commiteado".

**Pendientes que siguen abiertos** (sin cambio respecto al 2026-09-09 salvo lo anotado):
"one architecture" en la apertura de Results; etiqueta "HGT (project model)" en la Tabla
S1; `slurm_heldout_grid.sh:65`; el highlight propio para la auditoría de 21 papers; la
herramienta ejecutable del reporting standard; compilar con el toolchain de Elsevier;
integrar la Tabla 7 como anomalía abierta.

---

## 2026-09-17 — Introducción reescrita, tabla nueva en Related Work, Methods reordenado para bajar el peso de "nuestro grafo"

**Commiteado como `7270c47`** sobre `fix/verify-gates` (pusheado el 2026-10-02; ver la
entrada de ese día). Hasta entonces esta entrada decía "nada commiteado", sin ser cierto
ya. Compila limpio en cada paso (`pdflatex`, 0 refs indefinidas); la cuenta de páginas bailó
44→45→44 según se agregaba/recortaba contenido. Sigue sin revisarse si `main.tex`
compila con el toolchain de Elsevier, solo con el local.

**Párrafo 1 de la Introducción, reescrito dos veces.** El autor lo editó a mano primero
(directo en `main.tex`, sin pasar por mí) y pidió revisión: el edit había perdido el
rango de AUROC 0.91–0.99 y sus 21 citas inline sin querer, dejando `"the inflated
numbers"` (la frase de cierre del párrafo) sin antecedente; rompió gramática en dos
puntos (`"this works propose"`, `"nad"` por `"and"`); y los `--` de LaTeX habían quedado
como doble espacio literal (se colapsan a un espacio en el render, perdiendo la
puntuación). Encontrado, no asumido: revisado línea por línea contra el diff.
Corregido, y luego el autor pidió explícitamente **sacar el rango y el conteo de "21
papers"** — no le parecía relevante — dejando en su lugar la afirmación directa "GNN
papers... report inflated performance", en eco de la frase que ya usa el Objective del
Abstract ("inflates reported performance"). Costo aceptado a sabiendas: el "21" que el
párrafo 2 usa ("seven of the 21 surveyed papers") quedó sin antecedente en el párrafo 1;
se resolvió atándolo a "that audit" en vez de reintroducir la cifra.

**Los `--` de puntuación se sacaron de los dos párrafos de la Introducción**, a pedido
del autor, dejando solo los guiones de palabras compuestas (`model-free`, `leak-free`,
`no-learning`) y el `--` numérico de rangos (`0.26--0.37`), que es notación distinta y no
se tocó.

**Related Work §2.1, tabla nueva.** El autor notó que Methods ya trae los mecanismos de
los dos failure modes con diagrama y números propios (`fig:edge_split`,
`fig:neg_sampling_mechanism`), así que §2.1 no debía duplicar mecanismo -- se decidió
**no mover esas figuras** (una de ellas cita un número que este paper mide, no existe
todavía en la posición de Related Work) y en su lugar agregar una tabla nueva
(`tables/table_known_pitfalls.tex`, `tab:known_pitfalls`) que solo organiza las citas ya
presentes en el texto: failure mode × precedente general ML/KG × precedente biomédico.
Tres rondas de ajuste sobre esa tabla: (1) el ancho de columnas desbordaba el margen
~2.2cm -- el mismo problema preexistente ya tenía `table5_correct_protocol_checklist.tex`
(`tab:correct_protocol`), tolerado en el documento; se angostaron las columnas de la
tabla nueva. (2) la tabla no tenía mención en el texto ni el caption estaba resumido --
se agregó una oración puente y se acortó el caption a una frase. (3) la columna
"Domain-specific (biomedical)" chocaba con el vocabulario reservado del paper: "subfield"
se usa consistentemente (8 veces) para el cluster de 21 papers auditados, mientras que
esta columna cubre precedente biomédico más amplio, no ese cluster -- se renombró a
"Biomedical / network-biology precedent" para no insinuar que la tabla ya cubre lo que
hace §2.2.

**§2.2 renombrada.** "How this subfield evaluates itself" → "A survey of this subfield's
evaluation practice", a pedido del autor (no le gustaba el título en forma de pregunta).

**El pie de la Tabla 3 (`tab:literature_survey`) se vació casi por completo.** El autor
notó que el bloque `\medskip\par` bajo la tabla (model-free-baseline breakdown, held-out
edges breakdown, negative-sampling breakdown, protocolo de doble-rating/adjudicación)
repetía casi palabra por palabra contenido ya presente en tres lugares distintos:
Related Work §2.2 (prosa), Results §4.2 (los márgenes exactos), y Methods "Literature
survey protocol" (el proceso de adjudicación con el mismo detalle). Verificado
comparando contra `main.tex` antes de tocar nada. Se dejó solo el `$\dagger$` mínimo que
explica los dos "n/a" que siguen apareciendo en el cuerpo de la tabla. **Una cosa sí era
única** y no sobrevivía en ningún otro lado: "cross-validation over edges: 19/21 yes,
1/21 no (Orro), 1/21 unclear" -- verificado de nuevo contra `results/literature_survey.tsv`
(columna `cv_over_edges`, filtrando `counted_as_paper=yes`) antes de reinsertarlo, y
repuesto como oración en prosa al inicio de §2.2 (no como columna nueva de la tabla, para
no romper el patrón ya establecido de que "model-free baseline" tampoco es columna,
solo prosa).

**Methods reordenado: nuestro grafo deja de abrir la sección.** El autor señaló que
Methods se sentía centrado en nuestro grafo. Diagnóstico: de las 4 subsecciones
originales, solo "Data and graph construction" es realmente específica de nuestro grafo
-- "Evaluation protocol", "Baselines" y "Literature survey protocol" ya eran generales.
El desbalance real era que **el diseño de la comparación (6 grafos reentrenados + 7
papers contra el piso + 2 benchmarks OGB) nunca tuvo su propia subsección de Methods** --
vivía implícito, contado por primera vez recién en Results §4.1. Se creó
"Cross-graph and cross-paper comparison design" (nueva, entre Evaluation protocol y
Baselines) describiendo ese diseño a nivel de método, reusando solo hechos ya
verificados en el texto (procedencia de las matrices externas, exclusión de 3 papers sin
dato recuperable), sin repetir cifras de resultado. Orden final: Evaluation protocol
(con el estándar de reporte, Tabla 3, adentro -- se queda ahí porque es infraestructura
compartida por los 6 grafos, no algo de nuestro grafo) → Cross-graph and cross-paper
comparison design → Baselines → Data and graph construction (bajó al final, ahora abre
con "Of the graphs compared above, this is the one we built ourselves..." en eco
deliberado de la frase ya usada en la Introducción) → Literature survey protocol.
Verificado con diff de líneas ordenadas contra el backup que no se perdió ni se duplicó
contenido en el movimiento -- solo se reordenaron bloques y se agregó la subsección
nueva.

**Recortes de longitud, a pedido explícito, todos en §3.1 (Evaluation protocol) tras el
reorden:** la prosa se condensó (se fusionaron oraciones redundantes sobre por qué se
verifica el split); el caption de la Figura 1 (`fig:edge_split`) perdió la mención al
script `test_edge_split.py` -- el autor notó que un nombre de archivo Python no aportaba
nada al diagrama conceptual, y el dato ya estaba de forma genérica en el cuerpo del
texto; el caption de la Figura 2 (`fig:neg_sampling_mechanism`) perdió el tie-in de
valores reales (`gene_degree` = 0.8712/0.5126) por el mismo motivo -- es un resultado,
no parte del mecanismo del diagrama, y 0.8712 ya está en Results; y la Tabla 3
(`tab:correct_protocol`, el checklist) se acortó en caption y en las tres filas.

**Pendiente, resuelto el 2026-10-02:** el archivo suelto `manuscript/jbi/result_verify.txt`
(untracked), con output de un verify-gates anterior al retitle del 2026-09-07, se borró.

---

## 2026-09-09 — Trim de highlights 3 y 5, y por qué "standard" no se volvió "protocol"

El bullet 3 de los highlights medía 93 caracteres contra el límite de 85 de Elsevier
(deuda abierta desde el 2026-09-07, junto con el bullet 5 que sigue en 142). Se
reescribió de *"Six architectures, our graph: all inflate by 0.24--0.31 AUROC; an
untrained control does not."* a *"Six models tested on our graph data: AUROC
inflates 0.24--0.31, except untrained."* — 81 caracteres.

Dos cambios de vocabulario pedidos por el autor: "architectures" → "models", y "our
graph" → "our graph data". Ninguno de los dos rompe las invariantes ya documentadas
para este bullet: "models" incluso calza mejor con cómo `main.tex` ya nombra este eje
("bullet 3 varía el MODELO a datos fijos"). Se descartó una redacción alternativa
propuesta primero ("probamos 6 modelos adicionalmente y en todos se infla el
resultado") por dos motivos: HGT es uno de los seis, no un séptimo añadido a otros
seis; y "en todos se infla" borra al control sin entrenar, que es justo la excepción
que muestra que la inflación es un artefacto del protocolo de entrenamiento y no algo
que cualquier modelo al azar mostraría — perderlo tergiversa el hallazgo. También se
aclaró de paso que 0.24--0.31 es la **inflación** de AUROC (un delta entre
protocolos), no un AUROC absoluto: los seis modelos tienen AUROCs absolutos muy
distintos (0.92 a 0.49).

Documentado en una nota fechada dentro de `main.tex` junto al resto de notas del
bloque de highlights, para que una edición futura no reintroduzca ninguno de los
dos errores. `c32ae79`

**Bullet 5** medía 142 caracteres — el más largo de los cinco, y la otra mitad de la
misma deuda del 2026-09-07. Se reescribió de *"We propose a minimum reporting
standard: a leak-free split check, a model-free baseline with its margin stated, and
matched negative sampling."* a *"Standard: leak-free splits, margin-stated
model-free baselines, matched negatives."* — 82 caracteres. Se perdió la palabra
"check" (ahora son "splits" a secas), pero se conservaron los tres componentes que
el comentario del código ya protegía, y en particular "model-free" y
"margin-stated" intactos: la Tabla 5 (`tab:correct_protocol`) exige un baseline
específicamente *sin aprendizaje*, no cualquier baseline más débil, y ese
calificador es tan central como el margen declarado.

Se consideró y descartó cambiar "Standard" por "Protocol" para hacer eco del
título ("The Protocol, Not the Model"). No son el mismo concepto: en el resto del
paper "protocol" nombra lo que se audita (el conventional/corrected que colapsa el
AUROC — Tabla 6 `protocol_grid`, Tabla 7, y ahora el propio bullet 1), mientras que
este bullet describe el checklist con el que se audita cualquier protocolo. Usar
"Protocol" aquí habría chocado con el bullet 1 y se acercaba a la advertencia ya
escrita contra "the correct protocol" (2026-09-07): reclamar tener "el protocolo"
es el tipo de sobre-alcance que el paper evita. "Standard" queda como estaba.

Ambos trims compilan limpio (43 pp., 0 refs indefinidas) y quedan documentados con
notas fechadas en `main.tex` junto al resto de notas del bloque de highlights.

**El Objective del Abstract** solo decía *qué* se auditó, no *para qué*. Se agregó una
cláusula de cierre: *"...across ten cases spanning eight distinct graphs, to help
correct how link prediction is evaluated on biomedical interaction graphs."*

Se descartó una primera propuesta ("ayudar a que se usen los protocolos correctos en
datos de grafos en el ambiente salud") por los mismos dos motivos que ya aplicaban a
"Protocol" en el bullet 5: (1) "protocolos correctos" es exactamente el overreach que
la nota del bullet 1 (2026-09-07) ya prohibió — el paper dice "corrected", nunca
reclama poseer "el" protocolo correcto. La versión final usa "correct" como **verbo**
sobre la práctica de evaluación, no como adjetivo sobre "protocolos". (2) alcance: solo
se auditaron ocho grafos de interacción biomédica, todos de link prediction —
"grafos en el ambiente salud" en general reclamaría cobertura (grafos de imagenología,
de historia clínica, etc.) que este paper nunca tocó.

Documentado con nota fechada justo después de `\end{abstract}`.

**El mismo día, se acortó más.** El autor pidió quitar la oración de contexto que
abría el Objective ("GNN papers predicting microRNA--target interactions routinely
report AUROC in the 0.91--0.99 range without a model-free baseline..."), dejando
solo la oración del objetivo propiamente dicho. Se hizo, con un ajuste obligatorio:
"this subfield's evaluation practice" se quedaba sin antecedente al desaparecer la
oración que nombraba el subcampo, así que se reescribió a "GNN link-prediction
evaluation practice" (autocontenida). Objective final: *"We audit whether GNN
link-prediction evaluation practice inflates reported performance, across ten cases
spanning eight distinct graphs, to help correct how link prediction is evaluated on
biomedical interaction graphs."*

Costo aceptado a sabiendas: "model-free baseline" ya no se define en el Abstract (se
usa en Methods y Conclusion sin explicarse ahí); sigue definido en el cuerpo del
paper (Resultados/Discusión). Documentado en la misma nota fechada de `main.tex`.
Compila limpio (43 pp., 0 refs indefinidas).

**Methods y Results, reordenados para bajar el peso de "nuestro grafo".** El autor
señaló dos problemas: (1) el Methods abría con la auditoría de 21 papers como si
fuera el método principal, cuando el diseño empírico (otros datos, otros modelos)
es lo que de verdad mide la inflación; y (2) el grid de seis modelos (highlight 3) y
el control de cell-typing aparecían en Results sin haber sido descritos nunca en
Methods.

Se reescribió Methods para abrir con la comparación multi-grafo/multi-modelo (los
diez casos de ocho grafos, nuestro grafo como uno más de la lista, no el sujeto
principal), y se agregó la mención que faltaba de los cinco modelos adicionales y
el control de cell-typing. Se quitó la auditoría de 21 papers de Methods por
completo, y también la oración correspondiente en Results ("Six of 21 papers report
an untrained comparator..."), a petición del autor — la survey le parece secundaria
frente a la comparación empírica.

Costo aceptado a sabiendas, mismo patrón que con "model-free baseline": la oración
del Conclusion *"...and this literature does not check for it"* sigue ahí sin
ningún respaldo metodológico dentro del Abstract (la auditoría de 21 papers ya no
se menciona en Methods ni Results). Sigue siendo cierta y respaldada en el cuerpo
del paper — el hueco es solo dentro del propio Abstract, señalado pero no resuelto
por decisión del autor.

**Acrónimos del Abstract, definidos en su primer uso.** GNN, OGB, GCN, MLP y AUROC
no tenían su forma larga en ningún lado del Abstract (algunos, como AUROC/OGB/GCN/
MLP, tampoco se expanden en el cuerpo del paper). Se agregó la definición completa
la primera vez que aparece cada uno dentro del Abstract; las repeticiones
posteriores quedan en sigla. "RNA-seq" se dejó sin expandir -- terminología
biológica estándar para la audiencia de JBI.

Compila limpio (43 pp., 0 refs indefinidas).

**Conclusion, revisado.** Tres ajustes:

1. "not of any one architecture" → "not of any one model", y en Results "the
   inflation recurs across six architectures" → "...six models" — para que
   highlight 3, Results y Conclusion digan lo mismo. Queda un tercer uso de
   "architecture" sin tocar, en la apertura de Results ("Retraining one
   architecture under both protocols on six graphs..."), que corresponde al
   claim del highlight 1 ("our model") y no se cambió por no haber sido pedido
   explícitamente.
2. Se quitó "and this literature does not check for it" del Conclusion —
   dependía de la auditoría de 21 papers, que ya no aparece en ninguna parte
   del Abstract.
3. El "reporting standard" del Conclusion solo tenía 2 de los 3 componentes
   protegidos por la nota de highlight 5 (le faltaba "matched negative
   sampling", pre-existente desde antes de esta sesión). Se completó para
   que coincida con el highlight 5 y con Discusión (`main.tex:1038-1044`).

Compila limpio (43 pp., 0 refs indefinidas).

**Deudas abiertas al cierre del 2026-09-09** (todas señaladas durante la sesión,
ninguna resuelta todavía):

- Results todavía dice "Retraining one **architecture** under both protocols on six
  graphs..." (línea ~123) — corresponde al claim de highlight 1 ("our model"), no al
  grid de seis modelos, y no se cambió a "model" por no haber sido pedido
  explícitamente. Confirmar si debe unificarse también.
- La etiqueta *"HGT (project model)"* en la Tabla S1 sigue invitando la lectura
  equivocada que su propio caption ya corrige (deuda desde 2026-09-07).
- `training/slurm_heldout_grid.sh:65` hace `cat` del archivo equivocado en modo
  transductivo -- falso fallo tras un éxito real (deuda desde 2026-09-07, es un bug
  de código, no de manuscrito).
- La auditoría de 21 papers sigue sin un highlight propio (deuda desde 2026-09-07),
  y ahora además desapareció de Methods/Results del Abstract -- su único rastro en
  el Abstract ya es indirecto, vía el checklist del Conclusion.

---

## 2026-09-09 (cont.) — La Introducción, acercada al título

El primer párrafo de la Introducción (`main.tex:270-291`) abría con la motivación
biológica y los hallazgos del audit de 21 papers, pero nunca nombraba "protocol"
como término sustantivo (solo aparecía entre paréntesis, como referencia cruzada a
Methods), y la idea de probar sobre varios grafos -- no solo el nuestro -- tampoco
aparecía hasta el párrafo 2. El autor señaló que el párrafo 1 debía sonar más cerca
del título ("The Protocol, Not the Model") desde el principio.

Se cerró el párrafo 1 con: *"This paper asks whether the inflated numbers are a
property of the evaluation protocol, not of any one model or dataset -- and tests
that question not on a single graph, but across eight distinct graphs."* La frase
hace eco deliberado de dos decisiones ya tomadas hoy en el Abstract: "not of any
one model or dataset" es la misma frase del Conclusion, y "eight distinct graphs"
es la cifra del Objective -- para que el lector llegue al párrafo 2 (el detalle
metodológico) ya sabiendo hacia dónde va el argumento.

Compila limpio (44 pp. -- subió una por el párrafo nuevo --, 0 refs indefinidas).

**El mismo día, más recorte.** El autor sintió que, otra vez, el párrafo 1 le daba
demasiado peso al audit de 21 papers frente al diseño empírico -- el mismo patrón ya
corregido ayer en Methods del Abstract. Midiendo: el bloque de cifras del audit
("15 report no model-free baseline... six... 1.7 and 7.4 AUROC points... 17 of the
21...") ocupaba ~100 de las ~250 palabras del párrafo, casi el 40%, en una sola
oración con tres sub-cláusulas. Esas mismas cifras, con nombres de paper, ya están
completas en Related Work (`main.tex:335-341`) -- el propio texto ya prometía "full
results in Related Work below" entre paréntesis, así que no se perdía nada al
recortar aquí.

Se condensó a una oración: *"A literature audit of these 21 papers found that most
omit a model-free baseline -- a simple, no-learning scorer such as node degree, used
as a sanity-check floor -- or default to negatives drawn from unlabeled pairs
without discussion (protocol in Methods, full results in Related Work below)."* Se
conservó la definición breve de "model-free baseline" (primera explicación real del
término en todo el cuerpo del paper, ya que también se quitó del Abstract ayer) pero
se soltaron las cifras específicas. Bloque de ~100 palabras bajó a ~55.

Compila limpio (43 pp., 0 refs indefinidas).

**El mismo día, se pidieron citas para "Neither omission is novel: both are already
documented pitfalls... reviewed below".** Al revisar Related Work
(`main.tex:308-323`) para encontrarlas, resultó que esa sección solo respalda **una**
de las dos mitades: "default to negatives drawn from unlabeled pairs" sí tiene citas
verificadas ya en uso (`kotnis2017analysis, aiyappa2024implicit` para el sesgo de
negative sampling en link prediction en general; `yilmaz2025biasaware` para network
biology específicamente). "Omit a model-free baseline" **no tiene ninguna cita en
todo el paper** que la respalde como pitfall ya documentado en la literatura general
de ML -- no se inventó una (memoria: citas siempre contra fuente primaria, nunca
inventadas -- [[feedback_citation_rigor]]).

Se agregaron las tres citas verificadas a la mitad de negative sampling únicamente;
la mitad de "model-free baseline" queda sin cita inline, a decisión del autor
(opción 1 de dos ofrecidas). La oración "both are already documented pitfalls"
sigue tal cual -- no se reescribió para reflejar que solo una mitad está citada
directamente aquí; sigue siendo cierta en el sentido amplio de "reviewed below",
solo que no las dos con la misma cita inline.

Compila limpio (43 pp., 0 refs indefinidas).

**El mismo día, un tercer ajuste al cierre del párrafo 1.** El autor notó que la
oración nombraba los dos ejes ("not of any one **model or dataset**") pero solo
operaba uno: "tests that question... across eight distinct graphs" -- eso es solo
el eje de los datos (highlight 1: seis grafos, un modelo). El eje del modelo
(highlight 3: seis modelos, un grafo) quedaba prometido al inicio de la oración
pero nunca desarrollado.

Se cerró explícitamente con los dos: *"...and tests that question two ways: across
eight distinct graphs, and across six independently trained models on our own
graph."* Ahora el párrafo 1 anticipa los mismos dos experimentos que ya reflejan
los highlights 1 y 3, y que el párrafo 2 ya desarrollaba ("recurs across
independently trained architectures" -- ese sí cubría ambos ejes desde antes).

Compila limpio (43 pp., 0 refs indefinidas).

**El mismo día, la lista de contribución del párrafo 2 quedó desactualizada en dos
sentidos.** El autor señaló ambos: (1) el tercer punto todavía decía "architectures"
en vez de "models" (mismo cambio ya hecho en highlight 3, Results y Conclusion); (2)
la lista de "fourfold" solo cubría 4 de los 5 highlights -- protocolo/seis grafos,
super-additividad, seis modelos, y el piso model-free en otros datos -- sin mencionar
el control de cell-typing (highlight 4) ni el reporting standard propuesto
(highlight 5) como contribuciones del paper.

Se corrigió "architectures" → "models", y se agregaron los dos puntos faltantes,
reescribiendo la lista de "fourfold" a "sixfold": el control de cell-typing
("shows a structurally similar cell-typing task survives the identical audit by a
wide margin, so the audit is discriminating rather than indiscriminate" -- misma
frase que ya usa Discusión, `main.tex:1091`) y el reporting standard (los mismos
tres componentes protegidos desde highlight 5 y Conclusion: split check, baseline
con margen declarado, negative sampling emparejado).

Ahora la lista de contribución del párrafo 2 cubre los cinco highlights, no solo
cuatro. Compila limpio (44 pp. -- subió una por el texto agregado --, 0 refs
indefinidas).

**Pendiente por hacer, todavía sin empezar: una herramienta ejecutable del reporting
standard.** El autor preguntó si se puede convertir el checklist de tres puntos
(Tabla 5, `tab:correct_protocol`) en código que verifique si un dataset/protocolo ya
los cumple -- pensado como herramienta fácil para la comunidad (ej. un notebook de
Colab), no solo como script interno del repo.

Estado de cada punto, verificado hoy:
- **Leak-free split check**: ya existe -- `training/test_edge_split.py` +
  `assert_no_edge_leakage()` en `training/splits.py`. Es el gate que el proyecto ya
  usa antes de someter un retrain.
- **Model-free baseline**: ya existe -- `training/eval_topology_baseline.py` (y
  variantes para OGB, la survey de HMDD, y cell-typing) calcula el piso sin
  aprendizaje.
- **Matched negative sampling**: **no existe ningún check automatizado** -- hoy solo
  se garantiza por convención en el config (mismo sampler en train y eval), sin
  ninguna función que lo verifique.

Idea acordada, no ejecutada: un script delgado que llame a los dos checks
existentes y agregue el tercero (comparar la distribución de negativos declarada en
el config de train contra el de eval), empaquetado como algo corrible por fuera de
este repo (Colab u similar) para que otros grupos auditen su propio código antes de
reportar un número. Trade-off ya señalado: el tercer check es una verificación de
*configuración* (¿pide el mismo sampler?), no una verificación empírica sobre los
datos como las otras dos -- no detecta un sampler correcto pero con semilla o
parámetro distinto.

No se empezó a construir nada -- queda como pendiente explícito para una sesión
futura.

---

## 2026-09-07 — Un confound de régimen de entrenamiento bajo el grid de arquitecturas

**Título y highlights.** El título pasó a *"The Protocol, Not the Model: Evaluation Bias
Inflates Link Prediction on Biomedical Interaction Graphs"* — la conclusión del propio
paper. Se pierde "microRNA" del título, sostenido ahora por el keyword, la primera frase
del abstract y los highlights. Los highlights 1 y 2 se fusionaron (el 2 no aportaba ningún
hecho que el 1 no cubriera ya) y el slot liberado fue al estándar de reporte propuesto, que
no tenía bullet. Los bullets 1 y 3 se reescribieron como quiasmo — *"Six graphs, one
architecture"* / *"Six architectures, our graph"* — porque se leían como el mismo resultado
dos veces siendo los dos ejes del claim de generalidad. `9b00a6a`

**El hallazgo del día.** La Tabla 1 y la Tabla S1 reportan el mismo modelo, sobre el mismo
grafo, bajo la misma configuración, y difieren en **0.065 AUROC** en la celda convencional
(0.9867 contra 0.9222). Descartado en orden:

1. **El split** — hipótesis inicial, y era falsa. El job 6465 evalúa el checkpoint del
   headline en validación: 0.98586 contra 0.98582 en test, sobre los mismos 44,186 edges.
   Diferencia de 0.00004.
2. **El seed** — los cuatro seeds del headline abarcan 0.0024. El hueco es 0.065.
3. **El presupuesto** — ambos convergieron, early stopping en 196 y 181, ambos
   seleccionando sobre `val_auroc`.

**La causa es el driver.** El headline sale de `train.py` bajo DDP a 4 GPUs; el grid sale
de `run_baselines.py` a 1 GPU. Bajo DDP los cuatro ranks cargan **todo** `train_mask`
(`train.py:348`, no hay `DistributedSampler`) con un seed por rank (`train.py:314`), así que
un paso del optimizador consume 4×512 celdas en vez de 512. Mejor `val_auroc` 0.9952 contra
0.9345.

**Por qué nadie lo vio en seis semanas:** los YAML son idénticos salvo seed y
`checkpoint_dir`, y el comentario del config lo audita explícitamente y acierta. El confound
no está en el config — está en el script de SLURM. Lección general: un config que se
autocertifica como controlado no cubre lo que el scheduler le hace encima.

**Qué sobrevive.** Los dos claims de highlights. La inflación de seis arquitecturas es
internamente controlada (un driver, una GPU, un seed, un split para las seis filas), y el
colapso de seis grafos también (los dos brazos de protocolo de cada grafo se entrenan igual
entre sí). Lo que no sobrevive es cualquier lectura cruzada entre tablas, incluida la
afirmación secundaria de que una GCN homogénea le gana al transformer bajo el protocolo
corregido: ese transformer no es la arquitectura como el proyecto la entrena de verdad.

Declarado en Methods, Results, los captions de Fig. 2 y Tabla S1 —en el generador además
del archivo generado, para que una regeneración no lo borre— y registrado en el audit
canónico. `0d88ae6`

**Deudas abiertas:** dos highlights exceden el límite de 85 caracteres de Elsevier; la
auditoría de 21 papers sigue sin bullet propio; la etiqueta `HGT (project model)` en la
Tabla S1 sigue invitando la lectura equivocada que su caption ahora corrige;
`slurm_heldout_grid.sh:65` hace `cat` del nombre de archivo equivocado en modo transductivo
(falso fallo tras un éxito real).

**Sincronización.** El DGX estaba nueve commits atrás, no tres — le faltaban también los
seis del 2026-09-06. Fast-forward limpio. El artefacto del job 6465 se commiteó desde el
DGX, que es donde se produjo: sin él, la frase de `EVALUATION_AUDIT.md` *"every number
traces to a job ID and a JSON artifact"* habría sido falsa justo para el job que sostiene
la afirmación nueva. `f662e62`

**El bullet 1, reescrito una segunda vez.** Quedó *"Correcting the protocol drops our model
from 0.88--0.99 to 0.62--0.64 on six graphs."* El quiasmo del mismo día se abandonó a
propósito. Tres cosas salieron de la discusión, y valen más que la redacción:

1. **La palabra "protocol" no aparecía en ninguno de los cinco highlights**, mientras el
   título es *The Protocol, Not the Model*. El título y los highlights estaban
   desalineados y nadie lo había notado.
2. **La mala lectura es real y está medida.** Al proponer una reescritura, la primera
   formulación fue *"six previous models plus our model"* — es decir, que se corrieron los
   modelos de los papers auditados. Si quien mejor conoce el paper lo lee así, un revisor
   también. Lo que previene esa lectura es la palabra *our*, no la palabra *architecture*,
   que era lo que se estaba defendiendo por inercia.
3. **"One architecture" es una limitación, no una virtud**, y un highlight no es donde van
   las limitaciones. La generalidad entre arquitecturas ya la carga el bullet 3.

**Qué se replicó de los papers auditados, y qué no** (quedó claro al discutir el punto 2 y
conviene no volver a preguntarlo):

- **Su proceso: no, y deliberadamente no.** Se entrena *nuestra* arquitectura sobre *sus
  grafos*, "under a protocol we control rather than each paper's own" (`main.tex:539`). Sus
  modelos nunca corrieron. El manifiesto de CKSNP-GNN lo dice sin rodeos: *"the code is not
  used or trusted, only the data"*.
- **Su dato: sí, con procedencia pineada.** `sha256` y commit por matriz, y forma y número
  de positivos verificados contra lo que cada paper reporta
  (`hmdd_survey_protocol_verification.json`).
- **Su número headline: nunca se intentó reproducir.** Se toma como reportado. El paper no
  afirma en ninguna forma haberlo reproducido ni haberlo visto fallar.
- **Su piso: sí replica, y es la réplica de verdad.** Reportan comparadores sin entrenar en
  0.8960, 0.8565 y 0.9190; nuestras heurísticas, por otro método sobre las mismas matrices,
  dan 0.8842 y 0.8924. Eso es lo que hace interpretables sus propios márgenes.
- **OGB: reproducción exacta**, pero del leaderboard público, no del modelo de un paper.

Un revisor va a preguntar "¿reprodujeron sus números?". La respuesta es no, está declarada
al abrir §`sec:generalization`, y es defendible porque la pregunta que hace el paper es
otra. Por eso ningún highlight debe insinuar lo contrario.

---

## 2026-09-06 — La encuesta, doble-calificada contra las fuentes primarias

La encuesta de literatura se calificó por segunda vez a ciegas contra los papers originales.
El titular *"0 de 22 reportan un baseline model-free"* resultó **falso**: 6 de 21 sí lo
hacen, y lo despejan por 1.7–7.4 puntos sin comentarlo — un hallazgo más interesante que el
original, porque el problema deja de ser que nadie mire el piso y pasa a ser que nadie lea
su propio margen. La encuesta es n=21, no 22. Se adjudicaron los 14 desacuerdos entre
calificadores contra la fuente primaria, se le dio a D2 un valor de "no aplica", y se barrió
el repo por claims que las correcciones no habían alcanzado. Nuestro grafo bajó a "uno de
seis". El draft de BMC se retiró y el generador se repuntó al manuscrito vivo.
`69fa688`…`b42abd3`

---

## 2026-08-31 — Los Resultados, reordenados de lo general a lo particular

Los Resultados se reordenaron para abrir con el colapso de seis grafos en vez de con
nuestro grafo, y se añadió la figura del colapso cross-graph. El título se ensanchó a
"biomedical interaction graphs" al notar que el objeto anterior —miRNA–target— era el más
estrecho del paper: cinco de los seis grafos del claim principal son miRNA–enfermedad y dos
benchmarks son OGB. `dfa31fc`…`c487b71`

---

## 2026-08-22 — La hipótesis de densidad, refutada

La auditoría de topología sobre 7 papers de HMDD encontró que solo hay **5 grafos
distintos** (tres papers comparten una matriz). La hipótesis de que la densidad explicaba la
inflación se probó y **falló**; el mecanismo real son las columnas candidatas muertas. Se
añadieron el grid de protocolo model-free sobre todos los grafos, los grids entrenados para
los cinco grafos de la encuesta, y la Tabla 7 (el margen de discriminación bajo cada
protocolo). `0b8e511`…`d7cf13a`

---

## 2026-08-06 → 08-13 — Manuscrito JBI y validación externa

Arranca el draft de JBI. Se añade la auditoría ligera de OGB (baselines model-free sobre
ogbl-ddi y ogbl-ppa, donde las heurísticas reproducen el leaderboard exactamente) y el
spot-check de la encuesta de literatura. `3a43983`…`9c2707d`

---

## 2026-07-27 → 07-29 — Re-medición sobre el grafo arreglado

Todas las cifras headline se re-midieron sobre `data/graphs_v3fixed/` con 4 seeds. **Cada
claim de la auditoría sobrevive**, dentro de 1σ de su contraparte pre-fix — lo que es en sí
evidencia de que el hallazgo es sobre el *protocolo* y no sobre un grafo con bugs. Se
añadieron las cuatro celdas del grid cross-arquitectura (jobs 5849–5852; ver la entrada del
2026-09-07 sobre cómo se entrenaron), se arregló la selección de modelo en
`run_baselines.py` —seleccionar por `val_loss` guardaba un "mejor modelo" en nivel de azar—
y se añadió el control sin aprendizaje para clasificación de tipo celular.
`2c9fe06`…`a031c14`

---

## 2026-07-16 → 07-21 — Dos bugs de construcción de grafo

Se encontraron y arreglaron dos bugs (selección de genes por co-expresión, umbral de
expresión célula→gen), naciendo `graphs_v3fixed`. El protocolo transductivo se restauró
detrás de un flag explícito `edge_split: false` para poder re-medir la fila de referencia
"edges seen" sobre el grafo nuevo. Se hicieron *capaces de fallar* las dos verificaciones de
grafo — antes no podían. Se pre-registró el submuestreo pareado por densidad y se
registraron las cinco decisiones MS abiertas. `17d7dc7`…`b47999d`

---

## Antes del 2026-07-16

91 commits desde el 2026-05-28. La auditoría original corrió el 2026-07-13 y es la que
convirtió el proyecto de "un modelo de predicción de enlaces" en "una crítica de método":
ver `results/EVALUATION_AUDIT.md`, que la documenta entera con job IDs.

## 2026-11-16 — HiGLDP (ref. 17) con su propio código (job 4910)

Código (St0neWang/HiGLDP @ 9808ba8 = zip de Zenodo): clasificador de pares-nodo; los pares de prueba quedan aislados
en su grafo de pares, pero una de las cuatro redes de lncRNA es el GIP de la matriz completa (fuga por features);
negativos = sorteo uniforme fijo; main.py reporta el máximo AUROC de prueba en 200 épocas; 122 pares nunca se prueban.
Nota del bib y ‡ de la Tabla 3 aplicadas (e8909e8). MATLAB portado a numpy; env higldp_py310.
3 semillas × 5 folds (media):
- released (máx. prueba) 0.966 (última época 0.953) — reproduce 0.9696; piso 1.0 (input_echo: el GIP ve la prueba)
- ported (port numpy, matriz completa) 0.932 — el port no llega del todo (−3.4 pts; DAE estocástico)
- foldfeat (GIP solo con entrenamiento) 0.890 vs piso 0.905 (adamic_adar)
- validation (época por validación) 0.875 vs piso 0.903
- emparejados: enfermedad 0.627 vs piso 0.671; lncRNA 0.654 vs 0.651
Resultados en results/comparison/higldp_rerun.json (38b7f23).

## 2026-11-16 — MGCNSS (job 4875) y HLGNN-MDA hop 4 (job 4736) terminados

MGCNSS, 3 semillas × 5 folds (época elegida / última; piso): released 0.985/0.982 (reproduce 0.9874); índices
0.975; sin aristas de prueba 0.954/0.926 (0.909); GIP por fold 0.948/0.915 (0.909); validación 0.945/0.916 (0.906);
uniformes 0.871 (0.889); emparejados 0.522 (0.534) y 0.531 (0.524). Solo supera el piso contra sus propios
negativos (selector por distancia). JSON 1fad7a5. Nota del bib y ‡ propuestas, pendientes de aprobación.

HLGNN-MDA hop 4, 5 semillas: sus negativos 0.968 (piso 0.891) pero 0.783 con los mismos negativos orientados
(miRNA, enfermedad): a hop 4 el modelo aprende el orden del par (positivos miRNA-primero, negativos
enfermedad-primero, en sample_neg), un artefacto de ~19 pts; a hop 1 no (0.926 vs 0.924). Emparejados 0.500/0.513
(pisos 0.539/0.524). JSON d6cc68e.

## 2026-11-27 — GPS-DTI (ref. 18): código no disponible

El enlace de Disponibilidad de datos (github.com/xa-123955/GPS-DTI) da 404 (API de GitHub, 2026-11-27); el usuario
solo tiene GoMA-DTA, sin relación. Los siete archivos adicionales son docx/fig, sin código. Regla 2 de E4: excluido
(código no publicado). Texto releído (PMC12659342): modelo sin grafo (grafo molecular + secuencia), benchmarks de
DrugBAN/MolTrans/Tsubaki/DrugBank con negativos de sus curadores, 1–20× solo en el brazo COVID-19; comparadores
aprendidos (SVM, RF, GraphDTA, DeepConvDTI, TransformerCPI, MolTrans, HyperAttDTI, DrugBAN, CAT-DTI). La fila de la
Tabla 3 se sostiene; el annote dice "test-edge removal unclear" donde la tabla dice n/a†.

## 2026-11-27 — SaeGraphDTI (ref. 19): código leído

Repo SaltySugar-404/SaeGraphDTI @ 7c46710 (sin licencia). El texto dice que las redes D–D y T–T se construyen con un
subconjunto B de interacciones "para no inflar"; el código (utils.py) calcula la similitud topológica (Pearson de
filas) sobre interactions.csv = todas las interacciones. Además main.py duplica cada par en ambos sentidos ANTES
de barajar y partir en 5 folds: ~80% de los positivos de prueba son, invertidos, aristas y etiquetas de entrenamiento
(E 80.6%, GPCR 79.4%, IC 79.1%, Davis 80.4%; decoder simétrico, producto punto). E/GPCR/IC traen 286/811/210 pares
con ambas etiquetas. Las configuraciones publicadas son las de mejor F1 medio de prueba (load_best_configs). Última
época reportada. AUROC del artículo: E 0.926, GPCR 0.743, IC 0.854, Davis 0.947. E4: corrible (torch>=2.1.2,
PyG>=2.4) → rerun pendiente de DGX.
PENDIENTE (decisión del usuario 2026-11-27): SaeGraphDTI queda en espera hasta tener acceso a la DGX — nota del bib,
‡ de la Tabla 3 y rerun E4 (released / par en un solo fold / similitud solo con entrenamiento / validación /
emparejados, en E, GPCR, IC y Davis). El script del rerun todavía no está escrito.

## 2026-11-27 — DTI-MHAPR (ref. 20): código leído

Repo Yang06092/MHAPR-DTI @ e595e9b (MIT). get_data() construye el grafo HAN con TODAS las interacciones positivas
(edge_index_pos de d_t completo): los positivos de prueba son aristas de paso de mensajes. d_gs/t_gs son exactamente
el GIP de la matriz completa (max|diff| 1e-16, DC y FSL) y entran como features (media con la similitud de
secuencia). Negativos: torch.randint con reemplazo sobre todas las celdas cero, 1:1 (grados medios uniformes 2.7/1.3
vs positivos 7.6/15.8 en DC). Los embeddings que alimentan PCA+RF se guardan en la época de mejor AUROC de PRUEBA
(concat_same_m_d_all); el RF final se evalúa en el mismo fold. main.py publicado trae epochs=2 (el texto dice 500).
AUROC del artículo: DC 0.9950, FSL 0.9890. Fila de la Tabla 3 ("unclear", uniforme 1:1, FSI sin resultado) se
sostiene desde el texto. E4: corrible (torch 1.13.1, PyG 2.4) → rerun pendiente de DGX.
PENDIENTE (usuario 2026-11-27): DTI-MHAPR — nota del bib, ‡ y rerun E4 esperan a la DGX; script no escrito.

## 2026-11-27 — iNGNN-DTI (ref. 21): código leído, excluido de E4

Repo syan1992/iNGNN-DTI @ 06dd4f3 (sin licencia). Solo código: los folds (datasetDTI/*/5 fold/train|val|test*.csv),
los mapas de contacto de AlphaFold, los MSA y las features preentrenadas se leen de rutas del autor
(/home/yan/code/DTI/datasetDTI/...) y no están publicados → regla 2: excluido de E4. Lo que sí muestra el código:
la época se elige por AUROC de validación (correcto). Texto (PMC10957515): modelo sin grafo de asociaciones (n/a);
BIOSNAP con negativos aleatorios 1:1 de pares no vistos; Davis y KIBA etiquetados por umbral (desbalanceados,
1,506/28,550 y 22,729/95,525); 7:1:2, cinco corridas; comparadores DeepDTA, ML-DTI, MolTrans, DGraphDTA (entrenados).
AUROC 0.931 Davis, 0.934 BIOSNAP, 0.915 KIBA. El annote dice "test-edge removal unclear" (la tabla dice n/a†) y
"uniform 1:1" (solo vale para BIOSNAP).

## 2026-11-27 — E4 armado; revisión del manuscrito desde la Introducción

**Notas del bib y Tabla 3:** MGCNSS (nota reescrita, ‡ "no"), HLGNN-MDA (‡ y nota: a 4 saltos el modelo lee el orden
del par, 0.968 → 0.783), GPS-DTI (sin código, 404), iNGNN-DTI (nota y celda de negativos por conjunto). SaeGraphDTI y
DTI-MHAPR: código leído, nota/‡/rerun EN ESPERA de la DGX (decisión del usuario). ModulePred: código existe
(qdu-bioinfo/ModulePred), sin auditar.

**E4 propio (decisión del usuario):** las reejecuciones con el código de cada artículo salen de E3 y son E4
(§4.3, Tabla 10 compacta por dominio, 12 artículos). OGB pasa a E5 (§4.4), columnas vacías E6, fuentes E7, tipo
celular E8. Métodos §3.3: párrafo con reglas de inclusión, exclusiones (Orro, DGNMDA, GONNMDA, GPS-DTI, MEAHNE,
iNGNN-DTI), pasos comunes y cómo leer la columna emparejada (modelo tal como su código lo entrena). Tablas de
experimentos y de resultados, resumen, Discusión, Conclusión y Limitaciones (iv) actualizados a "twelve".
Apéndice B: párrafo de entrada + DiGAMN, HLGNN-MDA, MGCNSS, HiGLDP (Tablas B.9–B.12); CKSNP-GNN y HMCDA (B.7, B.8).
Resultado E4: 11/12 reproducen o superan su número (7 a <0.5 pts; HMCDA no); 11/12 códigos con una falla que el
texto no describe (NGCN limpio); corregidos: 4 bajo el piso, 4 a <1 pt, 4 arriba por 1.2–3.9 (MGCNSS con sus
propios negativos; −1.9 con uniformes); emparejados: ninguno más de 2.8 pts sobre su piso.

**Formato:** todas las tablas tenían [h!] y una atorada empujaba el resto tras las referencias (pp. 50–63);
ahora [!htbp] y cada tabla queda junto a su texto (61 pp.). Apéndice A: título "AUROC behind Figure 7", sin
texto (repetía el del cuerpo), con \FloatBarrier para que la Tabla A.1 no pase al Apéndice B.

**Revisión del texto:** Introducción (apertura, E4 en el resumen y en la contribución 3, "our own graph");
Related Work (§2.1 sin repetir la Intro; §2.2 reducida de 474 a 230 palabras, con la lectura del código de los
seis artículos de partición "limpia"; corregido "the seventh" → "the sixth"); Métodos (oración de la
"mismatch trap" que se había perdido dentro de un comentario %% y salía rota en el PDF; alcance de los datasets
con E4).

**Pendiente:** (1) cuatro cambios propuestos en Resultados sin aplicar: E4 "Twelve… release code that runs"
contradice a Métodos (son 14 con código que corre); E1 "no node types" es falso (los 5 externos son
miRNA–enfermedad); E6 0.9848 vs E3 0.9838 de MEAHNE (muestreadores distintos, sin aclarar); E5 sin oración de
entrada. (2) El dato de MGCNSS 0.9874 → 0.9437 (sus autores, selección de negativos solo en entrenamiento)
salió de §2.2 y ya no está en el manuscrito; propuesto llevarlo al Apéndice B. (3) Revisar Discusión y lo que
sigue. (4) Highlights sin E4. (5) Apéndice B en orden histórico, la Tabla 10 va por dominio. (6) Al volver la
DGX: SaeGraphDTI, DTI-MHAPR; luego ModulePred; actualizar la frase provisional de Métodos.

## 2026-12-05 — DGX con nuevas reglas; SaeGraphDTI y DTI-MHAPR en marcha

Acceso solo por `ssh login` (nodo usrvs); todo por SLURM. dgx_large es solo de administración. Nuestra cuenta:
dgx_small --qos=singlegpu (1 a100train por job, 32 CPU, 3 días; las 2 a100train las ocupa otro usuario →
QOSGrpGRES), --qos=cpu (64 CPU, 3 días, 2 jobs por usuario), --qos=interactivo (1g.20gb, solo srun --pty, 8 h).
El nodo ya tiene MIG (1g.10gb, 1g.20gb, 2g.20gb, 3g.40gb, 4g.40gb) pero esos slices son de la QOS servicio;
pedir al administrador acceso sbatch a un slice (p. ej. 3g.40gb) o más jobs en la QOS cpu. Ya no existe
/shared/apps/.../conda.sh: los scripts nuevos llaman al Python de cada entorno por ruta.

SaeGraphDTI: venv saegraph_py310 (torch 2.1.2 cu121, PyG 2.4.0, selfies); analysis/saegraphdti_rerun.py (prep y
report, mirna_ms) + saegraphdti_rerun_run.py; training/slurm_saegraphdti_rerun.sh (faa1e7e). Pasos: released,
pairsplit, foldsim, validation (+ emparejados). Smoke 6273 OK (IC: released piso input_echo 0.849; pairsplit
0.794 Adamic–Adar; emparejados con piso alto ~0.87–0.88, revisar). Corrida completa: 6274 (IC, E, cpu),
6275 (GPCR, cpu), 6276 (DAVIS, GPU, en cola; 10,000 épocas no caben en CPU).

DTI-MHAPR: venv mhapr_py310 (torch 1.13.1 cu117, PyG 2.4.0); datos .rar extraídos localmente y copiados a
external_code/MHAPR-DTI/data_{DC,FSL}; analysis/mhapr_rerun.py + training/slurm_mhapr_rerun.sh (6ceca95), QOS cpu.
Pasos: released, leakfree, validation (+ emparejados). 500 épocas (main.py trae 2), RF con semilla. Smoke 6277 en
cola (QOSMaxJobsPerUserLimit). Limpieza: JSON duplicados borrados en la DGX (md5 iguales).
Siguiente: al terminar, reportar, nota del bib + ‡ de ambos, filas 13–14 de E4; luego Discusión del manuscrito.

## 2026-12-07 — ModulePred excluido de E4; HiGLDP con 10 semillas del autoencoder

ModulePred (qdu-bioinfo/ModulePred @ 434b0e4, sin licencia; PMC11549817): el texto reporta AUROC 0.834 por CV de 10
folds sobre 130,820 asociaciones, 50 negativos por positivo, 10 épocas. El código publicado solo trae el script de
caso de estudio (Disease_gene_prediction/disease_gene_prediction.py), que entrena con TODAS las asociaciones y
puntúa enfermedades de data/target_diseases.csv; no evalúa. Las funciones de CV de utility/function_set.py
(get_graph(i), get_features(i), get_neg_samples(i)) leen data/DGN/KFold_i/..., que no se publica, y no hay script
que las llame; Input/neg_sample_num.csv (que el script necesita) tampoco está. Las features node2vec se calculan
sobre all_node_edge_num.txt, que incluye todas las asociaciones enfermedad–gen. → Regla 2: excluido (entradas y
driver de CV no publicados). E4 queda en 14 artículos (12 + SaeGraphDTI + DTI-MHAPR).

HiGLDP: slurm_higldp_rerun.sh adaptado a la política nueva (c1f54a7); job 6286 (GPU, en cola) corre el paso
"ported" con 10 semillas más (3–12) en results/higldp_daeseeds → higldp_rerun_daeseeds.json, para ver si el 0.966
publicado cae dentro de la variación del autoencoder sin semilla (port: 0.932 ± 0.019 con 3 semillas).

Corriendo: 6281 SaeGraphDTI Davis (GPU), 6285 DTI-MHAPR completo (cpu). SaeGraphDTI IC/E/GPCR listos
(corregido IC 0.840 vs 0.785, E 0.844 vs 0.801, GPCR 0.677 vs 0.644; emparejados +1.0 a +3.0 sobre el piso): el
primero con margen claro tras la corrección; obliga a reescribir los máximos de E4 ("1.2 to 3.9", "2.8").
Pendiente: paso SaeGraphDTI entrenado con negativos emparejados (no aplicado); control de kmerPMTF (no diseñado).

## 2026-12-07 (noche) — DTI-MHAPR y HiGLDP terminados; revisión del manuscrito (Related Work → Methods)

**DTI-MHAPR (job 6285, COMPLETED, 3 semillas × 5 folds, 500 épocas)** → results/comparison/mhapr_rerun.json
(han_test = su conjunto de test tal como lo puntúa su código):

| datos | publicado-como-liberado | sin fuga (piso) | validación (piso) | emparejado fila / col (pisos) |
|---|---|---|---|---|
| DC  | 0.995 (piso 1.0) | 0.884 (0.885) | 0.876 (0.880) | 0.663 / 0.653 (0.745 / 0.732) |
| FSL | 0.994 (piso 1.0) | 0.889 (0.869) | 0.882 (0.864) | 0.683 / 0.650 (0.744 / 0.713) |

Corregido: DC en el piso, FSL +1.8 sobre el piso; con negativos emparejados cae 6–8 puntos POR DEBAJO del piso.

**HiGLDP 10 semillas del autoencoder (job 6286, COMPLETED)** → results/comparison/higldp_rerun_daeseeds.json:
paso "ported", 10 semillas × 5 folds: 0.924 ± 0.015 (máx sobre épocas de test); media por semilla 0.907–0.943
(sd 0.010); mejor fold individual 0.953. El 0.9696 publicado queda FUERA de la variación del autoencoder
→ la diferencia con el paper no se explica por la semilla del DAE.

**Sigue corriendo:** 6281 SaeGraphDTI Davis (GPU, ~2.5 h al cierre). Al terminar: copiar saegraphdti_rerun.json.

**Manuscrito (commits 939ae52 → 8ff915d):** encuesta movida de Related Work a Methods (tabla por artículo
reemplazada por tabla de conteos tab:literature_survey; codificación por artículo en
results/literature_survey_final.tsv); quitado el subtítulo 2.1 y la Tabla 1 (pitfalls; sus precedentes de
baseline sin modelo pasan al texto); Tabla 2 con tabularx dentro del margen; leyenda de la Figura 2 acortada.
PDF compila sin errores (58 pp).

**Pendiente para mañana:**
1. Integrar en E4 (Tabla 10, Apéndice B, Methods) SaeGraphDTI y DTI-MHAPR → 14 artículos; reescribir los
   máximos de E4 ("1.2 to 3.9", "none ... more than 2.8"), abstract, contribución 4, conclusión, conteos
   ("twelve" → 14) y la frase texto–código; ModulePred a la lista de excluidos con su razón.
2. HiGLDP: añadir el resultado de las 10 semillas al párrafo/tabla de HiGLDP (Apéndice B).
3. Tablas que aún se salen del margen (protocol arms, heuristics, model-free baselines, checklist, B.1, B.4,
   B.7, B.8, B.12, protocheck C) y párrafo cerca de la línea 345 de main.tex.
4. Seguir la revisión del manuscrito con la Discusión.
5. Opcional: que los jobs SLURM fallen visiblemente si Python falla (los grep ocultan el error).

## 2026-12-08 — SaeGraphDTI Davis terminado (job 6281, 5 h 21 min)

results/comparison/saegraphdti_rerun.json ahora trae los 4 conjuntos (3 semillas × 5 folds). Davis: como liberado
0.949 (piso 0.979, fuga), pairsplit 0.918, foldsim 0.902, validación 0.898 (piso 0.858, +4.0), emparejados
0.764 / 0.746 (pisos 0.634 / 0.623, +12–13). Ojo: en Davis los negativos emparejados se sacan de sus negativos
MEDIDOS (la matriz está completa), no de pares desconocidos; el margen grande es contra no-unión medida y debe
decirse así en el texto. SaeGraphDTI queda como el artículo con margen más claro de E4.
Siguiente: integrar SaeGraphDTI y DTI-MHAPR en E4 (lista de pendientes de 2026-12-07 noche).

---

## 2026-12-11/12 — Revisión del manuscrito: recorte, vocabulario y estructura de Métodos y Resultados

**Cambio de alcance.** El recorte a 6,000 palabras pasó de diferido a trabajo activo. El cuerpo
bajó de 7,744 a ~6,530 palabras y de 62 a 61 páginas; el abstract está en 298 de 300. Siguen
sobrando ~530. Los dos bloques grandes sin tocar son protocheck (718) y la Introducción (647).

**Dimensiones de los datos de E4, leídas en el DGX** (`ssh login`, solo lecturas sobre
`/raid/home/umoya/scripts/external_code/`). Dos hechos que no sabíamos:

- **HGDTI, NGCN y el benchmark DC de DTI-MHAPR son la misma matriz**: 708 fármacos × 1,512
  proteínas, 1,923 interacciones, la de DTINet. Tres de los catorce artículos de E4 comparten un
  dataset, igual que otros tres comparten la HMDD canónica.
- **HMCDA**: su hoja circRNA–enfermedad tiene 2,160 renglones pero **2,007 pares distintos**. Es la
  duplicación que su rerun ya corregía; el conteo nunca se había establecido. En las tablas va 2,007.
- Davis tiene **28.4 %** de densidad contra 0.9–3.0 % de los tres conjuntos de Yamanishi: es la
  medición detrás de «fully labelled» y del porqué su columna matched no es comparable.

Las veinte filas por artículo están en la tabla nueva del Apéndice B; la Tabla 1 lleva solo un bloque
resumido de cuatro renglones por dominio.

**Patrón encontrado y corregido: definiciones donde las dejó una versión anterior.** Siete casos, la
mayoría detectados por el usuario leyendo:

| Término | Qué pasaba | Dónde quedó |
|---|---|---|
| `external matrices` | Etiqueta falsa: nuestro grafo también viene de fuentes públicas. Cuatro nombres para el mismo conjunto | `surveyed matrices`, acuñado en §3.1 |
| `our model` / `our architecture` | Tres nombres para lo entrenado, junto a 18 usos de `our graph` para el dato | `our graph` = dato, `our architecture` = modelo |
| `candidate column` | Definido en §3.1 y **redefinido** al abrir E6 | §3.2, con `empty`; glosado en la contribución 2 |
| `Empty` / `Gini` | Definidos en §3.1, columnas en la Tabla 9 | Caption; **Gini pasó a Métodos como Ec. 1** |
| `transductive edge leakage` | Nota terminológica suelta; nada decía que nombra la condición «edges seen» | §3.2, atado al protocolo convencional |
| `protocol grid` | Estructura definida en §3.2 **sin nombre**; seis variantes en circulación | Acuñado en §3.2; se conservan `headline` y `model-free` como las dos instancias |
| piso / heurísticas | §3.3 decía «son lo que se corre en E2, E3, E5 y E6», que **enunciaba la conflación** | Dos trabajos: *floor* (E1, E3–E5, E7) y *stand-in* (E2, E6) |

**La métrica implícita.** Tres tablas no decían qué miden: la 6 (AUROC), la 8 (AUROC en los catorce
renglones, verificado uno por uno) y E5, donde el piso es **Hits@K y no AUROC** —§3.3 lo dice una vez y
ni §4.4 ni la Tabla 5 lo repetían—. Corregido en los tres.

**Reestructura de Métodos.** El orden era datos → protocolo → experimentos → instrumentos, así que el
lector encontraba «las cuatro heurísticas» en §3.3 antes de que §3.4 dijera qué es una heurística.
Ahora es **datos → protocolo → instrumentos → experimentos**, con la tabla de experimentos cerrando
Métodos justo antes de Resultados. La encuesta de 21 artículos volvió a Related Work.

**Material eliminado por decisión del autor**, con lo que el paper ya no dice:

- La Figura 3 (colapso en seis grafos): era un subconjunto estricto de la Tabla 6, que además tiene los
  pisos y los márgenes. Se perdió la imagen del colapso; los números están todos en la tabla.
- Que nuestro grafo **no es un caso atípico** (+0.359 dentro del rango). Solo se puede inferir ya de los
  renglones de la Tabla 6.
- El párrafo de la asimetría de discriminación. Su hallazgo —que con el protocolo convencional un
  modelo entrenado y un conteo de grados son indistinguibles, margen entre −0.63 y +0.33 puntos, y el
  corregido los separa por 7.0–10.7— **se reinstaló en una oración en la Discusión**. Lo que sí quedó
  fuera: la anomalía de nuestro grafo (margen que se cierra de +0.053 a +0.036) y que la hipótesis de
  memorización se probó y quedó refutada.

**Lección operativa.** Al reemplazar un bloque de §4.5 borré sin darme cuenta la línea `\input` de la
Tabla 9. Las verificaciones pasaron —0 referencias indefinidas— porque el `.aux` de la corrida anterior
todavía tenía la etiqueta. Lo delató que el conteo de palabras subió cuando debía bajar. **Cuando una
edición borra un bloque, reconstruir desde cero** (`rm -f main.aux main.log ...`) antes de confiar en
los chequeos.

**Pendiente.** No se ha hecho push: 70+ commits locales en `feat/lp-audit`. Siguen los bloques
`[STAGE / TODO]` de CRediT, financiamiento, agradecimientos y ética, que **se imprimen literalmente en
el PDF**, más `TODO city` en la afiliación del IIEG y los DOI de Zenodo. La Tabla 5 es donde se acumulan
los desajustes al editar Resultados —hoy E2 quedó describiendo una oración que ya no existía—: conviene
re-verificarla entera antes de enviar.

## 2026-12-17 — Redacción de Intro y Abstract; tabla vieja de la encuesta eliminada

Commit `875b963`, ya en `origin/feat/lp-audit` (el push incluyó los commits pendientes).

**Correcciones de redacción y coherencia.**

- Abstract, highlight 3 y Statement of Significance: el límite de 3.0 puntos sobre el piso vale **sobre
  pares desconocidos** (SaeGraphDTI en Davis queda 12.3–13.0 puntos arriba).
- El 0.30–0.45 del muestreo de negativos son **puntos de AUROC** (de una pérdida de 0.34–0.46), no una
  fracción.
- Intro: «most of these papers do not apply them» (6 de los 21 sí reportan baseline); frase del tercer
  gap separada; contribución 2 sin guiones largos; «codes» → «codebases».
- Objective: «prevent» → «detect».
- Se añadió al final de la Introducción un párrafo breve con la organización del artículo.

**Tabla vieja.** Se borró `table3_literature_survey.tex` y su generador en
`analysis/make_manuscript_tables.py` (no se ejecutó el script; solo se revisó la sintaxis).
`tab:literature_survey` queda solo en `table_survey_counts.tex`.

**Pendiente.** Guiones largos en Métodos; recontar palabras del cuerpo (estimado 5,925 de 6,000, no
recontado); revisar el PDF completo con figuras (la compilación de prueba se hizo en una copia sin ellas).

## 2026-12-19 — Revisión completa del cuerpo; tres tablas al suplemento; versión etiquetada para coautores

Rama `feat/lp-audit`, hasta `bd1f857`, todo en `origin`. Etiqueta **`jbi-review-2026-12-19`** sobre
`4dcac24`: es el PDF que se reparte a los coautores.

**Se terminó la revisión sección por sección** (4.3 → Conclusión, más la Discusión entera). El cuerpo
quedó en **4,994 de 6,000 palabras**, 33 páginas, abstract 298 de 300, Statement of Significance 149 de
150 (las 149 son prosa; los cuatro encabezados de la revista no son texto nuestro). El criterio en cada
sección fue el mismo: quitar lo que ya dicen las tablas, los pies o la Introducción, y conservar lo que
no vive en ningún otro lado.

**Cambio de alcance del día: los apéndices.** Releyendo la guía de autores, el límite dice
*«The total number of figures and tables <=8»*, sin exceptuar apéndices, y la propia guía numera las
tablas de apéndice como «Table A.1». La lectura segura es que estábamos en **11, no en 8**. La salida es
*supplementary material*, que la guía trata como categoría aparte. Se creó
`manuscript/jbi/supplementary.tex` (+ `compile_supplementary.sh`, sin `latexmk`) con tres tablas:

| | Era | Qué sostiene |
|---|---|---|
| S1 | Apéndice A, rejilla de arquitecturas | controles sin entrenar de 4.6, limitación (i), pie de Figura 2 |
| S2 | Apéndice D, siete evaluaciones auditadas | el «seis de siete» que encabeza 4.7 |
| S3 | Apéndice B, datos de los 14 papers de E4 | §3.4 y el pie de la Tabla 1 |

Queda **un solo apéndice**, el del muestreador y el ruido de etiqueta, que no tiene tabla.

**Corrección a mi propia propuesta.** Había propuesto borrar el apéndice B dejando un puntero al
repositorio. Al verificarlo antes de escribirlo, resultó falso: `analysis/E4_RERUNS.md` registra fuente,
commit, licencia y parches de cada rerun, pero **no los datos sobre los que corre cada paper**. Por eso
esa tabla está en el suplemento (S3) y no borrada. Las dos definiciones que sí hacían falta para leer la
Tabla 5 —que los pasos son acumulativos y cómo se calcula cada piso— se movieron a §3.4.

**Decisión del usuario sobre 4.7.** Las siete auditorías de trabajo publicado estaban solo en el
apéndice, alcanzables desde una línea de la Discusión. Pasan al **frente** de la sección («B más
importante que ese texto»): la verificación de aristas falla en **seis de los siete** donde el escenario
incluye los archivos del encoder, y el único que pasa, NGCN, es el único paper al que E4 no le registra
defecto. Dos caminos independientes que coinciden. La fila E8 de la Tabla 2 y el abstract se
actualizaron en consecuencia.

**Título.** `The Protocol, Not the Model: Evaluation Bias Inflates...` →
**`Compounded Evaluation Inflation in Link Prediction on Biomedical Interaction Graphs`**. Tres razones:
era el mismo registro de titular que acabábamos de quitar de los títulos de sección; *«evaluation bias»*
no es vocabulario del artículo, que dice *inflation* de principio a fin; y el título no llevaba lo único
que es nuestro, el carácter compuesto.

**Terminología: «coding» fuera.** El cuerpo usa *code* catorce veces para código fuente, incluido un
experimento entero que lo corre, así que *«Coding 21 such papers»* se leía como que habíamos corrido el
suyo. Los tres usos (Introducción, limitación (vii), Data availability) pasaron a *two-rater reading*.
El kappa se queda en la limitación.

**Limitaciones: de párrafo corrido a lista.** Diez incisos con `\label`/`\ref` reales. El inciso que era
(iv) eran **cuatro limitaciones apiladas** en 140 palabras, incluido el escenario de kmerPMTF que
contradice nuestra lectura, sepultado al final; ahora son tres incisos. Se borró el de miRDB (el hecho
sobrevive en el del ruido de etiqueta, que lo necesita) y se reescribieron los dos últimos, que decían
«the margin widens» y «the conventional arm moves more than the encoder's view» sin decir contra qué.

**Error introducido y corregido.** Al reescribir la Conclusión se eliminó su última mención del margen
de 3.6 puntos, que era la única del cuerpo; quedó citado dos veces en las limitaciones **sin estar
definido en ninguna parte**. Ahora el inciso (ii) lo define y lo traza: última columna de la Tabla 3,
0.6276 contra un piso de 0.5912.

**Financiamiento resuelto.** SECIHTI, a través de la beca del SNII de U. Moya Sánchez, **sin número de
premio** (decisión del usuario). Elsevier distingue declaración y agradecimiento: SECIHTI estaba solo en
el segundo.

**Entregables nuevos.**
- `manuscript/jbi/REVISION_COAUTORES.md`: guía de revisión, con el foco de cada coautor según su CRediT,
  seis aspectos, las decisiones que no conviene reabrir y las tres anomalías abiertas.
- `manuscript/jbi/divulgacion/index.html`: página de divulgación para el equipo clínico, con un
  interruptor convencional/corregida que mueve medidor, red, cartas y barras a la vez. Artefacto en
  claude.ai. Al armarla **se mezclaron dos celdas de la Tabla 3** (el 0.871 del grado del gen con
  aristas retenidas junto al 0.9867 del brazo convencional, cuyo piso es 0.9336); se detectó al verificar
  las restas y se corrigió antes de crearla.

**Lección operativa.** Un script de edición cortó `main.tex` por el índice del **primer** `\FloatBarrier`
del documento (línea 322), no el de la sección que se editaba, y duplicó un bloque entero: el PDF pasó a
50 páginas y el cuerpo a 8,562 palabras. Lo delató el conteo, no la compilación, que terminó en éxito.
**Anclar los reemplazos en texto exacto con `assert s.count(a)==1`, nunca en `s.index()` de un token que
se repite.** Se revirtió y se rehizo; nada de eso llegó a un commit.

**Pendiente.** DOIs de Zenodo y etiqueta de release para *Data availability* (sigue el bloque
`[STAGE]` con las URLs de GitHub); octavo autor con su CRediT; registrar la verificación de
`hu2020hgt` en `references_review.csv`; decidir si `audit_result/` y `author_guiade/` entran al
repositorio. Fusionar a `main` se pospuso a propósito hasta el envío: la rama va 455 commits adelante.

## 2026-12-23 — Respuesta a la revisión de coautores (metodología y software)

Los cinco puntos se verificaron contra el código y contra protocheck 0.2.0; los cinco eran reales y
ninguno cambia un número, una tabla ni una figura (`6c054cb`).

- **Aristas de supervisión.** El 30% vuelve a la vista del encoder en los cinco grafos externos
  (`train_survey_bipartite.py:176`), pero no en el nuestro (`train.py:294`). Methods ahora dice ambas cosas.
- **Muestreador uniforme.** Mantiene fija la fuente en los externos y en protocheck, pero no en el brazo
  convencional de nuestro grafo. Se declara; ese brazo no se volvió a correr.
- **E4 y E8.** El margen corregido más ancho es el de SaeGraphDTI (+5.5, IC), no el de MGCNSS (+3.9). La
  frase sobre márgenes por fold ahora nombra sus dos excepciones, NGCN 1:10 y NIMGSA corregido.

Se agregó `REPRODUCTION.md`, que lleva cada experimento E1–E8 a su script, semillas y tabla (`fdb5b44`).

## 2026-12-27 — Respuesta a la revisión previa al envío

Contestada punto por punto en `review/RECOMENDACIONES.md` (sin versionar) (`3aaf9fc`).

- **E7:** la superaditividad ya tiene definición y número, `I = B + C - A - D` = +0.120 AUROC en nuestro
  grafo y +0.067 a +0.091 en los cinco externos (Tabla S4, `analysis/interaction_contrast.py`).
  **En escala logit se invierte en D1 y D6**, así que se afirma solo en escala AUROC.
- El tercer highlight ya no dice que los catorce papers superan su piso: nueve quedan en él o debajo.
- El +0.045 de MGCNSS pasa a guion, porque sus celdas emparejadas nunca se corrieron.
- Aiyappa et al. se cita como ICML 2025; nueva Tabla S5 con repositorio, commit, licencia y fidelidad.

## 2026-12-29 — Abstract frase por frase

- **«Compounded» es la caída conjunta, no una afirmación de independencia** (`5a60353`).
- La limitación (vii) reporta los cuatro acuerdos entre evaluadores, no solo dos; las correlaciones de E6
  se declaran exploratorias (`b9874ad`).
- **La inflación de los grafos externos es casi toda del muestreador:** retener aristas cuesta ahí
  0.007–0.024 por sí solo, y 0.087–0.105 con negativos emparejados (`03ea64f`).
- Se añade qué heurística gana según el muestreador, con D1 como excepción (`bb3ced2`).
- **El piso sin modelo se define una sola vez en el abstract, en Methods, y E2 sale de él:** las mismas
  heurísticas aparecían en dos papeles distintos (`b41c439`).
- Sale del abstract «trece de los catorce códigos…», por decisión del autor. Sigue en la contribución 4,
  en E4, en la Discusión y en la Conclusión (`665942a`).

## 2026-12-30 — Reducción del texto

**Objetivo del autor: reducir el texto.** El cuerpo había quedado en 4,994 palabras el 19-dic y volvió a
crecer al contestar las dos revisiones; el último conteo registrado es 5,929 sin pies de figura y 6,107
con ellos. La guía de JBI no aclara si los pies cuentan.

- El autor quitó «no false alarm» del abstract; el dato sigue en la contribución 6 y en E8. Se
  corrigió el «with» que quedó suelto.
- **Cinco recortes en el cuerpo, 233 palabras menos** (unas 5,700 sin pies de figura, 5,875 con ellos; PDF
  de 35 a 34 páginas): segundo párrafo de la Conclusión condensado; fuera el párrafo «The inflation tracks
  the protocol…» de la Discusión, la limitación (x), la entrada de Resultados y el mapa de secciones de la
  Introducción. Todo repetía E1, E7 o §3.2. La cita de *shortcut learning* pasó a E7.

**Pendiente.** Seguir recortando si se quiere (§3.2 y E7 son las más largas); DOIs de Zenodo y etiqueta de release (el bloque `[STAGE]` de *Data
availability* se imprime en el PDF); octavo autor con su CRediT; `hu2020hgt` en `references_review.csv`;
decidir si `review/`, `audit_result/` y `author_guiade/` entran al repositorio.

## 2026-12-30 — Revisión de la introducción, las tablas y los métodos de JBI

- La introducción pasa de seis contribuciones a cuatro. La primera reúne la cuantificación,
  la interacción superaditiva y el análisis de los baselines. El Statement of Significance
  destaca esa interacción y limita los 3.0 puntos de AUROC a los pares desconocidos.
- La tabla 1 distribuye D1 y D2 en varias líneas para ampliar la letra.
- En Related work se cambió «outside this subfield» por «outside biomedical fields»,
  lo que amplía el alcance de la afirmación.
- Se acortó Our graph y se retiró del párrafo la referencia directa a
  `data/03_build_graph/build_heterograph.py`. Data availability conserva la descripción
  del repositorio de análisis.
