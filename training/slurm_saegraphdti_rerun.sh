#!/bin/bash
# =============================================================================
# slurm_saegraphdti_rerun.sh -- SaeGraphDTI's own released code, as released and corrected step by step
# (analysis/saegraphdti_rerun.py + analysis/saegraphdti_rerun_run.py; BITACORA 2026-12-05).
#
# SaeGraphDTI (github.com/SaltySugar-404/SaeGraphDTI @ 7c46710, no licence) is not vendored: it is cloned into
# /raid/home/$USER/scripts/external_code/SaeGraphDTI. Its code needs PyTorch >= 2.1.2, PyG >= 2.4 and selfies
# (README): venv /raid/home/$USER/.venvs/saegraph_py310 (torch 2.1.2+cu121, PyG 2.4.0). protocheck and the
# matched sampler run in the mirna_ms conda env. Interpreters are called by path (no conda activate).
#
# Cluster policy since 2026-12: dgx_large is admin-only; GPU jobs use dgx_small --qos=singlegpu with one
# a100train. For a CPU-only run: sbatch --qos=cpu --gres=none training/slurm_saegraphdti_rerun.sh
#
# Usage: sbatch training/slurm_saegraphdti_rerun.sh   (EPOCHS=5 SEEDS=0 DATASETS=IC for a smoke test)
# =============================================================================
#SBATCH --job-name=saegraph
#SBATCH --partition=dgx_small
#SBATCH --qos=singlegpu
#SBATCH --gres=gpu:a100train:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64gb
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/saegraphdti_rerun_%j.out

set -euo pipefail
P="/raid/home/${USER}/scripts/microRNA_project"
cd "$P"
mkdir -p logs results/comparison
R="/raid/home/${USER}/scripts/external_code/SaeGraphDTI"
W="$P/results/saegraphdti_work"
mkdir -p "$W"
[ "$(git -C "$R" rev-parse --short HEAD)" = "7c46710" ] || { echo "SaeGraphDTI not at 7c46710"; exit 1; }
PY_MS="/raid/home/${USER}/.conda/envs/mirna_ms/bin/python"
PY_SAE="/raid/home/${USER}/.venvs/saegraph_py310/bin/python"
EPOCHS="${EPOCHS:-0}"                  # 0 = each dataset's shipped configuration
SEEDS="${SEEDS:-0 1 2}"                 # 0 = their main.py seed
DATASETS="${DATASETS:-IC E GPCR DAVIS}"
PAR="${PAR:-4}"
SMOKE=""; [ "$EPOCHS" -gt 0 ] && SMOKE="--smoke"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONNOUSERSITE=1

for d in $DATASETS; do for s in $SEEDS; do
  "$PY_MS" analysis/saegraphdti_rerun.py --prep --repo "$R" --work "$W" --dataset "$d" --seed "$s"
done; done
{
  for d in $DATASETS; do for s in $SEEDS; do for st in released pairsplit foldsim validation; do
    echo "$d $s $st"; done; done; done
} | xargs -P "$PAR" -L 1 bash -c '"'"$PY_SAE"'" -W ignore analysis/saegraphdti_rerun_run.py --repo "'"$R"'" \
      --work "'"$W"'" --dataset "$0" --seed "$1" --step "$2" --epochs "'"$EPOCHS"'" 2>&1 \
      | grep --line-buffered -E "fold|Error|Trace|error"'
"$PY_MS" analysis/saegraphdti_rerun.py --report --repo "$R" --work "$W" $SMOKE 2>&1 | grep -v -E "UserWarning|warnings.warn"
echo "Done: $(date)"
