#!/bin/bash
# =============================================================================
# slurm_mhapr_rerun.sh -- DTI-MHAPR's own released code, as released and corrected step by step
# (analysis/mhapr_rerun.py; BITACORA 2026-12-05).
#
# DTI-MHAPR (github.com/Yang06092/MHAPR-DTI @ e595e9b, MIT) is cloned into
# /raid/home/$USER/scripts/external_code/MHAPR-DTI, with data_DC.rar / data_FSL.rar extracted next to it (no rar
# tool on the cluster: extracted elsewhere and copied). Its code pins PyTorch 1.13.1 and PyG 2.4.0: venv
# /raid/home/$USER/.venvs/mhapr_py310. The report (protocheck) runs in the mirna_ms conda env.
# The model is small (about 2,200 nodes): CPU QOS by default; for a GPU run pass --qos=singlegpu
# --gres=gpu:a100train:1 (the code pins device = cpu in globel_args.py, so a GPU would not be used anyway).
#
# Usage: sbatch training/slurm_mhapr_rerun.sh        (EPOCHS=4 SEEDS=521 DATASETS=DC for a smoke test)
# =============================================================================
#SBATCH --job-name=mhapr
#SBATCH --partition=dgx_small
#SBATCH --qos=cpu
#SBATCH --cpus-per-task=48
#SBATCH --mem=96gb
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/mhapr_rerun_%j.out

set -euo pipefail
P="/raid/home/${USER}/scripts/microRNA_project"
cd "$P"
mkdir -p logs results/comparison
R="/raid/home/${USER}/scripts/external_code/MHAPR-DTI"
W="$P/results/mhapr_work"
mkdir -p "$W"
[ "$(git -C "$R" rev-parse --short HEAD)" = "e595e9b" ] || { echo "MHAPR-DTI not at e595e9b"; exit 1; }
PY_MS="/raid/home/${USER}/.conda/envs/mirna_ms/bin/python"
PY_MH="/raid/home/${USER}/.venvs/mhapr_py310/bin/python"
EPOCHS="${EPOCHS:-500}"
SEEDS="${SEEDS:-521 1 2}"              # 521 = their main.py seed
DATASETS="${DATASETS:-DC FSL}"
PAR="${PAR:-9}"
SMOKE=""; [ "$EPOCHS" -lt 500 ] && SMOKE="--smoke"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONNOUSERSITE=1

{
  for d in $DATASETS; do for s in $SEEDS; do for st in released leakfree validation; do
    echo "$d $s $st"; done; done; done
} | xargs -P "$PAR" -L 1 bash -c '"'"$PY_MH"'" -W ignore analysis/mhapr_rerun.py --run --repo "'"$R"'" \
      --work "'"$W"'" --dataset "$0" --seed "$1" --step "$2" --epochs "'"$EPOCHS"'" 2>&1 \
      | grep --line-buffered -E "fold|Error|Trace|error"'
"$PY_MS" analysis/mhapr_rerun.py --report --work "$W" $SMOKE 2>&1 | grep -v -E "UserWarning|warnings.warn"
echo "Done: $(date)"
