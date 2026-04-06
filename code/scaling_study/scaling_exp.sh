#!/bin/bash
# run_experiment.sh
# Submits finetune + eval jobs to SLURM for all Pythia models.
#
# Job graph per model:
#   [base-eval ×3] (no dependency)
#   [finetune]  →  [ft-eval ×3]

set -e

# ── Cluster configuration — edit these before submitting ─────────────────────
PARTITION="my_node"   # SLURM partition to submit jobs to
CONDA_ENV="my_env"        # Conda environment with all project dependencies
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${SCRIPT_DIR}/.."        # code/  — where train.py / eval.py / data.py live
REPO_ROOT="${SCRIPT_DIR}/../.."    # repo root
LOG_DIR="${CODE_DIR}/logs"
RESULTS_DIR="${REPO_ROOT}/results"
mkdir -p "$LOG_DIR" "$RESULTS_DIR"

TRAIN_DATASET="gsm8k-train"
EVAL_DATASETS=("gsm8k-train" "gsm8k-test" "gsm-symbolic-test")
SUBSET=1000
SEED=42

# Models to run. Leave empty to use all models defined in models.json.
# Small models only:  SELECTED_MODELS=("pythia-70m" "pythia-160m" "pythia-410m")
# Single model:       SELECTED_MODELS=("pythia-6.9b")
# All models:         SELECTED_MODELS=()
SELECTED_MODELS=()

META_FILE="${CODE_DIR}/models.json"
if [[ ! -f "$META_FILE" ]]; then
    echo "models.json not found — run 'python -c \"import model\"' in ${CODE_DIR} to generate it." >&2
    exit 1
fi

declare -A GPU
declare -A FINETUNE_TIME
declare -A EVAL_TIME
MODELS=()

while IFS= read -r key; do
    GPU["$key"]=$(jq -r ".\"${key}\".gpu" "$META_FILE")
    FINETUNE_TIME["$key"]=$(jq -r ".\"${key}\".finetune_time" "$META_FILE")
    EVAL_TIME["$key"]=$(jq -r ".\"${key}\".eval_time" "$META_FILE")
done < <(jq -r 'keys[]' "$META_FILE")

if [[ ${#SELECTED_MODELS[@]} -eq 0 ]]; then
    mapfile -t MODELS < <(jq -r 'keys[]' "$META_FILE")
else
    for m in "${SELECTED_MODELS[@]}"; do
        if [[ -z "${GPU[$m]+_}" ]]; then
            echo "Unknown model '${m}' — not found in ${META_FILE}" >&2
            exit 1
        fi
    done
    MODELS=("${SELECTED_MODELS[@]}")
fi

echo "Submitting jobs for: ${MODELS[*]}"
echo ""

for model in "${MODELS[@]}"; do
    gpu="${GPU[$model]}"
    ft_time="${FINETUNE_TIME[$model]}"
    eval_time="${EVAL_TIME[$model]}"

    # ── Finetune job ──────────────────────────────────────────────────────────
    ft_job_id=$(sbatch --parsable << EOF
#!/bin/bash
#SBATCH --job-name=ft-${model}
#SBATCH --partition=${PARTITION}
#SBATCH --gres=gpu:${gpu}:1
#SBATCH --time=${ft_time}
#SBATCH --output=${LOG_DIR}/ft-${model}-%j.out
#SBATCH --error=${LOG_DIR}/ft-${model}-%j.err

source ~/.bashrc
conda activate ${CONDA_ENV}
cd ${CODE_DIR}

python train.py --model ${model} --dataset ${TRAIN_DATASET}
EOF
)
    echo "[${model}] finetune job submitted: ${ft_job_id}"

    # ── Base eval jobs (no dependency) ────────────────────────────────────────
    for eval_ds in "${EVAL_DATASETS[@]}"; do
        base_job_id=$(sbatch --parsable << EOF
#!/bin/bash
#SBATCH --job-name=eval-base-${model}-${eval_ds}
#SBATCH --partition=${PARTITION}
#SBATCH --gres=gpu:${gpu}:1
#SBATCH --time=${eval_time}
#SBATCH --output=${LOG_DIR}/eval-base-${model}-${eval_ds}-%j.out
#SBATCH --error=${LOG_DIR}/eval-base-${model}-${eval_ds}-%j.err

source ~/.bashrc
conda activate ${CONDA_ENV}
cd ${CODE_DIR}

python eval.py \
    --model ${model} \
    --eval-dataset ${eval_ds} \
    --subset ${SUBSET} \
    --seed ${SEED} \
    --output-dir ${RESULTS_DIR}
EOF
)
        echo "[${model}] base eval on ${eval_ds} submitted: ${base_job_id}"
    done

    # ── Finetuned eval jobs (depend on finetune) ──────────────────────────────
    for eval_ds in "${EVAL_DATASETS[@]}"; do
        ft_eval_job_id=$(sbatch --parsable --dependency=afterok:${ft_job_id} << EOF
#!/bin/bash
#SBATCH --job-name=eval-ft-${model}-${eval_ds}
#SBATCH --partition=${PARTITION}
#SBATCH --gres=gpu:${gpu}:1
#SBATCH --time=${eval_time}
#SBATCH --output=${LOG_DIR}/eval-ft-${model}-${eval_ds}-%j.out
#SBATCH --error=${LOG_DIR}/eval-ft-${model}-${eval_ds}-%j.err

source ~/.bashrc
conda activate ${CONDA_ENV}
cd ${CODE_DIR}

python eval.py \
    --model ${model} \
    --eval-dataset ${eval_ds} \
    --finetuned \
    --train-dataset ${TRAIN_DATASET} \
    --subset ${SUBSET} \
    --seed ${SEED} \
    --output-dir ${RESULTS_DIR}
EOF
)
        echo "[${model}] ft eval on ${eval_ds} submitted: ${ft_eval_job_id} (depends on ${ft_job_id})"
    done

    echo ""
done

echo "All jobs submitted. Logs → ${LOG_DIR}/"
