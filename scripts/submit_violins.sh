#!/bin/bash
# ============================================================
#  submit_violins.sh — Lance les 6 violons + merge automatique
#
#  Usage:
#    chmod +x submit_violins.sh
#    ./submit_violins.sh
#
#  Ce script soumet:
#    1) Un job array [0-5] : 6 violons en parallèle
#    2) Un job de merge qui attend la fin des 6
# ============================================================

set -euo pipefail

# ── Configuration (adapter à votre environnement MESU) ──────
PROJECT_DIR="$HOME/bilbao"          # racine du projet (contient results/, libs/, scripts/)
SCRIPTS_DIR="${PROJECT_DIR}/scripts" # où se trouvent run_single_violin.py et merge_violin_results.py
MAX_ORDER=15
CPUS_PER_VIOLIN=16                  # cœurs par violon (16-32 selon nœuds dispo)
MEM_PER_VIOLIN="16G"
TIME_PER_VIOLIN="03:00:00"         # ajuster après un premier run

# Créer le dossier logs
mkdir -p ${PROJECT_DIR}/logs

# ── Job 1: Array de 6 violons ──────────────────────────────
ARRAY_JOB=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=SH_violin
#SBATCH --output=${PROJECT_DIR}/logs/violin_%a_%j.out
#SBATCH --error=${PROJECT_DIR}/logs/violin_%a_%j.err
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS_PER_VIOLIN}
#SBATCH --mem=${MEM_PER_VIOLIN}
#SBATCH --time=${TIME_PER_VIOLIN}
# #SBATCH --partition=cpu
# #SBATCH --account=votre_projet

module purge
module load python/3.11    # adapter: module avail python

# Empêcher l'oversubscription BLAS × joblib
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "=== Violin \${SLURM_ARRAY_TASK_ID} on \$(hostname) at \$(date) ==="
echo "=== CPUs: \${SLURM_CPUS_PER_TASK} ==="

cd ${PROJECT_DIR}

python ${SCRIPTS_DIR}/run_single_violin.py \\
    --violin \${SLURM_ARRAY_TASK_ID} \\
    --n_jobs \${SLURM_CPUS_PER_TASK} \\
    --max_order ${MAX_ORDER} \\
    --project_dir ${PROJECT_DIR}

echo "=== Violin \${SLURM_ARRAY_TASK_ID} done at \$(date) ==="
EOF
)

echo "Submitted violin array job: ${ARRAY_JOB}"

# ── Job 2: Merge (attend que les 6 finissent) ──────────────
MERGE_JOB=$(sbatch --parsable --dependency=afterok:${ARRAY_JOB} <<EOF
#!/bin/bash
#SBATCH --job-name=SH_merge
#SBATCH --output=${PROJECT_DIR}/logs/merge_%j.out
#SBATCH --error=${PROJECT_DIR}/logs/merge_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
# #SBATCH --partition=cpu
# #SBATCH --account=votre_projet

module purge
module load python/3.11

echo "=== Merging results at \$(date) ==="

cd ${PROJECT_DIR}

python ${SCRIPTS_DIR}/merge_violin_results.py \\
    --max_order ${MAX_ORDER} \\
    --results_dir ${PROJECT_DIR}/results \\
    --nb_violins 6

echo "=== Merge done at \$(date) ==="
EOF
)

echo "Submitted merge job: ${MERGE_JOB} (depends on ${ARRAY_JOB})"
echo ""
echo "Monitor with:"
echo "  squeue -u \$USER"
echo "  sacct -j ${ARRAY_JOB} --format=JobID,JobName,State,Elapsed,MaxRSS"
echo ""
echo "Logs in: ${PROJECT_DIR}/logs/"
