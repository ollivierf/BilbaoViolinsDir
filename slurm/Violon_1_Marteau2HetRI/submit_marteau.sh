#!/bin/bash
# ============================================================
#  submit_marteau.sh — 6 violons en parallèle sur MESU pour
#  la phase 1: extraction des Réponses Impulsionnelles
#
#  Usage:
#    chmod +x slurm/Violon_1_Marteau2HetRI/submit_marteau.sh
#    ./slurm/Violon_1_Marteau2HetRI/submit_marteau.sh
# ============================================================
set -euo pipefail

# ── Configuration (ADAPTER CES 2 LIGNES) ───────────────────
PROJECT_DIR="$HOME/Projets/BilbaoViolinsDir"
# ACCOUNT="votre_projet"

PARTITION="std"
CPUS=8
MEM="16G"
TIME="00:30:00"

mkdir -p ${PROJECT_DIR}/slurm/logs
rm -f ${PROJECT_DIR}/slurm/logs/*  # Optional: clear old logs

# ── Job array: 6 violons ───────────────────────────────────
ARRAY_JOB=$(sbatch --parsable <<EOFARRAY
#!/bin/bash
#SBATCH --job-name=Marteau_Single
#SBATCH --output=${PROJECT_DIR}/slurm/logs/marteau_%a_%j.out
#SBATCH --error=${PROJECT_DIR}/slurm/logs/marteau_%a_%j.err
#SBATCH --array=0-5
#SBATCH --partition=${PARTITION}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=${MEM}
#SBATCH --time=${TIME}
${ACCOUNT:+#SBATCH --account=${ACCOUNT}}

source ${PROJECT_DIR}/venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "=== Violin Marteau \${SLURM_ARRAY_TASK_ID} | \$(hostname) | ${CPUS} CPUs | \$(date) ==="

cd ${PROJECT_DIR}
python scripts/Violon_1_Marteau2HetRI/run_single_violin_marteau.py --violin \${SLURM_ARRAY_TASK_ID} --project_dir ${PROJECT_DIR}

echo "=== Violin Marteau \${SLURM_ARRAY_TASK_ID} done at \$(date) ==="
EOFARRAY
)
echo "Submitted marteau array: ${ARRAY_JOB} (6 tasks × ${CPUS} CPUs on ${PARTITION})"

# ── Job merge: attend les 6 ────────────────────────────────
MERGE_JOB=$(sbatch --parsable --dependency=afterok:${ARRAY_JOB} <<EOFMERGE
#!/bin/bash
#SBATCH --job-name=Marteau_Merge
#SBATCH --output=${PROJECT_DIR}/slurm/logs/marteau_merge_%j.out
#SBATCH --error=${PROJECT_DIR}/slurm/logs/marteau_merge_%j.err
#SBATCH --partition=std
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
${ACCOUNT:+#SBATCH --account=${ACCOUNT}}

source ${PROJECT_DIR}/venv/bin/activate

cd ${PROJECT_DIR}
python scripts/Violon_1_Marteau2HetRI/merge_marteau_results.py --project_dir ${PROJECT_DIR} --nb_violins 6
python scripts/Violon_1_Marteau2HetRI/plot_marteau_figures.py --project_dir ${PROJECT_DIR} --nb_violins 6

echo "=== Marteau Merge & Plot done at $(date) ==="
EOFMERGE
)
echo "Submitted merge:        ${MERGE_JOB} (afterok:${ARRAY_JOB})"
echo ""
echo "Suivi:  squeue -u \$USER"
echo "Détail: sacct -j ${ARRAY_JOB} --format=JobID%15,JobName,State,Elapsed,MaxRSS,NCPUS"

