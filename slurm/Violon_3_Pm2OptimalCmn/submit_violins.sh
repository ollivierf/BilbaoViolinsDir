#!/bin/bash
# ============================================================
#  submit_violins.sh — 6 violons en parallèle sur MESU
#
#  Cible: partition thin (64 cœurs/nœud, 384 Go RAM)
#  Plusieurs nœuds thin idle → les 6 jobs démarrent quasi
#  immédiatement en parallèle.
#
#  Usage:
#    chmod +x ./slurm/Violon_3_Pm2OptimalCmn/submit_violins.sh
#    ./slurm/Violon_3_Pm2OptimalCmn/submit_violins.sh
# ============================================================
set -euo pipefail

# ── Configuration (ADAPTER CES 2 LIGNES) ───────────────────
PROJECT_DIR="$HOME/Projets/BilbaoViolinsDir"          # racine: contient results/, libs/, scripts/
# ACCOUNT="votre_projet"            # décommenter si compte SLURM requis

MAX_ORDER=15

# thin: 2×32 cœurs, 384 Go.
# std: 32 cœurs.
# On demande 16 cœurs (marge pour OS) et 16 Go (données légères).
PARTITION="thin"
CPUS=16
MEM="16G"
TIME="02:00:00"    # à réduire après un premier run réussi → backfill plus rapide

mkdir -p ${PROJECT_DIR}/slurm/logs
rm -f ${PROJECT_DIR}/slurm/logs/*

# ── Job array: 6 violons ───────────────────────────────────
ARRAY_JOB=$(sbatch --parsable <<EOFARRAY
#!/bin/bash
#SBATCH --job-name=SH_violin
#SBATCH --output=${PROJECT_DIR}/slurm/logs/violin_%a_%j.out
#SBATCH --error=${PROJECT_DIR}/slurm/logs/violin_%a_%j.err
#SBATCH --array=0-5
#SBATCH --partition=${PARTITION}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=${MEM}
#SBATCH --time=${TIME}
${ACCOUNT:+#SBATCH --account=${ACCOUNT}}

module purge
module load python/3.13

# 1 thread BLAS par cœur — joblib gère le parallélisme
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "=== Violin \${SLURM_ARRAY_TASK_ID} | \$(hostname) | ${CPUS} CPUs | \$(date) ==="

cd ${PROJECT_DIR}
# python scripts/Violon_3_Pm2OptimalCmn/run_single_violin_trsh.py --violin \${SLURM_ARRAY_TASK_ID} --n_jobs \${SLURM_CPUS_PER_TASK} --max_order ${MAX_ORDER} --project_dir ${PROJECT_DIR}
# python scripts/Violon_3_Pm2OptimalCmn/run_single_violin_highest.py --violin \${SLURM_ARRAY_TASK_ID} --n_jobs \${SLURM_CPUS_PER_TASK} --max_order ${MAX_ORDER} --project_dir ${PROJECT_DIR}
python scripts/Violon_3_Pm2OptimalCmn/run_single_violin_jasa.py --violin \${SLURM_ARRAY_TASK_ID} --n_jobs \${SLURM_CPUS_PER_TASK} --max_order ${MAX_ORDER} --project_dir ${PROJECT_DIR}
# python scripts/Violon_3_Pm2OptimalCmn/run_single_violin_median.py --violin \${SLURM_ARRAY_TASK_ID} --n_jobs \${SLURM_CPUS_PER_TASK} --max_order ${MAX_ORDER} --project_dir ${PROJECT_DIR}
# python scripts/Violon_3_Pm2OptimalCmn/run_single_violin_Lsh.py --violin \${SLURM_ARRAY_TASK_ID} --n_jobs \${SLURM_CPUS_PER_TASK} --max_order ${MAX_ORDER} --project_dir ${PROJECT_DIR}
# python scripts/Violon_3_Pm2OptimalCmn/run_single_violin_smooth.py --violin \${SLURM_ARRAY_TASK_ID} --n_jobs \${SLURM_CPUS_PER_TASK} --max_order ${MAX_ORDER} --project_dir ${PROJECT_DIR}

echo "=== Violin \${SLURM_ARRAY_TASK_ID} done at \$(date) ==="
EOFARRAY
)
echo "Submitted violin array: ${ARRAY_JOB} (6 tasks × ${CPUS} CPUs on ${PARTITION})"

# ── Job merge: attend les 6 ────────────────────────────────
MERGE_JOB=$(sbatch --parsable --dependency=afterok:${ARRAY_JOB} <<EOFMERGE
#!/bin/bash
#SBATCH --job-name=SH_merge
#SBATCH --output=${PROJECT_DIR}/slurm/logs/merge_%j.out
#SBATCH --error=${PROJECT_DIR}/slurm/logs/merge_%j.err
#SBATCH --partition=std
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
${ACCOUNT:+#SBATCH --account=${ACCOUNT}}

module purge
module load python/3.13

cd ${PROJECT_DIR}
python scripts/Violon_3_Pm2OptimalCmn/merge_violin_results.py --max_order ${MAX_ORDER} --results_dir ${PROJECT_DIR}/results --nb_violins 6
python scripts/Violon_3_Pm2OptimalCmn/plot_errors.py --max_order ${MAX_ORDER}
python scripts/Violon_3_Pm2OptimalCmn/plot_assembled_errors.py --max_order ${MAX_ORDER}

echo "=== Merge done at \$(date) ==="
EOFMERGE
)
echo "Submitted merge:        ${MERGE_JOB} (afterok:${ARRAY_JOB})"
echo ""
echo "Suivi:  squeue -u \$USER"
echo "Détail: sacct -j ${ARRAY_JOB} --format=JobID%15,JobName,State,Elapsed,MaxRSS,NCPUS"
echo "Logs:   ${PROJECT_DIR}/slurm/logs/"