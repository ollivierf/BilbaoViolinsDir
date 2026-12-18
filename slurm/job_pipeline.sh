#!/bin/bash
#SBATCH --job-name=violon
#SBATCH --partition=std
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-14
#SBATCH --output=slurm/logs/pipeline_%A_%a.out
#SBATCH --error=slurm/logs/pipeline_%A_%a.err

# Runs one scripts/pipeline/Violon_*.py per array task.
# Submit from the project root:  sbatch slurm/job_pipeline.sh
# Recompute heavy steps (overwrites results/*.npz!):  sbatch --export=ALL,PIPELINE_RECOMPUTE=1 slurm/job_pipeline.sh
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg

source venv/bin/activate
mapfile -t SCRIPTS < <(ls scripts/pipeline/Violon_*.py | sort)
S=${SCRIPTS[$SLURM_ARRAY_TASK_ID]}
echo "Node $(hostname) | $S | $(date)"
python "$S"; rc=$?
echo "Exit code $rc | $(date)"; exit $rc
