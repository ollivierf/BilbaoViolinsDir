#!/bin/bash
#SBATCH --job-name=cmn2ffd
#SBATCH --partition=std
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/ffd_%j.out
#SBATCH --error=slurm/logs/ffd_%j.err

# Submit from the project root: sbatch slurm/job_ffd.sh
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

echo "Node: $(hostname), CPUs: $SLURM_CPUS_PER_TASK"
source venv/bin/activate

# Executes in place (outputs are stripped by nbstripout on commit).
# --execute runs with cwd = notebook dir (notebooks/), as the relative paths expect.
python -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 \
    --inplace \
    notebooks/Violon_4.0_Cmn2FFD.ipynb
echo "Done: $(date)"
