#!/bin/bash
#SBATCH --job-name=preprocess_violins
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/preprocess_%j.out
#SBATCH --error=slurm/logs/preprocess_%j.err

# Configure explicit thread counts according to SLURM allocation
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "Starting notebook processing on node: $(hostname)"
echo "Allocated CPUs: $SLURM_CPUS_PER_TASK"

source venv/bin/activate

# Run the notebook in-place and save the output
python -m jupyter nbconvert --to notebook --execute notebooks/Violon_1_Marteau2HetRI.ipynb --inplace

echo "Processing finished."
