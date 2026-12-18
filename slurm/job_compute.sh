#!/bin/bash
#SBATCH --job-name=bilbao_compute
#SBATCH --partition=std    # Partition standard MESU
#SBATCH --nodes=1              # Nombre de nœuds (généralement 1 pour OpenMP/Multithreading)
#SBATCH --ntasks=1             # Une tâche python
#SBATCH --cpus-per-task=16     # Nombre de cœurs (ajustable selon N_WORKERS)
#SBATCH --mem=64G              # Mémoire (nodes MESU typiques: 64G ou 128G)
#SBATCH --time=12:00:00        # Temps max estimé (ex: 12h)
#SBATCH --output=slurm/logs/compute_%j.out
#SBATCH --error=slurm/logs/compute_%j.err

# 1. Purger les anciens modules
module purge

# 2. Charger les modules nécessaires sur l'environnement MESU
# Remplacer par la version Anaconda exacte dispo via `module avail anaconda`
module load anaconda3/2022.05

# 3. Activer l'environnement virtuel pour le projet (à créer s'il n'existe pas)
# conda activate bilbao_env # ou via source activate bilbao_env

# 4. Transmettre le nombre de CPUs attribués script Python 
export N_WORKERS=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# 5. Lancer l'exécution
echo "[$(date)] Début du traitement..."
# Exécuter le notebook via jupyter nbconvert
cd notebooks # Ajuster ce chemin selon l'emplacement du notebook
export PYTHONUNBUFFERED=1
#jupyter nbconvert --execute --to notebook --inplace Violon_3.0_OptimalCmnPlot.ipynb
#jupyter nbconvert --execute --to notebook --inplace Violon_4.1_Cmn2Mics.ipynb
jupyter nbconvert --execute --to notebook --inplace Violon_4.1_Cmn2FFD_BalloonsAndPolars.ipynb
echo "[$(date)] Fin du traitement"