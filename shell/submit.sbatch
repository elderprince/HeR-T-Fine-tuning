#!/bin/bash

#SBATCH --job-name=20251117_HeR-TFineTuningTesting-PisaData  # job name

#SBATCH --nodes=1                    # 1 nodes
#SBATCH --gres=gpu:4                 # 4 GPUs
#SBATCH --ntasks-per-node=1          # 1 tasks per node
#SBATCH --time=20:00:00              # time limits: 20 hours
#SBATCH --error=outputs/myJob.err    # standard error file
#SBATCH --output=outputs/myJob.out   # standard output file
#SBATCH --account=CNBIO_HeR-T        # account name
#SBATCH --partition=boost_usr_prod   # partition name
#SBATCH --qos=boost_qos_lprod        # quality of service
#SBATCH --mem=256000                 # memory per node out of 494000MB (481GB)

eval "$(conda shell.bash hook)"
source /leonardo_work/CNBIO_HeR-T/weiwei/HeR-T-20251104/bin/activate

cd /leonardo_work/CNBIO_HeR-T/weiwei/HeR-T-Fine-tuning
# srun python /leonardo_work/CNBIO_HeR-T/weiwei/HeR-T-Fine-tuning/scripts/train.py
srun python /leonardo_work/CNBIO_HeR-T/weiwei/HeR-T-Fine-tuning/scripts/evaluation.py