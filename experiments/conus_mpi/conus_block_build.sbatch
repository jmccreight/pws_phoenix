#!/bin/bash
# The campaign of conus_block_build.py as a batch job on two nodes of
# Hovenweep. Submit from a shell with the pwpx environment active and
# DOMAINS exported (sbatch passes the environment on), from the
# directory the logs should go to:
#
#   export DOMAINS=<the domains_pws_phoenix directory>
#   sbatch conus_block_build.sbatch                 # extra, then two
#   CAMPAIGN="all" sbatch conus_block_build.sbatch  # one, extra, two
#
# The table is at the end of conus_block_build_<job id>.out; the raw
# lines are under conus_block_build_logs/.
#SBATCH -J conus_block_build
#SBATCH -p cpu
#SBATCH -A impd
#SBATCH -N 2
#SBATCH -t 00:30:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --hint=nomultithread
#SBATCH -o conus_block_build_%j.out

DOMAINS=${DOMAINS:?export DOMAINS=<the domains_pws_phoenix directory> first}
# the pws_phoenix clone that the active environment imports (an
# editable install); find_spec does not import the package
REPO=${REPO:-$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("pws_phoenix").origin).parents[1])')}
SCRIPT=${SCRIPT:-${REPO}/experiments/conus_mpi/conus_block_build.py}
YAML=${YAML:-${DOMAINS}/conus_gf_v1.1_gridmet/NHM-PRMS_data_release_striped8_translation.yaml}

echo "job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}, $(date)"
echo "python: $(which python)"
python "${SCRIPT}" "${YAML}" --campaign ${CAMPAIGN:-extra two}
