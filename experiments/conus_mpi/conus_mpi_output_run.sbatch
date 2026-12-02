#!/bin/bash
# ONE run of conus_mpi_output_run.py as a batch job on one node of
# Hovenweep: by default the control file's WHOLE window (17,167 days)
# of CONUS under MPI, writing the control file's output variables.
# Submit from a shell with the pwpx_mpi environment active and DOMAINS
# exported (sbatch passes the environment on), from the directory the
# log should go to:
#
#   export DOMAINS=<the domains_pws_phoenix directory>
#   sbatch conus_mpi_output_run.sbatch                  # the whole record
#   DAYS=366 sbatch conus_mpi_output_run.sbatch         # one year
#   RANKS=32 DEPTH=366 sbatch conus_mpi_output_run.sbatch
#   EXTRA="--no-output" sbatch conus_mpi_output_run.sbatch
#
# Inside an salloc allocation, `bash` in place of `sbatch` runs it
# there. The python script is the one beside this file, in the clone
# the environment imports (SCRIPT overrides it).
#
# The result line is at the end of conus_mpi_output_run_<job id>.out.
# The whole record at 16 ranks with the channel divided and --float32
# writes about 267 GB under OUT and took 10.0 minutes (Dec 2, 2026,
# mpixarray c1583ab; dag_research.md section 13.5). A new OUT is
# created with 8 stripes of 4 MB; an existing one keeps its striping.
#SBATCH -J conus_mpi_output_run
#SBATCH -p cpu
#SBATCH -A impd
#SBATCH -N 1
#SBATCH -t 01:15:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --hint=nomultithread
#SBATCH -o conus_mpi_output_run_%j.out

DOMAINS=${DOMAINS:?export DOMAINS=<the domains_pws_phoenix directory> first}
# the pws_phoenix clone that the active environment imports (an
# editable install); find_spec does not import the package
REPO=${REPO:-$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("pws_phoenix").origin).parents[1])')}
SCRIPT=${SCRIPT:-${REPO}/experiments/conus_mpi/conus_mpi_output_run.py}
YAML=${YAML:-${DOMAINS}/conus_gf_v1.1_gridmet/NHM-PRMS_data_release_striped8_translation.yaml}
OUT=${OUT:-${DOMAINS}/conus_gf_v1.1_gridmet/output_mpi}
RANKS=${RANKS:-16}
DAYS=${DAYS:-0}
DEPTH=${DEPTH:-183}

echo "job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}, $(date)"
echo "python: $(which python)"
if [ ! -d "${OUT}" ]; then
    mkdir -p "${OUT}" && lfs setstripe -c 8 -S 4M "${OUT}"
fi
echo "out: ${OUT}, stripes: $(lfs getstripe -d -c -S "${OUT}" | tr '\n' ' ')"
df -h "${OUT}" | tail -1

srun -n "${RANKS}" -c 1 --mem=0 python "${SCRIPT}" "${YAML}" \
    --out "${OUT}" --days "${DAYS}" --depth "${DEPTH}" ${EXTRA}
echo "ended $(date)"
