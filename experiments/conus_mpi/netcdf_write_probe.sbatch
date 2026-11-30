#!/bin/bash
# ONE run of netcdf_write_probe.py as a batch job on one node of
# Hovenweep: by default the hru NetCDF output of the WHOLE CONUS
# record (31 variables, 17,167 days, 114,958 hrus, 490 GB) created
# and written without a model, then deleted. Submit from a shell with
# the pwpx_mpi environment active and DOMAINS exported (sbatch passes
# the environment on), from the directory the log should go to:
#
#   export DOMAINS=<the domains_pws_phoenix directory>
#   sbatch netcdf_write_probe.sbatch                    # the whole record
#   DAYS=366 sbatch netcdf_write_probe.sbatch           # one year
#   EXTRA="--create-only" sbatch netcdf_write_probe.sbatch
#   EXTRA="--fill-time never" sbatch netcdf_write_probe.sbatch
#   EXTRA="--dtype float32" sbatch netcdf_write_probe.sbatch
#   EXTRA="--alignment 4194304" sbatch netcdf_write_probe.sbatch
#   STRIPES=16 sbatch netcdf_write_probe.sbatch
#   MPIX_COLLECTIVE_IO=0 sbatch netcdf_write_probe.sbatch
#
# Inside an salloc allocation, `bash` in place of `sbatch` runs it
# there. The python script is the one beside this file, in the clone
# the environment imports (SCRIPT overrides it).
#
# The result line is at the end of netcdf_write_probe_<job id>.out.
# The directory is named for its striping, so each striping has its
# own: a new one is created with STRIPES stripes of STRIPE_SIZE; an
# existing one keeps its striping. MPIX_COLLECTIVE_IO is mpix's own
# variable: unset, mpixarray writes collectively on Lustre; 0 makes
# each rank write on its own.
#SBATCH -J netcdf_write_probe
#SBATCH -p cpu
#SBATCH -A impd
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --hint=nomultithread
#SBATCH -o netcdf_write_probe_%j.out

DOMAINS=${DOMAINS:?export DOMAINS=<the domains_pws_phoenix directory> first}
# the pws_phoenix clone that the active environment imports (an
# editable install); find_spec does not import the package
REPO=${REPO:-$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("pws_phoenix").origin).parents[1])')}
SCRIPT=${SCRIPT:-${REPO}/experiments/conus_mpi/netcdf_write_probe.py}
STRIPES=${STRIPES:-8}
STRIPE_SIZE=${STRIPE_SIZE:-4M}
OUT=${OUT:-${DOMAINS}/conus_gf_v1.1_gridmet/output_probe_c${STRIPES}_S${STRIPE_SIZE}}
RANKS=${RANKS:-16}
DAYS=${DAYS:-17167}
DEPTH=${DEPTH:-183}

echo "job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}, $(date)"
echo "python: $(which python)"
if [ ! -d "${OUT}" ]; then
    mkdir -p "${OUT}" && lfs setstripe -c "${STRIPES}" -S "${STRIPE_SIZE}" "${OUT}"
fi
echo "out: ${OUT}, stripes: $(lfs getstripe -d -c -S "${OUT}" | tr '\n' ' ')"
echo "MPIX_COLLECTIVE_IO: ${MPIX_COLLECTIVE_IO:-unset}"
df -h "${OUT}" | tail -1

srun -n "${RANKS}" -c 1 --mem=0 python -u "${SCRIPT}" \
    --out "${OUT}" --days "${DAYS}" --depth "${DEPTH}" ${EXTRA}
echo "ended $(date)"
