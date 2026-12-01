#!/bin/bash
# FOUR runs of netcdf_write_probe.py in ONE batch job on one node of
# Hovenweep, one after the other: the whole record's hru NetCDF file,
# never filled, float32, with CONUS's 114,958 hrus and with 114,960,
# twice each, alternating. With 114,958 over 16 ranks the last rank's
# block is 7,183 hrus in a chunk 7,185 wide, and it is the slowest
# rank in every run (dag_research.md section 13.5); with 114,960 every
# block fills its chunk. Two hrus are no work, so the difference in
# run_s + finalize_s is the most any fix of the partly used chunk can
# gain (Dec 1, 2026). Every file is deleted by the run that wrote it.
# Submit as netcdf_write_probe.sbatch is submitted:
#
#   export DOMAINS=<the domains_pws_phoenix directory>
#   sbatch netcdf_write_probe_even.sbatch
#
# Each run goes through netcdf_write_probe.sbatch (run with bash, its
# SBATCH lines unused), so RANKS and the other variables it reads
# apply to every run. The four result lines:
#
#   grep "^ranks=" netcdf_write_probe_even_<job id>.out
#SBATCH -J netcdf_write_probe_even
#SBATCH -p cpu
#SBATCH -A impd
#SBATCH -N 1
#SBATCH -t 01:30:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --hint=nomultithread
#SBATCH -o netcdf_write_probe_even_%j.out

export DOMAINS=${DOMAINS:?export DOMAINS=<the domains_pws_phoenix directory> first}
REPO=${REPO:-$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("pws_phoenix").origin).parents[1])')}
PROBE=${PROBE:-${REPO}/experiments/conus_mpi/netcdf_write_probe.sbatch}
BASE="--fill-time never --dtype float32"

for repeat in a b; do
    echo "==== repeat ${repeat}: 114,958 hrus (the last chunk partly used)"
    EXTRA="${BASE} --tag uneven_${repeat}" bash "${PROBE}"
    echo "==== repeat ${repeat}: 114,960 hrus (every chunk full)"
    EXTRA="${BASE} --nhru 114960 --tag even_${repeat}" bash "${PROBE}"
done
