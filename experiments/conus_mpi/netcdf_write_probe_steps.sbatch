#!/bin/bash
# TEN runs of netcdf_write_probe.py in ONE batch job on one node of
# Hovenweep, one after the other: the creation of the hru NetCDF file
# alone under five settings (step 1), then one year created and
# written under five settings (step 2). Every file is deleted by the
# run that wrote it. Submit as netcdf_write_probe.sbatch is submitted:
#
#   export DOMAINS=<the domains_pws_phoenix directory>
#   sbatch netcdf_write_probe_steps.sbatch
#
# Each run goes through netcdf_write_probe.sbatch (run with bash, its
# SBATCH lines unused), so RANKS and the other variables it reads
# apply to every run. The ten result lines:
#
#   grep "^ranks=" netcdf_write_probe_steps_<job id>.out
#SBATCH -J netcdf_write_probe_steps
#SBATCH -p cpu
#SBATCH -A impd
#SBATCH -N 1
#SBATCH -t 01:30:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --hint=nomultithread
#SBATCH -o netcdf_write_probe_steps_%j.out

export DOMAINS=${DOMAINS:?export DOMAINS=<the domains_pws_phoenix directory> first}
REPO=${REPO:-$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("pws_phoenix").origin).parents[1])')}
PROBE=${PROBE:-${REPO}/experiments/conus_mpi/netcdf_write_probe.sbatch}

echo "==== step 1: creation only"
EXTRA="--create-only" bash "${PROBE}"
DEPTH=366 EXTRA="--create-only" bash "${PROBE}"
DAYS=366 EXTRA="--create-only" bash "${PROBE}"
EXTRA="--create-only --libver latest" bash "${PROBE}"
EXTRA="--create-only --dtype float32" bash "${PROBE}"

echo "==== step 2: one year, created and written"
DAYS=366 bash "${PROBE}"
DAYS=366 EXTRA="--dtype float32" bash "${PROBE}"
DAYS=366 EXTRA="--alignment 4194304" bash "${PROBE}"
DAYS=366 STRIPES=16 bash "${PROBE}"
DAYS=366 MPIX_COLLECTIVE_IO=0 bash "${PROBE}"
