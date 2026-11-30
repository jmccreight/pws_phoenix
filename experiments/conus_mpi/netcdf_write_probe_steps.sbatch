#!/bin/bash
# EIGHT runs of netcdf_write_probe.py in ONE batch job on one node of
# Hovenweep, one after the other: the creation of the whole record's
# hru NetCDF file alone, never filled (step 1), then one year created
# and written under seven settings (step 2). Every file is deleted by
# the run that wrote it. Submit as netcdf_write_probe.sbatch is
# submitted:
#
#   export DOMAINS=<the domains_pws_phoenix directory>
#   sbatch netcdf_write_probe_steps.sbatch
#
# Each run goes through netcdf_write_probe.sbatch (run with bash, its
# SBATCH lines unused), so RANKS and the other variables it reads
# apply to every run. The eight result lines:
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

# Done Nov 29, 2026 (job 9508240), filled as h5py does by default:
# the creation alone writes the whole file, 490 GB in 311.1 s at
# depth 183, 297.8 s at depth 366, and one year's 10.44 GB in 6.2 s.
# With --libver latest it did not end (cancelled after 35 minutes).
echo "==== step 1: creation only, the whole record, never filled"
EXTRA="--create-only --fill-time never" bash "${PROBE}"

echo "==== step 2: one year, created and written"
DAYS=366 bash "${PROBE}"
DAYS=366 EXTRA="--fill-time never" bash "${PROBE}"
DAYS=366 EXTRA="--fill-time never --dtype float32" bash "${PROBE}"
DAYS=366 EXTRA="--fill-time never --alignment 4194304" bash "${PROBE}"
DAYS=366 STRIPES=16 EXTRA="--fill-time never" bash "${PROBE}"
DAYS=366 MPIX_COLLECTIVE_IO=0 EXTRA="--fill-time never" bash "${PROBE}"
DAYS=366 MPIX_COLLECTIVE_IO=0 bash "${PROBE}"
