#!/bin/bash
# THREE runs of netcdf_write_probe.py in ONE batch job on one node of
# Hovenweep, one after the other: the whole record's hru NetCDF file
# for CONUS's 114,958 hrus, never filled, float32, in tiles of 183
# days by ALL the hrus (--chunk-hrus 114958) twice, and once in
# mpixarray's tiles of 183 days by 7,185 hrus between them (the run
# netcdf_write_probe_even.sbatch lost to a file left over, Dec 1,
# 2026). In mpixarray's tiles the last rank's 7,183 hrus leave its
# tile partly used: 500 s, against 274 s with 114,960 hrus. Whole-width
# tiles have no tile that runs past the last hru; every rank writes a
# part of each. Every file is deleted by the run that wrote it, and
# last_row_ok checks the last row (mpixarray warns that a tile shared
# by two ranks can lose one rank's write). Submit as
# netcdf_write_probe.sbatch is submitted:
#
#   export DOMAINS=<the domains_pws_phoenix directory>
#   sbatch netcdf_write_probe_wide.sbatch
#
# Each run goes through netcdf_write_probe.sbatch (run with bash, its
# SBATCH lines unused), so RANKS and the other variables it reads
# apply to every run. The three result lines:
#
#   grep "^ranks=" netcdf_write_probe_wide_<job id>.out
#SBATCH -J netcdf_write_probe_wide
#SBATCH -p cpu
#SBATCH -A impd
#SBATCH -N 1
#SBATCH -t 01:30:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --hint=nomultithread
#SBATCH -o netcdf_write_probe_wide_%j.out

export DOMAINS=${DOMAINS:?export DOMAINS=<the domains_pws_phoenix directory> first}
REPO=${REPO:-$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("pws_phoenix").origin).parents[1])')}
PROBE=${PROBE:-${REPO}/experiments/conus_mpi/netcdf_write_probe.sbatch}
BASE="--fill-time never --dtype float32"

echo "==== tiles of all 114,958 hrus, repeat a"
EXTRA="${BASE} --chunk-hrus 114958 --tag wide_a" bash "${PROBE}"
echo "==== mpixarray's tiles, 7,185 hrus (the last one partly used)"
EXTRA="${BASE} --tag uneven_c" bash "${PROBE}"
echo "==== tiles of all 114,958 hrus, repeat b"
EXTRA="${BASE} --chunk-hrus 114958 --tag wide_b" bash "${PROBE}"
