<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->
**Table of Contents**  *generated with [DocToc](https://github.com/thlorenz/doctoc)*

- [experiments](#experiments)
  - [dag_channel/](#dag_channel)
  - [conus_mpi/](#conus_mpi)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->

# experiments

Scripts run by hand to get the numbers of a write-up: one
subdirectory per write-up. They are not tests (pytest does not collect
them) and not benchmarks (asv does not run them). Each script's
docstring is its manual: the command, the options, what it prints.

A script here uses the package as a caller would. One that reaches
into a private attribute (`conus_mpi_output_run.py --time-pieces`
does) says so where it does it.

## dag_channel/

The scripts behind `dag_research.md` (the channel divided over MPI
ranks). The sections that hold their numbers and their commands:

| script | what it does | sections |
| --- | --- | --- |
| `network_speedup_bound.py` | bounds on the speedup from the network alone (by levels, by basins, by subtrees) | 4, 12 |
| `channel_subtree_timing.py` | the channel kernel on blocks of subtrees, one process per block, no messages | 6 to 8.2, 12 |
| `channel_subtree_mpi.py` | the same cut under MPI with its messages (it imports the script above) | 8.3, 12 |
| `map_message_timing.py` | the messages of the three `MapMPI.apply`, alone, and three other message patterns | 13.5 |
| `segment_output_timing.py` | rank 0's zarr write of the segment output, alone, under eight array settings | 13.5 |

`papers/` is not tracked: the PDFs are the publishers' copies. The
references are in `dag_research.md` section 9.

## conus_mpi/

Runs of a translated domain on a cluster (written for CONUS on
Hovenweep), each printing one line of `key=value` fields.

| script | what it does | where its numbers are |
| --- | --- | --- |
| `conus_mpi_output_run.py`, `.sbatch` | one run under `ModelMPI` with or without output; `--channel-divided`, `--channel-blocks K`, `--time-pieces`, `--same-store A B` | `dag_research.md` section 13.5 |
| `conus_block_build.py`, `.sbatch` | the build and the runs of one block of hrus read alone, as in a by-hru calibration | the build it times is described in `docs/design_description.md` "A domain translated ahead of time" |
| `netcdf_write_probe.py`, `.sbatch` | the hru NetCDF output of `ModelMPI` created and written without a model (mpixarray alone), then deleted; `--dtype`, `--alignment`, `--libver`, `--create-only`. `netcdf_write_probe_steps.sbatch`: eight runs of it in one job | `docs/design_description.md` "MPI NetCDF output: never filled at creation, float64 or float32" |

The `.sbatch` files need `DOMAINS` exported (the directory that holds
the translated domains) and take the python script beside them, in the
clone the active environment imports:

```
export DOMAINS=<the domains_pws_phoenix directory>
REPO=<the pws_phoenix clone>
OUT=${DOMAINS}/conus_gf_v1.1_gridmet/output_mpi_divided
DAYS=366 OUT=${OUT} EXTRA="--no-output --channel-divided" sbatch ${REPO}/experiments/conus_mpi/conus_mpi_output_run.sbatch
```

Inside an `salloc` allocation, `bash` in place of `sbatch` runs it
there.
