<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->

- [The channel over MPI processes: research on branch `dag_research`](#the-channel-over-mpi-processes-research-on-branch-dag_research)
  - [1. Result](#1-result)
  - [2. Where the channel's time is today](#2-where-the-channels-time-is-today)
  - [3. What the kernel's order requires](#3-what-the-kernels-order-requires)
  - [4. Bounds from the network alone](#4-bounds-from-the-network-alone)
  - [5. Processes, not threads](#5-processes-not-threads)
  - [6. The cut](#6-the-cut)
  - [7. The kernel copy, and why the answers are the same](#7-the-kernel-copy-and-why-the-answers-are-the-same)
  - [8. Measurements](#8-measurements)
    - [8.1 Blocks as independent processes, no messages (the ceiling)](#81-blocks-as-independent-processes-no-messages-the-ceiling)
    - [8.2 The same, with the kernel copy](#82-the-same-with-the-kernel-copy)
    - [8.3 Under MPI, with the messages](#83-under-mpi-with-the-messages)
    - [8.4 Small domains, LaNueva](#84-small-domains-lanueva)
  - [9. Literature](#9-literature)
  - [10. The earlier note in `RESEARCH_NOTES/`](#10-the-earlier-note-in-research_notes)
  - [11. What is not measured](#11-what-is-not-measured)
  - [12. How to run the scripts](#12-how-to-run-the-scripts)
  - [13. Design in `ModelMPI`](#13-design-in-modelmpi)
    - [13.1 What is built](#131-what-is-built)
    - [13.2 The five questions](#132-the-five-questions)
    - [13.3 What a rank holds, and the kernel](#133-what-a-rank-holds-and-the-kernel)
    - [13.4 What is checked](#134-what-is-checked)
    - [13.5 On CONUS](#135-on-conus)
    - [13.6 Not done, and to decide](#136-not-done-and-to-decide)
  - [14. FlowGraph](#14-flowgraph)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->

# The channel over MPI processes: research on branch `dag_research`

Nov 24-25, 2026. JLM and Claude. The question: `PRMSChannel` routes
the segments in upstream-to-downstream order, one after another, on
one core. Under `ModelMPI` it runs on rank 0 alone, and at 16 ranks
it is most of the CONUS step. How much faster can it be made WITHOUT
changing its answers?

- [1. Result](#1-result)
- [2. Where the channel's time is today](#2-where-the-channels-time-is-today)
- [3. What the kernel's order requires](#3-what-the-kernels-order-requires)
- [4. Bounds from the network alone](#4-bounds-from-the-network-alone)
- [5. Processes, not threads](#5-processes-not-threads)
- [6. The cut](#6-the-cut)
- [7. The kernel copy, and why the answers are the same](#7-the-kernel-copy-and-why-the-answers-are-the-same)
- [8. Measurements](#8-measurements)
- [9. Literature](#9-literature)
- [10. The earlier note in `RESEARCH_NOTES/`](#10-the-earlier-note-in-research_notes)
- [11. What is not measured](#11-what-is-not-measured)
- [12. How to run the scripts](#12-how-to-run-the-scripts)
- [13. Design in `ModelMPI`](#13-design-in-modelmpi)
- [14. FlowGraph](#14-flowgraph)

Every number below was measured unless the sentence says it is an
inference. Hovenweep numbers are JLM's runs (one node, 2 x 64 cores,
`srun -n N -c 1 --mem=0`); LaNueva numbers are Claude's.

## 1. Result

The network is cut into a main stem and the subtrees that drain into
it. Each MPI rank routes a block of whole subtrees; rank 0 then
routes the main stem, given the hourly outflow of each subtree's
outlet. On CONUS (58,489 segments) with the messages between ranks
and one output array gathered to rank 0:

| ranks | ms per step | against 25.7 ms on one core |
| ----- | ----------- | --------------------------- |
| 1     | 28.71       | 0.9                         |
| 8     | 3.77        | 6.8                         |
| 16    | 1.76        | 14.6                        |
| 32    | 1.24        | 20.7                        |
| 64    | 1.17        | 21.9                        |

Every array the kernel writes, for every segment, equals the present
kernel on the whole network bit for bit (CONUS at 16 and 64 blocks;
drb and ucb at 1 to 32).

The gain stops near 32 ranks: by then the main stem on rank 0 and the
gather of the output array are most of the step.

These numbers are from three scripts in `experiments/dag_channel/`
(section 12), not
from the package. A first version of the same cut IN the package,
`PRMSChannelMPI` under `ModelMPI`, is section 13: it gives the
reference's answers bit for bit on drb, ucb and CONUS. On CONUS at 16
ranks it takes the whole model's step from 46.5 to 14.9 ms without
output and from 66.3 to 41.7 ms with output, and the channel's own
part of the step on rank 0 from 29.9 to 2.1 ms (section 13.5).

## 2. Where the channel's time is today

CONUS, Hovenweep, one core, per step:

| part                | ms                                    |
| ------------------- | ------------------------------------- |
| six hru kernels     | 50.6 (366-day mean) to 72.4 (January) |
| channel `calculate` | 25.7 to 35.6                          |
| three Maps          | 1.3 to 1.8                            |

The hru part divides over processes (measured Nov 19, 2026 as
independent serial Models, one per block of hrus, no channel: 6.65 ms
at 8 processes, 1.51 at 32). The channel does not: under `ModelMPI`
the segment grid is held whole by every rank and its processes run on
rank 0. The 16-rank CONUS step without output is 38.5 ms.
Claude's inference from 50.6 / 16 = 3.2 ms for the hru part: about 33
of the 38.5 ms are the channel on rank 0, and more ranks will not
shorten the step.

The kernel costs 18.3 ns per segment per routing hour on Hovenweep
(25.7 ms / 58,489 / 24), and 3.7 to 5 on LaNueva.

## 3. What the kernel's order requires

`PRMSChannel._calculate` (`pws_phoenix/hydrology/prms_channel.py`):

```python
for ihr in range(24):
    seg_upstream_inflow[:] = _ZERO_CFS
    for jseg in segment_order:
        seg_current_inflow = (
            seg_lateral_inflow[jseg] + seg_upstream_inflow[jseg]
        )
        ...
        to_seg = tosegment0[jseg]
        if to_seg >= 0:
            seg_upstream_inflow[to_seg] += outflow_ts[jseg]
```

Within one hour a segment reads `seg_upstream_inflow[jseg]`, which
every segment directly upstream of it has added to in THIS hour. So:

1. A segment must run after every segment upstream of it, within the
   hour. Two segments with neither upstream of the other may run in
   either order or at the same time.
2. The order of the ADDS into one segment matters to the last bit
   when three or more segments drain into it: in floating point
   `(a + b) + c` is not always `(a + c) + b`. With two tributaries
   the sum is the same in either order (`a + b` equals `b + a`, and
   the first add is to zero).

Point 2 is why `Discretization.topological_order` replicates
pywatershed's construction exactly, and it constrains the cut
(section 7).

## 4. Bounds from the network alone

`experiments/dag_channel/network_speedup_bound.py` counts every segment
as one unit of
work and counts starting a thread or sending a message as free. Three
ways to divide the work over P workers:

- **levels**: a segment's level is the longest path to it from a
  headwater. The segments of one level run together.
  Time = sum over the levels of `ceil(width / P)`.
- **basins**: whole basins, one per outlet, packed onto the workers.
  Time = the most loaded worker.
- **subtrees**: the segments with more than `cut` segments upstream
  of and including them are the main stem, run by one worker; the
  subtrees that drain into it are packed onto the workers.
  Time = the most loaded worker + the main stem, at the best `cut`.

CONUS: 58,489 segments, 1,155 outlets, 391 levels; the largest basin
holds 39% of the segments.

| workers | levels | basins | subtrees                        |
| ------- | ------ | ------ | ------------------------------- |
| 8       | 7.7    | 2.5    | 7.9                             |
| 16      | 14.8   | 2.5    | 14.9 (cut 3,632, main stem 300) |
| 32      | 27.3   | 2.5    | 24.8                            |
| 64      | 46.9   | 2.5    | 31.2                            |
| 128     | 72.7   | 2.5    | 31.9                            |

- Whole basins are useless on CONUS: the Mississippi is 39%.
- Levels and subtrees agree to 16 workers. Past 32 the levels bound
  keeps rising and the subtrees bound stops, because the main stem is
  one worker's.
- The 50 widest levels hold 96% of the segments. 270 of the 391
  levels are narrower than 8 and hold 593 segments together.
- drb has 456 segments in 72 levels; ucb 1,942 in 92.

What the two usable methods cost in starts or messages per step:

- subtrees, with the kernel's loops as they are (`for ihr` outside,
  `for jseg` inside): each worker runs its 24 hours without stopping.
  One hand-over per step.
- levels: each level of each hour is a separate parallel section.
  Counting only the 121 levels that are 8 or more wide (391 - 270):
  121 x 24 = 2,904 sections per step with the loops as they are, and
  121 with the hour loop moved inside the segment (which needs a
  `(24, nsegment)` buffer of hourly outflow).

## 5. Processes, not threads

Decision with JLM, Nov 24, 2026: subtrees spread over MPI processes,
not numba threads on rank 0.

- Our own hru kernels on CONUS: 5.2 times faster at 128 threads,
  33.5 times at 32 processes.
- mizuRoute found the same (section 9): 16 OpenMP threads gave 2.8
  to 4.6 times on the Mississippi.
- Every rank already holds the whole segment grid and its lateral
  inflows: each `MapMPI` ends in an `Allreduce` that fills the target
  buffer on every rank. Nothing more has to be sent TO a rank before
  it can route its subtrees.

## 6. The cut

The rule of Mizukami et al. 2021, as
`experiments/dag_channel/channel_subtree_timing.py`
`partition` applies it for N blocks:

1. `size[j]` = the count of segments upstream of and including `j`.
2. The main stem is every segment with `size > n_seg // N`.
3. A subtree's outlet ("head" in the script) is a segment that is not
   on the main stem and drains into it, or a domain outlet that is
   not on the main stem.
4. The subtrees are taken largest first, each given to the least
   loaded of the N blocks.
5. Block N is the main stem.

Within a block the segments keep their present order in
`segment_order`.

On CONUS:

| blocks | main stem segments | subtree outlets that drain into it |
| ------ | ------------------ | ---------------------------------- |
| 8      | 132                | not recorded                       |
| 16     | 291                | 249                                |
| 32     | 548                | not recorded                       |
| 64     | 962                | 884                                |

## 7. The kernel copy, and why the answers are the same

A subtree needs nothing from outside itself: its segments' lateral
inflows are already on the rank, and nothing drains into it. So a
block of subtrees run by the PRESENT kernel gives the whole network's
answers for its segments. Checked: 58,198 subtree segments of CONUS
at 16 blocks, bit for bit.

The main stem needs, each hour, the outflow of every subtree outlet
that drains into it. `calculate_block` in
`experiments/dag_channel/channel_subtree_timing.py` is
`PRMSChannel._calculate` with
three added places:

```python
for jseg in segment_order:
    # ADDED: a row routed by another block only passes on the
    # outflow it was given
    kk = given_index[jseg]
    if kk >= 0:
        seg_upstream_inflow[tosegment0[jseg]] += outflow_given[kk, ihr]
        continue
    ...
    seg_outflow[jseg] += outflow_ts[jseg]
    # ADDED: the hourly outflow of a subtree outlet that
    # drains into the main stem
    kk = sent_index[jseg]
    if kk >= 0:
        outflow_sent[kk, ihr] = outflow_ts[jseg]
```

```python
# ADDED `and sent_index[jj] < 0`: a subtree outlet that
# drains into the main stem is not a domain outlet
if tosegment0[jj] < 0 and sent_index[jj] < 0:
    channel_outflow_vol[jj] = seg_outflow[jj] * s_per_time
```

- A block writes `outflow_sent[column, hour]` for each of its outlets
  that drain into the main stem: a `(outlets, 24)` array per block.
- The main stem block holds each such outlet as ONE MORE ROW, at the
  outlet's present place in `segment_order`. The row is not routed.
  Each hour it adds the outflow it was given to the segment it drains
  into.

The second point is what keeps the last bit (section 3, point 2): the
adds into a main stem segment are the same values in the same order
as in the whole network. Evidence that the order is needed and that
the kept order is enough:

- ucb has at most 4 places where 3 or more segments meet and one of
  them is a given row. A wrong order did NOT show there.
- An altered ucb (600 segments re-pointed one segment further down,
  which gives 481 confluences of 3 or more): with the given rows at
  their present places every array is equal; with the given rows
  moved to the front of the order, 7 arrays differ. (The test
  network of section 13.4 is a second such network. There the given
  rows moved to the front in their own order change nothing, and in
  reverse order they change 7 arrays.)

`verify` requires all segments, main stem included, to equal the
package kernel bit for bit in all 10 written arrays (compared as
64-bit patterns, so `-0.0` is not `0.0`): it passes on drb and ucb at
1 to 32 blocks and on CONUS at 16 and 64.

## 8. Measurements

### 8.1 Blocks as independent processes, no messages (the ceiling)

`channel_subtree_timing.py campaign`: N + 1 processes, each calling
the PACKAGE kernel on its block for 20 s at the same time; the main
stem without its tributaries' rows. CONUS, Hovenweep, Nov 24, 2026,
ms per step:

| processes | main stem segments | slowest block | main stem | sum    | speedup | bound | core ms |
| --------- | ------------------ | ------------- | --------- | ------ | ------- | ----- | ------- |
| 1         | 0                  | 25.719        | 0         | 25.719 | 1.0     | 1.0   | 25.7    |
| 8         | 132                | 3.163         | 0.043     | 3.206  | 8.0     | 7.9   | 24.9    |
| 16        | 291                | 1.393         | 0.086     | 1.480  | 17.4    | 14.8  | 21.0    |
| 32        | 548                | 0.578         | 0.150     | 0.729  | 35.3    | 24.7  | 17.5    |
| 64        | 962                | 0.268         | 0.276     | 0.544  | 47.3    | 31.2  | 16.4    |

`sum` = the slowest block + the main stem. `bound` =
`n_seg / (largest block + main stem)`. `core ms` = the blocks and the
main stem added up: what one core would take running them one after
another.

- No block is much slower than the others (the slowest is within 7%
  of the typical one), and no process started late.
- The speedup is ABOVE the bound from 16 processes on, because the
  work is cheaper in a small block: 18.3 ns per segment-hour for the
  whole network, about 12 in a block of 900 segments. The `core ms`
  column says the same: blocks run one after another on ONE core
  would take 16.4 ms, 1.6 times less than the whole network.
- At 64 the main stem is half the time; at 16 it is 6%.

### 8.2 The same, with the kernel copy

`campaign --copy`, Nov 25, 2026. `sum` ms:

| processes | package kernel | kernel copy | copy / package |
| --------- | -------------- | ----------- | -------------- |
| 1         | 25.72          | 28.61       | 1.11           |
| 8         | 3.21           | 3.57        | 1.11           |
| 16        | 1.48           | 1.65        | 1.12           |
| 32        | 0.73           | 0.93        | 1.27           |
| 64        | 0.54           | 0.70        | 1.28           |

One campaign each, a day apart. The 11% is steady from 1 to 16
processes; Claude takes it as the cost of the two added index reads
per segment per hour (`given_index[jseg]`, `sent_index[jseg]`). The
main stem's rows nearly double with the given outlets: 0.086 to 0.112
ms at 16, 0.276 to 0.390 at 64.

### 8.3 Under MPI, with the messages

`experiments/dag_channel/channel_subtree_mpi.py`: rank r runs block r;
one `Gatherv`
puts every rank's `outflow_sent` into rank 0's `outflow_given` (no
copy on rank 0); rank 0 runs the main stem; one `Gatherv` per output
array, which rank 0 then puts into the whole network's order. CONUS,
Hovenweep, Nov 25, 2026, one run per count, `seg_outflow` gathered,
rank 0's medians in ms per step:

| ranks | step  | block | outlet message | main stem | output gather | against 25.7 ms |
| ----- | ----- | ----- | -------------- | --------- | ------------- | --------------- |
| 1     | 28.71 | 28.57 | 0.009          | 0.008     | 0.118         | 0.9             |
| 8     | 3.77  | 3.40  | 0.104          | 0.066     | 0.195         | 6.8             |
| 16    | 1.76  | 1.36  | 0.030          | 0.124     | 0.240         | 14.6            |
| 32    | 1.24  | 0.66  | 0.058          | 0.229     | 0.290         | 20.7            |
| 64    | 1.17  | 0.32  | 0.114          | 0.425     | 0.309         | 21.9            |

- The bit-for-bit check passed at every count.
- The outlet message is cheap. Its time includes the wait for the
  slowest rank's block.
- The cost to design around is the gather of an OUTPUT array to
  rank 0: 0.2 to 0.3 ms per array per step. About 0.1 of it is
  putting the values into the whole network's order (it is 0.118 at
  1 rank, where nothing is sent). The CONUS control file asks for
  three segment variables.
- Past 32 ranks the step is flat: at 64 the main stem and the gather
  are 0.73 of the 1.17 ms.
- The mean step equals the median at every count; the largest step
  is about 8 ms. (On LaNueva at 8 ranks some steps stall: ucb's
  median is 0.24 ms, its mean 4.5 ms, its largest 403 ms. Hovenweep
  does not do this.)

### 8.4 Small domains, LaNueva

- ucb at 8 processes: 6.4 times faster (bound 5.8). The blocks one
  after another on one core: 0.17 ms against 0.239 for the whole
  network. drb shows no such gain.
- The kernel copy is about 20% slower than the package kernel there
  (ucb, whole network: 0.292 against 0.241 ms).

## 9. Literature

The PDFs are in `experiments/dag_channel/papers/` (untracked; the
publishers refuse
automated fetches, JLM downloaded them).

- **Mizukami et al. 2021**, JAMES, doi 10.1029/2020MS002434
  (mizuRoute). The cut of section 6 is theirs: cut size = reaches /
  tasks; subtrees packed largest first onto the least loaded MPI
  task, the small ones onto the main stem's task. They cut the main
  stem again, by Strahler order, into branches for OpenMP threads.
  Read by Claude off the log plots of their Figure 7, so
  approximate: on the Mississippi their IRF routing goes from 45 ms
  serial to 1.6 ms at 32 MPI tasks, with no gain past 20 to 30 tasks
  (their text); 16 OpenMP threads alone gave 2.8 times (IRF) and 4.6
  times (KWT).
- **Yang et al. 2024**, Water 16(14) 1965, doi 10.3390/w16141965.
  Not measured on a machine: a "conceptual machine", the same formula
  as the levels bound of section 4. Yangtze: 53,600 reaches, longest
  path 1,042 (segments per level 51; CONUS is 150). Giving each reach
  its LATEST allowed level (counted from the outlet) instead of its
  earliest holds 80% efficiency to 25 processors instead of 14. Their
  breaks of the main stem use approximate inflow.
- **David et al. 2015** (RAPID), doi 10.1002/2014WR016650:
  approximate inflow at the boundaries between sub-basins, 8 times at
  16 cores on the Mississippi. Not exact, so not used here.

Our 14.6 times at 16 ranks and flat past 32 is the same shape as
mizuRoute's result, from the same cut.

## 10. The earlier note in `RESEARCH_NOTES/`

`RESEARCH_NOTES/river-routing-dag-vs-parallel.md` asks a different
question: drop the order by giving each segment the PREVIOUS
substep's upstream outflow, at the price of changed answers. Its own
advice was to measure first what the order allows without changing
any answer ("Do this before breaking the DAG"; its experiments 1 and
5). That is what this branch did:

- Its experiment 1, the level profile: section 4 (CONUS 391 levels,
  150 segments per level; its estimate of the width from Hack's law
  is replaced by the measured widths). The distributions of K, `ts`
  and `c0` in that experiment are NOT done.
- Its experiment 5, the exact baseline that any approximate scheme
  must beat: 14.6 times at 16 ranks, 21.9 at 64, with every answer
  unchanged. The baseline here is by subtrees over processes, not by
  levels with vectorized loops as the note proposed.
- Its experiments 2 to 4 (lagged inflow, lag compensation, halo
  reaches) are not done. With the exact cut at 1.2 to 1.8 ms per
  CONUS step, the channel is no longer the largest part of a 16-rank
  step, which removes the present reason to do them.

## 11. What is not measured

- A gather per window. (Section 13.5 has the gather of three names
  at each step: 2.72 ms on rank 0 on CONUS at 16 ranks.)
- Within that gather, the receive and the reordering on rank 0.
- Within rank 0's collect of the segment output (8.9 ms per CONUS
  step), the copy and the write of a full chunk.
- The read of the forcing file by the first run of an allocation
  against a later run (section 13.5 infers about 4 ms per step).
- Other processes on the segment grid (stream temperature, a
  FlowGraph).
- A second cut of the main stem, which is what a gain past 32 ranks
  needs (Mizukami's Strahler branches, or the levels of section 4
  inside the main stem).
- The latest-level order of Yang 2024 in `network_speedup_bound.py`.
- Any rank count but 16 for the package class on CONUS.

## 12. How to run the scripts

All three are in `experiments/dag_channel/`. Each script's
docstring is its manual. From the repo root, with `/tmp/dag_channel`
made first:

```
python experiments/dag_channel/network_speedup_bound.py test_data/drb_2yr/parameters_dis_seg.nc --widths
python experiments/dag_channel/channel_subtree_timing.py save <translation yaml or PRMS control file> /tmp/dag_channel/drb_2yr.npz
python experiments/dag_channel/channel_subtree_timing.py verify /tmp/dag_channel/drb_2yr.npz --blocks 8
python experiments/dag_channel/channel_subtree_timing.py campaign /tmp/dag_channel/drb_2yr.npz --local --copy
mpirun -n 8 python experiments/dag_channel/channel_subtree_mpi.py /tmp/dag_channel/drb_2yr.npz
```

On Hovenweep, inside an `salloc` allocation (`campaign` calls `srun`
itself):

```
python channel_subtree_timing.py campaign conus_channel_args.npz --copy
srun -n 16 -c 1 --mem=0 python channel_subtree_mpi.py conus_channel_args.npz
```

## 13. Design in `ModelMPI`

Written and built by Claude on Nov 24-25, 2026 while JLM was away
("You may implement and run checks"), each choice a proposal, and
committed as one on Nov 25. The default MPI path is unchanged: the
divided channel is used only when the caller names its class.

**JLM's decisions, Nov 27, 2026,** after the CONUS timings of section
13.5:

| choice                                      | decision                                                                                                                                            |
| ------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| who makes the messages (13.2, 1)            | as built: hand-written, the segment grid stays a serial grid                                                                                        |
| what rank 0 is given, and when (13.2, 2)    | as built: at each step. A window would give up a channel that something on the hru grid reads at each step                                          |
| restart (13.2, 3)                           | as built                                                                                                                                            |
| "rank 0 only" (13.2, 4)                     | as built: the rule, with the one exception                                                                                                          |
| the other segment processes (13.2, 5)       | as built                                                                                                                                            |
| what a rank holds (13.3)                    | as built: copies of its block's rows. A view is not possible: the rows are scattered through the segment dim                                        |
| one kernel or two (13.3)                    | ONE: `PRMSChannel._calculate` takes the four block arguments (changed Nov 27; the serial path's kernel is edited)                                   |
| how it is asked for (13.1)                  | as built: the caller names the class. Whether the MPI one-liners should choose it themselves, as they turn each `Map` into a `MapMPI`, is for later |
| a threaded channel for installs without MPI | no (section 5)                                                                                                                                      |

### 13.1 What is built

| file                                                | what                                                                                                              |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `pws_phoenix/hydrology/prms_channel_mpi.py` (new)   | `subtree_blocks`, `sent_columns` (the cut); `PRMSChannelMPI(PRMSChannel)`                                         |
| `pws_phoenix/hydrology/prms_channel.py`             | `_calculate` takes four more arguments, empty in a serial run (Nov 27)                                            |
| `pws_phoenix/model.py`                              | `ModelMPI._decompose_processes` (new, called last in `_build`); three places in `run()`; one in `write_restart()` |
| `pws_phoenix/prms_translate/assemble_mpi.py`        | `replace_classes={slot: class}` on `mpi_model_from_control` and `mpi_model_from_translation`                      |
| `tests/test_prms_channel_blocks.py` (new, serial)   | the cut, the kernel, the order of the adds, the build's raises                                                    |
| `tests/test_prms_channel_divided_mpi.py` (new, MPI) | the class under `ModelMPI` against `PRMSChannel` on rank 0                                                        |
| `tests/test_benchmark_coverage.py`                  | `PRMSChannelMPI` listed as not benchmarked                                                                        |
| `experiments/conus_mpi/conus_mpi_output_run.py`     | `--channel-divided`, `--same-store A B`                                                                           |

How it is asked for:

```python
from pws_phoenix.hydrology.prms_channel_mpi import PRMSChannelMPI

model = mpi_model_from_translation(
    yaml, control, replace_classes={"prms_channel": PRMSChannelMPI}
)
```

or `"class": PRMSChannelMPI` in a hand-written `process_dict`.

### 13.2 The five questions

**1. Hand-written messages, or a segment grid decomposed by
mpixarray? Chosen: hand-written (mpi4py), on the segment grid as it
is today.** The segment grid stays a serial grid, held whole by every
rank and fed by `MapMPI`. `PRMSChannelMPI` is to `PRMSChannel` what
`MapMPI` is to `Map`: the caller names the class, `ModelMPI` calls
its `set_decomposition(comm, names_each_step)` once at the build, and
the class makes its own messages. Reasons:

- `ModelMPI` relies on mpixarray dividing a dim into contiguous
  blocks in rank order (`model.py`: "scheme "single" = contiguous
  rank-ordered blocks"). A block of subtrees is not contiguous in the
  segment dim. The segments would have to be stored in block order
  and every output put back.
- mpixarray streams ONE decomposed dataset. A second decomposed grid
  needs two streams stepped together, which is the open question to
  the mpixarray developer (`CLAUDE.md` "Input structuring").
- The main stem is not a block like the others: one rank routes it
  after all the others, with their outlets' 24 hourly values. Claude
  knows of no mpixarray call for that; its source is outside the
  project directory and was not read.
- The messages are cheap (section 8.3: the outlet message is 0.03 to
  0.1 ms per CONUS step).

What it costs: mpi4py code in a process module, where until now only
`maps.py` and `model.py` had any. `CLAUDE.md` says of FlowGraph "No
FlowGraph MPI code"; this is the first process with MPI code.

**2. Output gathered per step, per window, or put in order only at
the write? Chosen: per step, and only the variables rank 0 reads.**
At the build `ModelMPI._decompose_processes` works out
`names_each_step`: the channel's variables that are requested output,
or an input of another process on the segment grid, or the source of
a Map. After the main stem, ONE `Gatherv` carries all of those names
(a `(rows, names)` array per rank), and rank 0 writes each into the
grid dataset's array in the grid's order. The rank-0 zarr `Output`
and every other process read the dataset exactly as today.

- Measured in the scripts: 0.2 to 0.3 ms per variable per CONUS
  step with one `Gatherv` per variable, of which about 0.1 is the
  reordering on rank 0. The package sends all names in one message.
  On CONUS at 16 ranks the gather of three names is 2.72 ms per
  step on rank 0 (section 13.5), against 0.6 to 0.9 ms for three
  names by the scripts' number. Not explained: the package's message
  is `(rows, names)`, so each name is read and written with a stride.
- Per window: each rank would keep `(depth, rows)` of each name and
  send once per window. It saves the message, not the reordering,
  and the zarr `Output` would need a way to take a window at once.
  It also cannot serve a process on rank 0 that reads the variable
  every step.
- In order only at the write: `Output` would keep the gathered rows
  in block order and permute a whole chunk when it writes. It saves
  the 0.1 ms per variable per step, for output-only names.
- Neither is built. On CONUS at 16 ranks the gather of three output
  names is 2.72 ms of a 42.72 ms step with output (section 13.5),
  where the two writes are about 27 ms.

**3. Restart. Chosen: the file format and `write_restart` /
`restart_read` are unchanged.** `ModelMPI.write_restart` first calls
`gather_all()` (every variable of every segment to rank 0), then
writes the segment grid from rank 0's copy as before. A restart is
read as before: every rank restores the whole segment grid, and
`set_decomposition`, which runs after it, copies each rank's rows.
Supplied initial state takes the same path. Tested: the restart file
is byte for byte the reference's, and a run warm-started from it
equals the reference.

**4. What becomes of "serial grids run on rank 0 only"? Chosen: it
stays the rule, with one named exception.** A serial-grid process
that has `set_decomposition()` runs on every rank and is never called
through `_call_alone`. Everything else on a serial grid still runs on
rank 0 only. On rank 0 the grid dataset holds the channel's
`names_each_step` at every step and all of its variables after
`run()` and in `write_restart()`. On the other ranks it keeps the
values of the build, which is today's rule. `control
["serial_grids_all_ranks"]` with a divided process raises at the
build (only rank 0 is given the channel's values).

**5. The other processes on the segment grid. Chosen: they stay on
rank 0 and read the channel from the grid dataset.** Tested with
drb's stream temperature control file: hydraulic geometry reads
`seg_outflow`, which is not a requested output there, so it is in
`names_each_step` only because a process reads it; every variable of
hydraulic geometry and stream temperature equals the reference.
What raises at the build:

- an input of the divided process that is not fed by a `MapMPI` from
  the distributed grid (only rank 0 would hold it: a time-varying
  segment input, or the output of a rank-0 process);
- another process that declares one of the channel's variables as a
  `mutable_input` (its edit would not reach the ranks);
- a budget or python-attribute restart state on the divided process.

### 13.3 What a rank holds, and the kernel

- Each rank holds ITS OWN COPY of its block's rows of the 20 arrays
  the kernel takes, cut out and numbered again at
  `set_decomposition` (rank 0 holds two such blocks: its subtrees and
  the main stem). This is a second set of arrays for the channel's
  names, which the "one ndarray per name" rule otherwise forbids. The
  reason is the measurement of section 8.1: 18.3 ns per segment-hour
  on the whole network, about 12 in a block of 900. The alternative,
  a rank running the kernel over a part of `segment_order` on the
  whole-network arrays, needs no copies and no gather on rank 0 for
  its own rows, but every whole-array line of the kernel
  (`seg_upstream_inflow[:] = _ZERO_CFS`, 24 times a step) would have
  to become a loop over the rank's segments. Not measured.
- The kernel is `PRMSChannel._calculate`, ONE kernel for the whole
  network and for a block. It has four more arguments and three
  short loops over them, all OUTSIDE the loop over segments:

```python
for ihr in range(24):
    seg_upstream_inflow[:] = _ZERO_CFS
    # BLOCK (the main stem only)
    for kk in range(given_rows.shape[0]):
        seg_lateral_inflow[given_rows[kk]] = outflow_given[kk, ihr]
    for jseg in segment_order:
        ...  # the routing lines, as before
    # BLOCK (a block of subtrees only)
    for kk in range(sent_rows.shape[0]):
        outflow_sent[kk, ihr] = outflow_ts[sent_rows[kk]]
```

A given row (section 7) is no longer a branch in the loop. It is
data: its `tsi = -1` and `ts = 1.0` make the kernel's own lines
compute `outflow_ts = inflow_ts`, and each hour its lateral inflow
is set to the outflow it was given. The row then adds exactly that
value to the segment it drains into, at its place in the order.

- Until Nov 27, 2026 this was a second kernel (`_calculate_block`)
  with the same body. JLM chose one kernel if the serial run does not
  pay for it. Measured that day, the kernel with the four arguments
  EMPTY against the kernel without them, each on the same two copies
  of the arrays, ms per call:

| network                                   | segments | machine   | without | with, empty | ratio |
| ----------------------------------------- | -------- | --------- | ------- | ----------- | ----- |
| drb_2yr                                   | 456      | LaNueva   | 0.0360  | 0.0396      | 1.10  |
| ucb_2yr                                   | 1,942    | LaNueva   | 0.2464  | 0.2632      | 1.07  |
| ucb 30 times                              | 58,260   | LaNueva   | 22.49   | 22.40       | 1.00  |
| ucb 30 times, segments numbered at random | 58,260   | LaNueva   | 31.81   | 31.68       | 1.00  |
| CONUS                                     | 58,489   | Hovenweep | 25.97   | 26.01       | 1.00  |

On the second copy of the arrays the ratios are 1.10, 1.07, 0.99,
0.99 and 1.00. The cost is on the small networks only, where the
kernel takes 0.04 and 0.25 ms per step. There no single added loop
is the cause: each alone costs 0 to 4%, the four arguments without
a loop 1 to 2%. Holding the routing lines once in helper functions
under two drivers was also tried: 3 to 6% in serial on the same
two networks.

- A caution for any such timing: on the large networks the SAME
  kernel differs by up to 12% between two copies of the same arrays
  (where they sit in memory). A kernel timed on its own copy only is
  credited with that; the first run of this comparison was, and
  showed the merged kernel 9 to 12% faster.
- The kernel units test (`tests/test_kernel_units.py`) has a given
  row and a sent row, so the three loops' lines run under pint.

### 13.4 What is checked

All on LaNueva, environment `pwpx_mpi`.

- `tests/test_prms_channel_blocks.py` (54 tests, no MPI): on drb,
  ucb and a ucb with
  600 segments re-pointed one segment further down (189 segments
  with 3 or more draining in), 1 to 33 blocks driven as the ranks
  drive them equal `PRMSChannel` in a serial Model on 4 days, every
  variable of every segment, as 64-bit patterns. On the re-pointed
  network the given rows put first in REVERSE order change 7 of the
  10 arrays, so the test can see a wrong order. (Put first in their
  own order they change nothing there: the first two adds into a
  segment commute.)
- `tests/test_prms_channel_divided_mpi.py` (24 tests), at 2, 3, 4
  and 7 ranks, for drb's `nhm.control` and its
  `nhm_stream_temp.control`: byte for byte against `PRMSChannel` on
  rank 0 for the zarr output of every step, every segment-grid
  variable after `run()`, the restart file, and a warm-started
  second period.
- ucb_2yr (1,942 segments) through
  `experiments/conus_mpi/conus_mpi_output_run.py`,
  the control file's four segment output variables: 366 days at 4
  ranks, 60 days at 1 rank (one block, no main stem) and at 12 ranks
  (main stem 119 segments, given 100 outlets). `--same-store` prints
  `SAME` for each.
- `ruff`, `mypy` and the whole sweep `tests/run_tests.sh` (the serial
  suite, 733 tests, and the 26 MPI files at 4 ranks) pass with these
  changes.
- CONUS on Hovenweep at 16 ranks, 366 days: section 13.5.
- NOT checked: a rank count above 16; the restart file and a warm
  start on any domain but drb.

### 13.5 On CONUS

Hovenweep, Nov 26, 2026 (JLM's runs), one node, 16 ranks, 366 days
from the start of the record, window depth 183, the whole model
(114,958 hrus, 58,489 segments), one run each, all in one allocation:

|                                | channel on rank 0 | channel divided |                         |
| ------------------------------ | ----------------- | --------------- | ----------------------- |
| no output, ms per step         | 46.52             | 14.85           | 3.1 times, 31.7 ms less |
| with output, ms per step       | 66.33             | 41.68           | 1.6 times, 24.7 ms less |
| with output less no output     | 19.81             | 26.83           | 7.0 ms more             |
| build, s (no output / with)    | 62.3 / 65.0       | 57.9 / 64.5     |                         |
| largest rank's peak memory, MB | 7,728             | 7,730           |                         |

- The output is 31 hru variables to the NetCDF file (10.44 GB) and
  `seg_outflow`, `seg_lateral_inflow`, `seg_upstream_inflow` to the
  rank-0 zarr store (0.44 GB). With output, rank 0 is given those
  three names at each step; without, it is given none.
- `--same-store` on the two zarr stores: `values_not_equal=0` for
  each of the three variables, `(366, 58489)`, and `SAME`.
- The cut: 3,635 to 3,652 segments on each rank, a main stem of 291
  segments, given the outflow of 249 outlets.
- The build is not slower with the cut (it is recomputed at every
  build by python loops over the segments).
- The same run with the channel on rank 0 and no output took 38.5 ms
  per step on Nov 24 and 46.52 here: compare within one allocation.
- Claude's inference before the runs was 6 to 8 ms for the divided
  step without output; it is 14.85. The pieces are below.

**The pieces of the step.** The same four runs again on Nov 27, 2026
(one allocation, in the order of the columns), with `--time-pieces`:
`experiments/conus_mpi/conus_mpi_output_run.py` then times each call
`ModelMPI.run`
makes at a step, on every rank. ms per step, rank 0 / the median of
the 16 ranks (for a row of several calls, the sum of their medians):

|                                        | no output, rank 0 | no output, divided | output, rank 0 | output, divided |
| -------------------------------------- | ----------------- | ------------------ | -------------- | --------------- |
| the 7 `advance`                        | 0.11 / 0.43       | 0.50 / 0.37        | 0.12 / 0.41    | 0.14 / 0.32     |
| the 6 hru `calculate`                  | 4.51 / 5.55       | 5.46 / 5.52        | 3.75 / 5.31    | 4.96 / 5.32     |
| the 3 `MapMPI.apply`                   | 7.03 / 31.89      | 3.17 / 3.70        | 3.59 / 39.84   | 3.12 / 13.17    |
| `prms_channel.calculate`               | 29.85 / 0         | 2.09 / 1.67        | 31.04 / 0      | 4.57 / 2.31     |
| of it: the gather at each step         |                   | 0.005 / 0.002      |                | 2.72 / 0.74     |
| `gather_all` after the last step       |                   | 0.01 / 0.00        |                | 0.42 / 0.10     |
| rank 0's collect of the segment output |                   |                    | 8.74 / 0       | 8.86 / 0        |
| the rest of `run()`                    | 3.34 / 6.78       | 2.37 / 2.35        | 20.12 / 21.44  | 20.65 / 21.24   |
| `run()`                                | 44.83             | 13.59              | 67.36          | 42.72           |

A call that ends in a message includes the wait for the slowest rank:
with the channel on rank 0 the other ranks wait for it in the next
step's first `apply` (29.4 and 37.2 ms). "The rest of `run()`" is the
run less the pieces: the window reads, the refill of the input
buffers, the copy of each hru output row and the window writes.

The divided channel's `calculate` on rank 0, without output / with:

|                                     | ms per step  |
| ----------------------------------- | ------------ |
| the block: `take_inputs`            | 0.09 / 0.09  |
| the block: the kernel               | 1.50 / 1.43  |
| the main stem: `take_inputs`        | 0.05 / 0.02  |
| the main stem: the kernel           | 0.25 / 0.18  |
| the outlets' `Gatherv` and the rest | 0.20 / 0.13  |
| the gather at each step             | 0.005 / 2.72 |

- **The channel** goes from 29.85 ms on rank 0 to 2.09 ms, 14.3
  times, as the scripts found (section 8.3). A block's kernel takes
  1.43 to 1.63 ms over the ranks: 16 to 19 ns per segment per
  routing hour, against 18.3 on one core (section 2).
- **The 13.59 ms of the divided step without output** are the hru
  kernels (5.5), the three `MapMPI.apply` (3.2 to 3.7), the rest of
  `run()` (2.4), the channel (2.1) and the `advance` calls (0.4 to
  0.5). The channel is 15% of the step; the three `apply`, each an
  `Allreduce` of 58,489 values, are more.
- **The gather of three names at each step** is 2.72 ms on rank 0,
  where the scripts' number gives 0.6 to 0.9 (section 13.2). Rank 0
  reaches that `Gatherv` last (it routes the main stem first), so
  the 2.72 ms are its own work: the receive from 15 ranks and the
  reordering of three arrays. Which of the two is not timed.
- **The 7.0 ms of Nov 26** (6.6 here) are not the gather alone.
  About 3.1 ms are the gather (2.72 at each step, 0.42 for
  `gather_all`). About 4 ms are in the FIRST run of the allocation,
  the one with the channel on rank 0 and no output: there the other
  ranks' rest of `run()` is 6.78 ms where the next run's is 2.35,
  and rank 0 spends 4.5 ms in the first `apply` where it spends 0.9
  to 1.0 in the other runs. Claude's reading, not measured: the
  first run reads the forcing file before the machine holds it in
  memory. So that run's 44.83 ms hold about 4 ms that are not the
  channel, on Nov 26 as well (it was first there too).
- **With output and the channel divided**, rank 0's collect of the
  three segment variables into the zarr store is 8.86 ms per step,
  and the other ranks wait for it (10.9 ms in their first `apply`).
  The copy is 1.4 MB per step; the write of each full chunk is
  inside the same call and is not timed apart. The rest of `run()`
  is 18 ms more than without output: the NetCDF write of the 31 hru
  variables, 10.44 GB.

**Rank 0's zarr write, alone** (Nov 28, 2026).
`experiments/dag_channel/segment_output_timing.py` does what
`data_io.Output` does
(a row per variable copied at each step, the full buffer written as a
region) on pywatershed's ucb_2yr answers for the same three
variables, set side by side 30 times, each copy times its own factor:
58,260 segments, 366 days, 512 MB. One core on Hovenweep, as a rank
has, the second of two repeats:

| the zarr array                                          | ms per step | store, MB |
| ------------------------------------------------------- | ----------- | --------- |
| as `Output` created it (zstd, 365 days by all segments) | 10.5        | 445       |
| blosc lz4 on shuffled bytes                             | 4.7         | 462       |
| blosc zstd on shuffled bytes                            | 16.0        | 430       |
| no compressor                                           | 4.9         | 1021      |
| no compressor, stored as float32                        | 2.8         | 510       |
| zstd, stored as float32                                 | 5.6         | 221       |
| zstd, 16 chunks along `nsegment`                        | 11.1        | 444       |
| zstd, a chunk of 30 days                                | 9.0         | 445       |

- The copy of the rows is 0.2 ms per step. The rest is the write of
  each full chunk, and with zstd most of that is the compression,
  which saves 13% of the bytes. The store is 445 MB as on CONUS
  (0.44 GB), and the 10.5 ms are near the 8.9 ms of the CONUS run.
- Without a compressor zarr writes the last partial chunk whole: 366
  days in chunks of 365 store twice the bytes.
- 16 chunks along `nsegment` gain nothing on one core. With 8 cores
  (`srun -c 8`) they take 6.2 ms against 17.4 for one chunk, zarr
  compressing the chunks on threads; that whole run was slower than
  the one on one core, cause not known.
- A rank cannot write its own segments: a zarr chunk is one
  contiguous range of them and a rank's rows are scattered.
- **Done, JLM's decision, Nov 28, 2026:**
  `control["output_serial_zarr_compressor"]`, `"lz4"` by default
  (`"zstd"` or `None` otherwise), in `Model` and in `ModelMPI`. The
  CONUS step with output, timed again with it, is below ("With
  output, one year and the whole record").

**The messages of the three `MapMPI.apply`, alone** (Nov 28, 2026).
`experiments/dag_channel/map_message_timing.py`, no model: on each of
16 ranks a
partial product on 58,489 segments for each of three Maps, nonzero on
3,664 to 4,020 of them; a segment's owner drawn at random. Hovenweep,
ms per step for the three Maps, two runs:

|                                                                   | run 1 | run 2 |
| ----------------------------------------------------------------- | ----- | ----- |
| 3 `Allreduce` (what `MapMPI.apply` does)                          | 1.53  | 1.72  |
| 1 `Allreduce` of the three                                        | 1.57  | 1.76  |
| 3 `Reduce` to rank 0                                              | 1.08  | 1.16  |
| each rank sends each owner its segments' values (one `Alltoallv`) | 0.59  | 0.93  |
| of it: the copies, without the message                            | 0.43  | 0.65  |

- The bare messages are 1.5 to 1.7 ms of the 3.2 to 3.7 ms the model
  spends in the three `apply`. The rest is not timed apart (the
  partial products, the wait for the slowest rank's hru kernels).
- Sending to the owners saves 0.8 to 0.9 ms as scripted; its message
  is 0.15 to 0.29 ms and its copies (the whole grid zeroed on every
  rank) could be leaner. It needs a Map that knows the channel's cut,
  and a segment's lateral inflow would be held only where it is
  routed.
- One `Allreduce` for the three gains nothing.
- **JLM's decision, Nov 28, 2026: the Maps stay as they are.**
- LaNueva's MPICH 5.0.2 (`ch4:ofi`) cannot time this: an `Allreduce`
  of 1,000 values takes 12 ms at 8 ranks (0.44 ms for 58,489 at 4).

**More ranks, and the cap** (Nov 28, 2026, Hovenweep, one node, no
output, 366 days, `--time-pieces`). ms per step: the median of the
ranks (for a row of several calls, the sum of their medians), the
channel's rows on rank 0.

|                                         | 16 ranks | 32    | 64    | 64, 32 blocks |
| --------------------------------------- | -------- | ----- | ----- | ------------- |
| `run()`                                 | 13.52    | 13.23 | 14.81 | 17.11         |
| the 6 hru `calculate`                   | 5.45     | 3.96  | 2.24  | 2.34          |
| the 3 `MapMPI.apply`                    | 3.75     | 5.76  | 6.43  | 6.54          |
| of them: the second, alone              | 1.11     | 1.69  | 1.63  | 1.64          |
| `prms_channel.calculate`, rank 0        | 1.98     | 1.65  | 1.78  | 1.86          |
| of it: the block's kernel               | 1.44     | 0.75  | 0.39  | 0.86          |
| of it: the main stem's kernel           | 0.25     | 0.48  | 0.82  | 0.41          |
| of it: the outlets' `Gatherv`, the rest | 0.15     | 0.23  | 0.38  | 0.43          |
| the rest of `run()`                     | 2.37     | 2.31  | 5.40  | 7.02          |
| build, s                                | 57       | 126   | 428   | 368           |
| peak memory, the ranks summed, GB       | 124      | 247   | 494   | 491           |

- **The step does not get shorter with more ranks.** The hru kernels
  do (5.45 to 2.24 ms); the three `apply` grow by more from 16 to 32.
- **A `MapMPI.apply` costs 1.1 ms at 16 ranks and 1.6 to 1.7 at 32
  and 64.** The second and the third hold no wait (the ranks meet in
  the first) and take the same time on every rank. The script above
  gave 0.5 ms each at 16 ranks: the difference is in the `Allreduce`
  inside the model, cause not found. At 32 and 64 ranks the three
  are the largest piece of the step.
- **The channel is 2 ms or less at every count.** A block's kernel
  scales with its size; the main stem and the outlets' message grow.
  Against the 29.85 ms of rank 0 alone: 15.1, 18.1 and 16.8 times.
  The rule of section 13.6 (`nsegment` over the largest block, the
  main stem and its outlets) gives 14.0, 20.7 and 21.2: a main stem
  segment costs about twice a block's.
- **The cap gains nothing:** 64 ranks with `n_blocks_max = 32` take
  1.86 ms against 1.78. The main stem's kernel halves, and the block
  of 1,811 segments takes 0.86 to 1.09 ms over the ranks where it
  takes 0.73 to 0.77 at 32 ranks. The default stays `None`.
- **Every rank peaks at 7.7 GB whatever the rank count:**
  `mpi_model_from_translation` assembles the whole domain on each
  rank. The 64-rank runs hold 494 GB and are not repeatable to
  better than 2 ms (the rest of `run()`, 5.40 and 7.02). At 128 ranks
  the build stops (`ArrayMemoryError` in `compute_soltabs`).

**The three `MapMPI.apply` in two parts, and a leaner partial
product** (Nov 30, 2026, Hovenweep, one node, no output, 366 days,
the channel divided). `map_message_timing.py` (no model), ms per
step for the three Maps, median, second repeat:

| ranks | 3 `Allreduce` | 3 `Reduce` | to the owners | of it: the copies |
| ----- | ------------- | ---------- | ------------- | ----------------- |
| 16    | 1.54          | 1.08       | 0.60          | 0.42              |
| 32    | 2.26          | 1.52       | 0.57          | 0.40              |
| 64    | 2.41          | 1.60       | 0.59          | 0.40              |
| 128   | 2.49          | 1.68       | 0.82          | 0.48              |

`--time-pieces` now times each `MapMPI.apply` as its partial product
and its `Allreduce`. The second and third `apply` (they hold no
wait), ms EACH, median:

|                                      | partial product | `Allreduce`  | `apply`      |
| ------------------------------------ | --------------- | ------------ | ------------ |
| 16 ranks, every target row           | 0.35            | 0.76         | 1.12         |
| 16 ranks, the rows with entries only | 0.08 to 0.09    | 0.88 to 0.89 | 0.97 to 0.98 |
| 32 ranks, every target row           | 0.58            | 1.09         | 1.67         |
| 32 ranks, the rows with entries only | 0.07            | 1.31 to 1.32 | 1.38 to 1.39 |

- **The partial product looped over all 58,489 target rows on every
  rank**, though a rank's columns reach a few thousand; its cost
  grew with the rank count. Since Nov 30, 2026 `MapMPI` loops over
  the rows with entries only (`_apply_sparse_rows`; the other rows of
  `_partial` are zeroed once, at bind). Answers unchanged (the full
  suite).
- **Half of the gain moved into the `Allreduce`** (0.12 ms more at
  16 ranks, 0.22 at 32). Claude's reading, not measured: the old loop
  wrote the whole `_partial` and left it in cache; now the
  `Allreduce` is the first to touch most of it. The three Maps gain
  about 0.45 ms per step at 16 ranks and 0.85 at 32.
- **The step:** 13.28 ms at 16 ranks, 11.82 at 32 (13.23 on Nov 28).
- **The `Allreduce` in the model costs about 1.5 times the
  script's** (0.88 against 0.51 at 16 ranks, 1.31 against 0.75 at
  32). Cause not found.
- What is left of the Maps is the `Allreduce`: 2.7 ms per step at 16
  ranks, 4.0 at 32. "To the owners" costs 0.6 for the three at 16 to
  64 ranks in the script. **JLM's decision, Nov 30, 2026: on ice**
  until the model runs across nodes and the build holds only a
  rank's block (section 13.6).
- A run's first call of a newly changed numba kernel compiles it
  inside the timed piece (0.35 ms per step over 366 days for
  `sroff_vol` at 16 ranks, 0.066 in the next run).

**The 7.7 GB per rank was the missing preprocessed file** (Nov 30,
2026, Hovenweep). The CONUS translation's yaml held
`preprocessed_file: null`, so every rank ran `compute_soltabs` on the
whole domain (`prms_translate/assemble.py`, `_assemble`: the soltabs
come from the preprocessed file when the yaml names one, otherwise
they are derived). The file was written once, in one process, with
`translate_domain <control file> --out <domain> --only preprocessed`
(677 MB), and named in the yaml. No code changed. No output, 366
days, the channel divided, ms per step (medians; the channel on
rank 0):

| ranks | step  | hru kernels | 3 Maps | channel | of it: main stem run | rest of `run()` | build, s | peak per rank, MB |
| ----- | ----- | ----------- | ------ | ------- | -------------------- | --------------- | -------- | ----------------- |
| 16    | 13.22 | 5.5         | 3.8    | 2.0     | 0.23                 | 2.3             | 3.9      | 1,577             |
| 64    | 8.70  | 1.9         | 4.2    | 1.6     | 0.81                 | 2.0             | 9.8      | 1,579             |
| 128   | 8.38  | 1.0         | 4.7    | 2.1     | 1.32                 | 2.2             | 10.4     | 1,579             |

(The 16-rank pieces are from the run with `--time-pieces` before
the file, 13.28 ms; the pieces do not depend on the build.)

- **The build:** 7,727 MB per rank and 58.5 s at 16 ranks became
  1,577 MB and 3.9 s; 428 s at 64 ranks became 9.8 s. **128 ranks
  build on one node** (202 GB summed).
- **The same answers:** one year at 16 ranks with output, its
  segment store against the store of Nov 28 (soltabs derived in the
  run): `values_not_equal=0` for the three variables, `SAME`.
- **From 64 to 128 ranks the step gains 0.3 ms.** At 128 the hru
  kernels are 1.0 ms; the three Maps' `Allreduce` (4.7), the main
  stem (1.32, 1,601 segments given 1,383 outlets) and the rest of
  `run()` (2.2) are the step.
- Each rank still holds the whole parameter file and the whole
  preprocessed file during the build.
- **The trap is closed** (JLM, Nov 30, 2026): every build now reads
  the derived arrays from a preprocessed file, in serial and under
  MPI. `preprocessed=` is a required path; a missing file is written
  once (under MPI by rank 0 alone), a yaml with
  `preprocessed_file: null` raises with the `translate_domain` command,
  and deriving in memory (`write_preprocessed_file=False`) warns at
  every build, with the cost per rank. The rule:
  `docs/design_description.md` "Pre-processing".
- One year WITH output at 16 ranks (the output never filled, since
  Nov 30): 47.74 ms per step against 40.89 on Nov 28. Over one year
  never filling moves the cost from the creation into the first
  writes (the probe below). The whole record: 16.2 minutes in
  float64 and 11.7 in float32, against 24.5 (below, after the probe).

**With output, one year and the whole record** (Nov 28, 2026, 16
ranks, the channel divided, lz4; the whole record is 17,167 days).

|                                                | one year           | whole record       | whole record, no output |
| ---------------------------------------------- | ------------------ | ------------------ | ----------------------- |
| build, s                                       | 71                 | 363                | 65                      |
| run, s                                         | 15                 | 1,097              | 227                     |
| ms per step                                    | 40.89              | 63.88              | 13.20                   |
| rank 0's collect of the segment output         | 3.01               | 3.27               |                         |
| the rest of `run()`, rank 0 / median / largest | 21.1 / 23.9 / 25.5 | 24.6 / 30.1 / 47.7 | 1.5 / 1.4 / 1.5         |
| the first `apply`, median (holds the wait)     | 6.10               | 23.03              | 2.29                    |
| hru NetCDF / segment zarr, GB                  | 10.44 / 0.47       | 490.43 / 22.06     |                         |

- **lz4 in the model:** rank 0's collect is 3.0 ms where it was 8.86
  (Nov 27), but the one-year step only 40.89 where it was 42.72: the
  other ranks' rest of `run()` now sets the pace and rank 0 waits
  for them.
- **The whole record takes 24.5 minutes with output and 5 without.**
  On Nov 24, the channel on rank 0 and zstd: 40m40s.
- **80% of the run with output is output.** Creating the NetCDF file
  takes 298 s of the build. The file holds about 46,600 chunks of one
  window by one rank's block and carries no `_FillValue`
  (`get_fill_value()` is `None`), but HDF5 fills it all the same: see
  "The NetCDF write alone" below. The writes take 870 s of the run,
  50.7 ms per step: 0.56 GB/s, against 1.04 over one year.
- **One rank, or a few, is slower in the writes** (47.7 ms against a
  median of 30.1) and the others wait for it. The probe below finds
  the last rank.
- **The reads cost nothing more over the whole record** (13.20 ms
  per step without output, against 13.52 for the first year).

**The NetCDF write alone** (Nov 29 and 30, 2026).
`experiments/conus_mpi/netcdf_write_probe.py` makes the mpixarray
calls of `ModelMPI` for the streamed output without a model: 31
variables of 17,167 days by 114,958 hrus, 16 ranks, windows of 183
days, a directory of 8 stripes of 4 MB. Seconds, one run each (the
written runs on a shared node):

| the whole record      | create | writes, largest / median rank | close | sum   |
| --------------------- | ------ | ----------------------------- | ----- | ----- |
| as the model wrote it | 315    | 795 / 580                     | 216   | 1,326 |
| never filled          | 0.6    | 613 / 565                     | 51    | 665   |
| never filled, float32 | 0.5    | 362 / 248                     | 116   | 478   |

- **The probe gives the model's cost** (298 s and 870 s above), so
  the cost is in mpixarray, HDF5 and Lustre, not in the model.
- **The creation is a write of the whole file.** After `create()`
  alone every block of the 490 GB is on disk. The time follows the
  bytes, not the chunks: 311 s at depth 183 (46,624 chunks), 298 s at
  depth 366 (23,312), 6.2 s for one year (10.44 GB). With h5py's
  `fill_time="never"` in the declaration it is 0.5 s and no block is
  written.
- **Over one year never filling only moves the cost** (create 6.1 to
  0.4 s, writes 6.6 to 10.7 s, close 0.3 to 1.7 s): the first write
  to a place in the file is the slow one. Over the whole record it
  halves the sum.
- **float32 halves the writes** of the median rank.
- **The last rank is the slow one.** Its block is 7,183 hrus in
  chunks 7,185 wide, and it is the slowest in every run; with 114,960
  hrus (even over 16 ranks) it is not (largest 10.2 s, median 10.0,
  one year). Over the whole record it adds 48 to 215 s; on a
  dev-queue node, 215 to 255 s ("The last rank's partly used tile"
  below).
- **No gain over one year** from HDF5 alignment to the 4 MB stripe
  (and the file is 20% larger), 16 stripes, or independent writes
  (`MPIX_COLLECTIVE_IO=0`).
- **Very likely the partly used tile:** each whole-record run writes
  2 to 3 times faster from some window on (the 45th, 55th and 31st
  here; the 27th to 29th in the runs below, and only with 114,958
  hrus).
- **In the model since Nov 30, 2026:** the streamed output is never
  filled, and `control["output_parallel_netcdf_dtype"]` is
  `"float64"` (default) or `"float32"`
  (`docs/design_description.md` "MPI NetCDF output: never filled at
  creation, float64 or float32").
- **"Never filled" is about the creation only.** HDF5 does not
  write a fill value into the file when it creates it; every value a
  run writes reaches the file, nan included. Only a tile that no
  write reaches (a run that stops early) is undefined; in a new file
  it reads as zeros. The variables carry no `_FillValue`, so a reader
  masks nothing.

**The whole record in the model with both** (Nov 30, 2026; jobs
9548003 and 9548004 under `sbatch`, a node to themselves; 16 ranks,
the channel divided, lz4, the preprocessed file):

|                   | Nov 28 | never filled, float64 | never filled, float32 |
| ----------------- | ------ | --------------------- | --------------------- |
| build, s          | 363    | 11.7                  | 11.0                  |
| run, s            | 1,097  | 944.8                 | 690.0                 |
| finalize, s       |        | 12.4                  | 2.5                   |
| total, min        | 24.5   | 16.2                  | 11.7                  |
| ms per step       | 63.88  | 55.04                 | 40.19                 |
| hru NetCDF, GB    | 490.43 | 490.43                | 245.22                |
| peak per rank, MB |        | 1,702                 | 1,575                 |

- **The same answers:** both segment stores against Nov 28's,
  `values_not_equal=0` for the three variables, `SAME`. float32 is
  the dtype of the hru NetCDF file and of its buffers only; the state
  and rank 0's segment store stay float64.
- **The build, 363 s to 12:** the file's creation (298 s) is gone,
  and the preprocessed file took the rest.
- **The output costs 41.8 ms per step in float64 and 27.0 in
  float32**, over the 13.20 without output. The probe suggested about
  16 and 13 minutes.

**The last rank's partly used tile** (Dec 1, 2026). With 114,958
hrus over 16 ranks mpixarray makes the tiles (HDF5 chunks) 183 days
by 7,185 hrus, the block of the rank that holds hru 0. The last
rank's block is 7,183 hrus: its tile runs two hrus past the end of
the file. The probe, float32, never filled, the whole record, on a
dev-queue node (`salloc`); seconds, one row per run, mpixarray
`6bb2266`:

| hrus    | tiles                                 | write, slowest rank | write, median rank | close | total (run + close) |
| ------- | ------------------------------------- | ------------------- | ------------------ | ----- | ------------------- |
| 114,958 | 183 × 7,185, the last partly used     | 361 (rank 15)       | 246                | 117   | 480                 |
| 114,958 | 183 × 7,185, the last partly used     | 380 (rank 15)       | 243                | 139   | 521                 |
| 114,960 | 183 × 7,185, every one full           | 260                 | 259                | 4     | 266                 |
| 114,960 | 183 × 7,185, every one full           | 258                 | 257                | 5     | 265                 |
| 114,958 | 183 × 114,958 (`--chunk-hrus 114958`) | 302                 | 302                | 0.5   | 306                 |
| 114,958 | 183 × 114,958                         | 298                 | 297                | 0.2   | 302                 |

The whole-width rows are from an older mpixarray. With it the other
two cases gave totals of 500, 502, 501 and 521 (114,958) and 274,
274, 270 and 272 (114,960): the same.

- **Two hrus are no work, so the 215 to 255 s between 114,958 and
  114,960 is the partly used tile**, half of the write. Only the last
  rank is slow: its first 26 to 28 windows take 7 to 14 s against
  about 2.5 after, and the close takes 117 to 139 s against 2 to 6.
  This is very likely the "not explained" above (the window after
  which a whole-record run writes faster).
- **Tiles as wide as the hru dimension** take 302 and 306 s, with no
  slow rank and no slow close; the last row reads back right
  (`last_row_ok=1`; mpixarray warns that a tile shared by ranks can
  lose a write). But a tile is 84 MB in float32, and reading one
  hru's whole record reads all 94 tiles of a variable (7.9 GB,
  against 0.5 GB with tiles 7,185 wide).
- **Why the partly used tile is slow is not known** (the HDF5 source
  not read). The mpixarray developer knows of it (Dec 1, 2026).
- In the model the float32 run would gain about 230 of its 704 s, if
  it gains what the probe does (not run).
- `netcdf_write_probe_even.sbatch` (114,958 and 114,960, twice each)
  and `netcdf_write_probe_wide.sbatch` (`--chunk-hrus`).

The commands, with the package pulled (`REPO` is the pws_phoenix
clone; the `.sbatch` file needs `DOMAINS` exported):

```
export DOMAINS=<the domains_pws_phoenix directory on Hovenweep>
REPO=<the pws_phoenix clone>
OUT=${DOMAINS}/conus_gf_v1.1_gridmet/output_mpi_divided
DAYS=366 OUT=${OUT} EXTRA="--no-output" bash ${REPO}/experiments/conus_mpi/conus_mpi_output_run.sbatch
DAYS=366 OUT=${OUT} EXTRA="--no-output --channel-divided" bash ${REPO}/experiments/conus_mpi/conus_mpi_output_run.sbatch
DAYS=366 OUT=${OUT} bash ${REPO}/experiments/conus_mpi/conus_mpi_output_run.sbatch
DAYS=366 OUT=${OUT} EXTRA="--channel-divided" bash ${REPO}/experiments/conus_mpi/conus_mpi_output_run.sbatch
srun -n 1 -c 1 --mem=0 python ${REPO}/experiments/conus_mpi/conus_mpi_output_run.py --same-store ${OUT}/segment_n16_d366_w183.zarr ${OUT}/segment_n16_d366_w183_divided.zarr
```

(inside an `salloc` allocation with `pwpx_mpi` active; the last line
is under `srun` because the script imports mpi4py.) For the pieces,
add `--time-pieces` to each `EXTRA`, and `--tag pieces` to the two
runs with output when their stores exist. The two scripts of Nov 28
(the clone's `test_data` populated):

```
srun -n 16 -c 1 --mem=0 python ${REPO}/experiments/dag_channel/map_message_timing.py
srun -n 1 -c 1 --mem=0 python ${REPO}/experiments/dag_channel/segment_output_timing.py ${REPO}/test_data/ucb_2yr/output ${OUT}
```

### 13.6 Not done, and to decide

- **What is left, by size** (section 13.5, Nov 28, 2026). With
  output, the NetCDF write of the hru variables through mpixarray:
  80% of the whole record at 16 ranks (298 s to create the file, 50.7
  ms per step to write it, one rank slower than the others). Since
  Nov 30, 2026 the file is never filled and can be float32 (a probe:
  1,326 s to 665 and 478); in the model the whole record went from
  24.5 minutes to 16.2, and 11.7 in float32. The last rank's partly
  used tile is still about half of the float32 write (with the
  mpixarray developer, Dec 1, 2026). After it,
  rank 0's zarr collect (3.0 to 3.3 ms with lz4) and the gather of
  the output names (2.6 to 2.7 ms). Without output: the hru kernels
  at 16 ranks (5.5 ms), the three `MapMPI.apply` at 32 and more (5.8
  to 6.5 ms). None of these is the channel's kernel.
- **The build holds the whole domain on every rank.** The 7.7 GB at
  any rank count was `compute_soltabs` on every rank, for want of a
  preprocessed file (section 13.5, Nov 30, 2026): with one, 1.6 GB
  per rank and 128 ranks build on one node in 10 s. A build in which
  a rank holds only its block ("block reads") is not designed and
  not needed on one node.
- **The gather at each step** costs more than a block's kernel
  (2.72 against 1.5 ms). Not timed apart: the receive and the
  reordering on rank 0. A gather per window (section 13.2) would
  remove the message from the step, not the reordering.
- **`mpi_model_from_translation` cannot warm start.** Found while
  writing the test: it always supplies the translation's initial
  state, and `ModelMPI` raises on supplied state with
  `control["restart_read"]`. The test builds its warm start from the
  kit. Not changed.
- **Documentation, now that the design is accepted:** `CLAUDE.md`
  "MPI path" (the exception to rank 0 only, the three raises, "No
  FlowGraph MPI code"), an entry in `docs/design_description.md`,
  and the README of the benchmarks. None is edited yet.
- **Every rank still receives the whole segment grid's lateral
  inflows** (each `MapMPI` ends in an `Allreduce` of `nsegment`
  values) though it uses only its block's. The earlier idea of a
  `Reduce` to rank 0 no longer fits; a rank needs its own rows. The
  three `apply` are 3.2 to 3.7 ms of the 13.59 ms divided step on
  CONUS (section 13.5), more than the channel. Timed alone on Nov
  28, 2026 (section 13.5): sending each rank only its rows saves
  about 1 ms. Left as it is, JLM's decision, made before the runs at
  32 and 64 ranks: there the three cost 5.8 to 6.5 ms, the largest
  piece of the step, and the decision is to be taken again. Taken
  again on Nov 30, 2026 (section 13.5): the partial product now
  skips the rows a rank does not reach; the `Allreduce` (2.7 ms per
  step at 16 ranks, 4.0 at 32) is on ice until the model runs across
  nodes and the build holds only a rank's block. What "to the
  owners" needs, when it is taken up: a `MapMPI` that knows which
  rank routes each target row (the channel's cut, made by
  `PRMSChannelMPI` at its own `set_decomposition`, after the Maps
  are bound); the rows each rank needs, taken from every consumer of
  the target variable (a consumer that runs on rank 0 alone, such as
  stream temperature, needs every row on rank 0); and the rows a
  rank does not need left stale, so `target_values` is no longer the
  same on every rank.
- **The balance of the blocks** counts each segment as one unit, as
  the scripts do. Section 8.1 found the slowest block within 7% of
  the typical one on CONUS.
- **Past 32 ranks** the main stem needs its own cut (section 11).
  Until then `PRMSChannelMPI.n_blocks_max` (Nov 28, 2026; `None` =
  one block per rank, the default) cuts the network into fewer blocks
  than ranks: the first ranks route a block each and the others hold
  a block without segments, so the hru grid can have 128 ranks and
  the channel 32 blocks. `conus_mpi_output_run.py --channel-blocks K`
  sets it. Timed once (section 13.5): 64 ranks with 32 blocks gain
  nothing over 64 blocks, so the default stays `None`. 128 ranks
  cannot be built yet (the bullet on the build above).
- **A rule for the number of blocks, from the network alone** (JLM's
  question, Nov 28, 2026; not built). The rows one step makes a rank
  wait for are the largest block, then the main stem with the
  outlets it is given. `nsegment` over that sum is 14.0 at 16 blocks
  (3,652 + 291 + 249) and 21.2 at 64 (about 913 + 962 + 884, the
  largest block taken from the bound of section 8.1); the scripts
  under MPI measured 14.6 and 21.9 times (section 8.3). In the model
  (section 13.5) the channel is 15.1, 18.1 and 16.8 times faster at
  16, 32 and 64 blocks, where the rule gives 14.0, 20.7 and 21.2: it
  ranks 32 and 64 as equal and the model finds them within 0.13 ms.
  Not built: on CONUS the block count changes the step by 0.3 ms at
  most.
- **The cut is recomputed at every build** by python loops over the
  segments (`subtree_blocks`): not timed by itself; the CONUS build
  is not slower with it (section 13.5).

## 14. FlowGraph

Whether the same cut carries over: yes for the structure, with four
things to build. Read from `flow_graph.py` (`_build_graph_kernel`);
nothing is implemented or measured.

The graph kernel has the channel's shape:

```python
for istep in range(n_substeps):
    state.node_upstream_inflow_sub[:] = 0.0
    for pos in range(n_nodes):
        inode = node_order[pos]
        ...  # the node type's substep
        to_node = to_graph_index[inode]
        if to_node >= 0:
            state.node_upstream_inflow_sub[to_node] += (
                state.node_outflow_substep[inode]
            )
```

A node reads only its own rows, its lateral inflow and what the nodes
upstream of it added in this substep. So a subtree of nodes needs
nothing from outside itself, and the main stem needs each subtree
outlet's `node_outflow_substep` for every substep: `(outlets,
n_substeps)` instead of `(outlets, 24)`. `subtree_blocks` and
`sent_columns` take `to_graph_index` and `node_order` as they are.

What is different, and would have to be built:

1. **The given row.** `PassThroughFlowNode`'s substep is already what
   a given row needs (`node_outflow_substep = node_upstream_inflow_sub
   - node_lateral_inflow`). The main stem's graph would hold each
given outlet as a pass-through node whose lateral inflow is set
each substep, by the same two added loops as in section 13.3, in
`_build_graph_kernel`. A graph composed without the pass-through
     type would need it added for the main stem.
2. **The blocks' arrays.** A composed class's fields are `(nnodes,)`
   arrays in a namedtuple (`graph_state`); a block is a second
   namedtuple of its rows, with `to_graph_index` and `node_order`
   numbered again. The per-type init hooks work on the dataset and
   would run before the cut, as the channel's do.
3. **Inputs on every rank.** `node_obs_flow` (obsin) and
   `node_source_sink` are time-varying inputs of the graph's serial
   grid, which only rank 0 advances today. `_decompose_processes`
   raises on exactly this. Either the ranks advance those inputs
   too, or rank 0 sends each rank its rows.
4. **Budgets.** Every FlowGraph declares a mass budget, checked per
   node by the Model from the grid dataset's arrays.
   `_decompose_processes` raises on a budget. The check would have to
   run on each rank's block arrays, with the agreement across ranks
   that hru budgets already have.

Two smaller points:

- Counting each node as one unit of work is less true: a STARFIT node
  costs more than a channel node, and reservoirs sit on large rivers,
  that is on the main stem, which rank 0 routes alone.
- The cut, the gather buffers and the outlet message in
  `prms_channel_mpi.py` do not depend on the channel. They would move
  to a module of their own when a second process uses them.

Recommendation (Claude): settle the channel's design on CONUS first
(sections 13.5 and 13.6), then do FlowGraph as its own piece of work, items 3
and 4 first because they change `ModelMPI` and not only the graph.
