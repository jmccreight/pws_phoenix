"""The PRMSChannel kernel copy spread over MPI ranks, WITH its
messages: what channel_subtree_timing.py leaves out. No Model, no
mpixarray, no change to the package.

    srun -n N -c 1 --mem=0 python channel_subtree_mpi.py ARGS.npz
        [--days 10] [--seconds 20] [--gather NAME ...]
    mpirun -n N python channel_subtree_mpi.py ARGS.npz ...

ARGS.npz is the file `channel_subtree_timing.py save` writes. The cut
and the kernel copy are that script's (its docstring describes them):
rank r holds block r of N; rank 0 also holds the main stem.

ONE STEP
1. every rank runs the kernel copy on its block
2. one Gatherv to rank 0: each rank's `outflow_sent`, the 24 hourly
   outflows of each of its subtree outlets that drain into the main
   stem. The ranks' pieces land side by side in the main stem's
   `outflow_given`: no copy on rank 0.
3. rank 0 runs the kernel copy on the main stem
4. for each --gather NAME (default seg_outflow; give no name for
   none): one Gatherv of that array to rank 0, which puts the values
   in the whole network's segment order (what writing output from
   rank 0 would need).

THE CHECK. --days steps, then every written array of every segment
is gathered and must equal the package kernel on the whole network
(run on rank 0) bit for bit. A difference ends the job.

THE TIMING. After the check, steps for about --seconds. Rank 0
prints ONE line of key=value fields; the times are rank 0's, medians
over the steps, in ms:
- step_ms: one whole step (step_ms_mean: its mean; a mean far
  above the median means some steps stalled; step_ms_p99 and
  step_ms_max: its 99th percentile and its largest)
- block_ms: rank 0's own block (step 1)
- sent_ms: step 2, which includes the wait for the slowest rank
- main_ms: the main stem (step 3)
- gather_ms: step 4
"""

import argparse
import pathlib as pl
import sys
import time

import numpy as np
from mpi4py import MPI

import channel_subtree_timing as cst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("npz", type=pl.Path)
    parser.add_argument("--days", type=int, default=10)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--gather", nargs="*", default=["seg_outflow"])
    args = parser.parse_args()
    unknown = [name for name in args.gather if name not in cst.WRITTEN]
    if unknown:
        sys.exit(f"--gather {unknown}: not one of {cst.WRITTEN}")

    comm = MPI.COMM_WORLD
    rank, n_blocks = comm.rank, comm.size
    on_root = rank == 0

    saved = cst.load(args.npz)
    n_seg = saved["tosegment0"].shape[0]
    block_of, column = cst.layout(saved, n_blocks)
    block = cst.make_block(saved, block_of, column, n_blocks, rank)
    main_stem = None
    if on_root:
        main_stem = cst.make_block(saved, block_of, column, n_blocks, n_blocks)
    else:
        del saved

    # the two gathers' counts, and where rank 0 puts what it receives
    n_sent = comm.gather(block.outflow_sent.shape[0])
    n_rows = comm.gather(block.keep.shape[0])
    rows = comm.gather(block.keep)
    given_spec = rows_spec = None
    gathered = gathered_rows = main_rows = None
    domain: dict[str, np.ndarray] = {}
    if on_root:
        assert main_stem is not None and n_sent and n_rows and rows
        assert sum(n_sent) == main_stem.outflow_given.shape[0]
        sent_counts = 24 * np.array(n_sent)
        sent_starts = np.concatenate([[0], np.cumsum(sent_counts)[:-1]])
        given_spec = [
            main_stem.outflow_given,
            sent_counts,
            sent_starts,
            MPI.DOUBLE,
        ]
        row_starts = np.concatenate([[0], np.cumsum(n_rows)[:-1]])
        gathered = np.zeros(sum(n_rows))
        rows_spec = [gathered, np.array(n_rows), row_starts, MPI.DOUBLE]
        gathered_rows = np.concatenate(rows)
        main_rows = main_stem.keep[main_stem.own]
        domain = {name: np.full(n_seg, np.nan) for name in cst.WRITTEN}

    def gather(name: str) -> None:
        """Step 4 for one array: rank 0's `domain[name]` gets every
        segment's value, in the whole network's order."""
        comm.Gatherv(block.arrays[name], rows_spec, root=0)
        if on_root:
            domain[name][gathered_rows] = gathered
            domain[name][main_rows] = main_stem.arrays[name][main_stem.own]

    def step(names: list[str]) -> tuple[float, float, float, float, float]:
        tic = time.perf_counter()
        block.run_copy()
        tic_sent = time.perf_counter()
        comm.Gatherv(block.outflow_sent, given_spec, root=0)
        tic_main = time.perf_counter()
        if on_root:
            main_stem.run_copy()
        tic_gather = time.perf_counter()
        for name in names:
            gather(name)
        toc = time.perf_counter()
        return (
            toc - tic,
            tic_sent - tic,
            tic_main - tic_sent,
            tic_gather - tic_main,
            toc - tic_gather,
        )

    # -- the check --
    for _ in range(args.days):
        step([])
    for name in cst.WRITTEN:
        gather(name)
    if on_root:
        lines = cst.differences(domain, cst.run_whole(saved, args.days))
        if lines:
            print("\n".join(lines), flush=True)
            comm.Abort(1)

    # -- the timing: rank 0 picks the number of steps --
    trial = [step(args.gather)[0] for _ in range(5)]
    n_steps = None
    if on_root:
        n_steps = max(20, int(args.seconds / float(np.median(trial))))
    n_steps = comm.bcast(n_steps)
    comm.Barrier()
    times = np.array([step(args.gather) for _ in range(n_steps)])
    if on_root:
        medians = 1000.0 * np.median(times, axis=0)
        fields = {
            "ranks": n_blocks,
            "segments": n_seg,
            "main_stem": int(main_stem.own.sum()),
            "outlets_sent": main_stem.outflow_given.shape[0],
            "largest_block": max(n_rows),
            "check": f"equal_after_{args.days}_days",
            "gathered": ",".join(args.gather) or "none",
            "steps": n_steps,
        }
        names = ("step_ms", "block_ms", "sent_ms", "main_ms", "gather_ms")
        fields |= {kk: f"{vv:.4f}" for kk, vv in zip(names, medians)}
        fields["step_ms_mean"] = f"{1000.0 * times[:, 0].mean():.4f}"
        fields["step_ms_p99"] = (
            f"{1000.0 * np.percentile(times[:, 0], 99):.4f}"
        )
        fields["step_ms_max"] = f"{1000.0 * times[:, 0].max():.4f}"
        print(*(f"{kk}={vv}" for kk, vv in fields.items()), flush=True)


if __name__ == "__main__":
    main()
