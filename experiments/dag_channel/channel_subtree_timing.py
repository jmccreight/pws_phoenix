"""Run and time the PRMSChannel kernel on the subtrees of a network,
one block of subtrees per process: the ceiling for a channel spread
over MPI ranks. No MPI, no messages, no change to the package.

    python channel_subtree_timing.py save SOURCE ARGS.npz [--days 3]
    python channel_subtree_timing.py verify ARGS.npz --blocks N
    python channel_subtree_timing.py campaign ARGS.npz [--copy]
        [--counts 1 2 4 8 16 32 64] [--seconds 20] [--local]
    python channel_subtree_timing.py time ARGS.npz --blocks N [--copy]
        [--block I] [--seconds 20] [--start-at EPOCH]

The same cut with its messages, under MPI: channel_subtree_mpi.py,
beside this file.

save      ONE process. Build the whole serial model from SOURCE (a
          translation yaml, or a PRMS control file), run --days
          steps, and save the array arguments of
          PRMSChannel._calculate under their argument names. The
          other modes read only this file.

THE CUT (Mizukami et al. 2021): the main stem is every segment with
more than n_seg // N segments upstream of and including it. The
subtrees that drain into it, and the basins without a main stem, are
packed largest first, each onto the least loaded of N blocks. A
block's arrays are cut to its segments, `tosegment0` and
`segment_order` are renumbered, and the block's segments keep their
present order. Block N is the main stem.

THE KERNEL COPY (calculate_block): PRMSChannel._calculate with two
additions, so that the blocks and the main stem together give the
whole network's answers.
- A block writes the hourly outflow of each of its subtree outlets
  that drain into the main stem: outflow_sent[column, hour].
- The main stem block holds each of those outlets as one more row,
  at the outlet's present place in `segment_order`. The row is not
  routed: each hour it adds the outflow it was given,
  outflow_given[column, hour], to the segment it drains into. The
  adds into a main stem segment are then the same values in the same
  order as in the whole network.
Every block runs its 24 hours, then the main stem runs its 24.

verify    ONE process. Runs the package kernel on the whole network
          --days steps; then, each day, the kernel copy on each of
          the N blocks and on the main stem. Every written array of
          EVERY segment must equal the whole network's bit for bit.

time      one process of N + 1; I defaults to SLURM_PROCID. Calls
          the kernel on block I for --seconds, beginning at
          --start-at (so that the processes of one launch overlap),
          and prints ONE line of key=value fields. --blocks 1 is the
          whole network on one process. Without --copy: the package
          kernel, the main stem without its tributaries' rows. With
          --copy: the kernel copy, the main stem with those rows
          (given zero outflow).

campaign  from a shell inside an salloc allocation: for each count N,
          `srun -n N+1 -c 1 --mem=0 ... time --blocks N`, then a
          table to paste. --local launches plain processes instead
          (a check on a small domain). `bound` counts every segment
          as one unit of work: n_seg / (largest block + main stem).
          `core ms` is the sum over the blocks and the main stem:
          what one core would take running them one after another.
"""

import argparse
import dataclasses
import heapq
import os
import pathlib as pl
import socket
import subprocess
import sys
import time

import numba
import numpy as np

from pws_phoenix.hydrology.prms_channel import (
    _ROUTING_STEP_HOURS,
    _ZERO_CFS,
    _ZERO_CUBIC_FEET,
    PRMSChannel,
)

DT = np.float64(86400.0)
# PRMSChannel._calculate's last four arguments for the whole network
# (Nov 27, 2026: the package kernel took the block arguments of
# prms_channel_mpi.py; the scripts here keep their own kernel copy,
# which is what dag_research.md section 8 measured)
NO_ROWS = np.zeros(0, dtype=np.int64)
NO_OUTFLOW = np.zeros((0, 24))
WHOLE_NETWORK = (NO_ROWS, NO_OUTFLOW, NO_ROWS, NO_OUTFLOW)

# the array arguments of PRMSChannel._calculate, in its order
KERNEL_ARGS = (
    "seg_lateral_inflow",
    "seg_upstream_inflow",
    "seg_inflow",
    "seg_outflow",
    "seg_stor_change",
    "channel_outflow_vol",
    "inflow_ts",
    "outflow_ts",
    "inflow_ts_prev",
    "seg_current_sum",
    "seg_sroff_vol",
    "seg_ssres_flow_vol",
    "seg_gwres_flow_vol",
    "segment_order",
    "tosegment0",
    "ts",
    "tsi",
    "c0",
    "c1",
    "c2",
)
WRITTEN = KERNEL_ARGS[:10]  # the kernel writes the first ten


@numba.njit
def calculate_block(
    seg_lateral_inflow,
    seg_upstream_inflow,
    seg_inflow,
    seg_outflow,
    seg_stor_change,
    channel_outflow_vol,
    inflow_ts,
    outflow_ts,
    inflow_ts_prev,
    seg_current_sum,
    seg_sroff_vol,
    seg_ssres_flow_vol,
    seg_gwres_flow_vol,
    segment_order,
    tosegment0,
    ts,
    tsi,
    c0,
    c1,
    c2,
    s_per_time,
    sent_index,
    outflow_sent,
    given_index,
    outflow_given,
):
    """PRMSChannel._calculate, verbatim but for the lines marked
    ADDED (see THE KERNEL COPY in the module docstring)."""
    n_seg = seg_outflow.shape[0]

    for jj in range(n_seg):
        seg_lateral_inflow[jj] = (
            seg_sroff_vol[jj] + seg_ssres_flow_vol[jj] + seg_gwres_flow_vol[jj]
        ) / s_per_time

    seg_inflow[:] = _ZERO_CFS
    seg_outflow[:] = _ZERO_CFS
    inflow_ts[:] = _ZERO_CFS
    seg_current_sum[:] = _ZERO_CFS

    for ihr in range(24):
        seg_upstream_inflow[:] = _ZERO_CFS

        for jseg in segment_order:
            # ADDED: a row routed by another block only passes on the
            # outflow it was given
            kk = given_index[jseg]
            if kk >= 0:
                seg_upstream_inflow[tosegment0[jseg]] += outflow_given[kk, ihr]
                continue

            seg_current_inflow = (
                seg_lateral_inflow[jseg] + seg_upstream_inflow[jseg]
            )
            seg_inflow[jseg] += seg_current_inflow
            inflow_ts[jseg] += seg_current_inflow
            seg_current_sum[jseg] += seg_upstream_inflow[jseg]

            remainder = (ihr + 1) % tsi[jseg]
            if remainder == 0:
                inflow_ts[jseg] /= ts[jseg] / _ROUTING_STEP_HOURS
                if tsi[jseg] > 0:
                    outflow_ts[jseg] = (
                        inflow_ts[jseg] * c0[jseg]
                        + inflow_ts_prev[jseg] * c1[jseg]
                        + outflow_ts[jseg] * c2[jseg]
                    )
                else:
                    outflow_ts[jseg] = inflow_ts[jseg]
                inflow_ts_prev[jseg] = inflow_ts[jseg]
                inflow_ts[jseg] = _ZERO_CFS

            seg_outflow[jseg] += outflow_ts[jseg]
            # ADDED: the hourly outflow of a subtree outlet that
            # drains into the main stem
            kk = sent_index[jseg]
            if kk >= 0:
                outflow_sent[kk, ihr] = outflow_ts[jseg]
            to_seg = tosegment0[jseg]
            if to_seg >= 0:
                seg_upstream_inflow[to_seg] += outflow_ts[jseg]

    for jj in range(n_seg):
        seg_outflow[jj] /= 24.0
        seg_inflow[jj] /= 24.0
        seg_upstream_inflow[jj] = seg_current_sum[jj] / 24.0
        seg_stor_change[jj] = (seg_inflow[jj] - seg_outflow[jj]) * s_per_time
        # ADDED `and sent_index[jj] < 0`: a subtree outlet that
        # drains into the main stem is not a domain outlet
        if tosegment0[jj] < 0 and sent_index[jj] < 0:
            channel_outflow_vol[jj] = seg_outflow[jj] * s_per_time
        else:
            channel_outflow_vol[jj] = _ZERO_CUBIC_FEET


def save(source: pl.Path, out: pl.Path, days: int) -> None:
    import yaml

    from pws_phoenix.prms_translate import from_control, load_control
    from pws_phoenix.prms_translate.assemble import (
        model_from_control,
        model_from_translation,
    )

    is_translation = source.suffix in (".yaml", ".yml")
    control_file = source
    if is_translation:
        info = yaml.safe_load(source.read_text())
        control_file = source.parent / info["control_copy"]
    cfg = from_control(load_control(control_file), control_file)
    control = {
        "numba_n_threads": 1,
        "end_time": cfg.start_time + np.timedelta64(days - 1, "D"),
    }
    tic = time.perf_counter()
    if is_translation:
        model = model_from_translation(source, control)
    else:
        model = model_from_control(
            source,
            control,
            preprocessed=out.parent / f"{source.stem}_preprocessed.nc",
        )
    build_s = time.perf_counter() - tic
    with model:
        model.run(DT, days)
        refs = model.model_dict["prms_channel"]._refs
        np.savez(out, **{name: refs[name] for name in KERNEL_ARGS})
    n_seg = refs["tosegment0"].shape[0]
    print(f"build_s={build_s:.1f} days={days} segments={n_seg} -> {out}")


def load(npz: pl.Path) -> dict[str, np.ndarray]:
    with np.load(npz) as data:
        return {name: data[name] for name in KERNEL_ARGS}


def partition(
    to_seg: np.ndarray, order: np.ndarray, n_blocks: int
) -> np.ndarray:
    """The block of each segment: 0 .. n_blocks - 1, and n_blocks for
    the main stem. `to_seg` is 0-based, negative = outlet; `order` is
    upstream to downstream."""
    n_seg = to_seg.shape[0]
    size = np.ones(n_seg, dtype=np.int64)
    for jseg in order:
        if to_seg[jseg] >= 0:
            size[to_seg[jseg]] += size[jseg]
    main = size > n_seg // n_blocks
    drains_to_main = np.where(to_seg >= 0, main[to_seg], True)
    heads = np.flatnonzero(~main & drains_to_main)

    block_of = np.full(n_seg, n_blocks, dtype=np.int64)
    loads = [(0, block) for block in range(n_blocks)]
    largest_first = heads[np.lexsort((heads, -size[heads]))]
    for head in largest_first:
        load, block = loads[0]
        heapq.heapreplace(loads, (load + int(size[head]), block))
        block_of[head] = block
    for jseg in order[::-1]:  # downstream to upstream
        if not main[jseg] and block_of[jseg] == n_blocks:
            block_of[jseg] = block_of[to_seg[jseg]]
    return block_of


def sent_columns(
    to_seg: np.ndarray, block_of: np.ndarray, n_blocks: int
) -> np.ndarray:
    """Per segment: the column of the main stem's `outflow_given` that
    holds its hourly outflow, -1 for a segment that is not a subtree
    outlet draining into the main stem. The columns are ordered by
    block, then by segment: one block's columns are contiguous."""
    drains_to_main = (to_seg >= 0) & (block_of[to_seg] == n_blocks)
    sent = np.flatnonzero((block_of < n_blocks) & drains_to_main)
    sent = sent[np.argsort(block_of[sent], kind="stable")]
    column = np.full(to_seg.shape[0], -1, dtype=np.int64)
    column[sent] = np.arange(sent.shape[0])
    return column


@dataclasses.dataclass
class Block:
    """One block's copies of the kernel's arrays, renumbered."""

    arrays: dict[str, np.ndarray]
    keep: np.ndarray  # each row's segment in the whole network
    own: np.ndarray  # False for a row routed by another block
    sent_index: np.ndarray
    outflow_sent: np.ndarray  # (outlets sent, 24)
    given_index: np.ndarray
    outflow_given: np.ndarray  # (outlets given, 24)
    sent_offset: int  # this block's first column of the main stem's

    def run_package(self) -> None:
        PRMSChannel._calculate(
            *(self.arrays[name] for name in KERNEL_ARGS), DT, *WHOLE_NETWORK
        )

    def run_copy(self) -> None:
        calculate_block(
            *(self.arrays[name] for name in KERNEL_ARGS),
            DT,
            self.sent_index,
            self.outflow_sent,
            self.given_index,
            self.outflow_given,
        )


def make_block(
    saved: dict[str, np.ndarray],
    block_of: np.ndarray,
    column: np.ndarray,
    n_blocks: int,
    block: int,
) -> Block:
    """Block `block` of the cut; block n_blocks is the main stem, with
    one row for each outlet that `column` sends it."""
    is_main = block == n_blocks
    if is_main:
        keep = np.flatnonzero((block_of == n_blocks) | (column >= 0))
    else:
        keep = np.flatnonzero(block_of == block)
    own = block_of[keep] == block
    new_index = np.full(block_of.shape[0], -1, dtype=np.int64)
    new_index[keep] = np.arange(keep.shape[0])

    arrays = {name: saved[name][keep] for name in KERNEL_ARGS}
    to_seg = saved["tosegment0"][keep]
    arrays["tosegment0"] = np.where(to_seg >= 0, new_index[to_seg], -1)
    order = saved["segment_order"]
    arrays["segment_order"] = new_index[order[new_index[order] >= 0]]

    none = np.full(keep.shape[0], -1, dtype=np.int64)
    columns = column[keep]
    n_columns = int((columns >= 0).sum())
    offset = int(columns[columns >= 0].min()) if n_columns else 0
    here = np.where(columns >= 0, columns - offset, -1)
    empty = np.zeros((0, 24))
    filled = np.zeros((n_columns, 24))
    return Block(
        arrays=arrays,
        keep=keep,
        own=own,
        sent_index=none if is_main else here,
        outflow_sent=empty if is_main else filled,
        given_index=here if is_main else none,
        outflow_given=filled if is_main else empty,
        sent_offset=offset,
    )


def layout(
    saved: dict[str, np.ndarray], n_blocks: int
) -> tuple[np.ndarray, np.ndarray]:
    """The block of each segment, and its column of sent outflow."""
    to_seg = saved["tosegment0"]
    block_of = partition(to_seg, saved["segment_order"], n_blocks)
    return block_of, sent_columns(to_seg, block_of, n_blocks)


def run_whole(
    saved: dict[str, np.ndarray], days: int
) -> dict[str, np.ndarray]:
    """The package kernel on the whole network: the reference."""
    whole = {name: arr.copy() for name, arr in saved.items()}
    for _ in range(days):
        PRMSChannel._calculate(
            *(whole[name] for name in KERNEL_ARGS), DT, *WHOLE_NETWORK
        )
    return whole


def differences(
    domain: dict[str, np.ndarray], whole: dict[str, np.ndarray]
) -> list[str]:
    """One line per written array that is not the whole network's
    bit for bit (compared as 64-bit patterns: -0.0 is not 0.0)."""
    lines = []
    for name in WRITTEN:
        bad = domain[name].view(np.int64) != whole[name].view(np.int64)
        if bad.any():
            first = int(np.flatnonzero(bad)[0])
            lines.append(
                f"NOT EQUAL: {name}, {int(bad.sum())} of {bad.shape[0]} "
                f"segments; the first is segment {first}: "
                f"{domain[name][first]!r} against {whole[name][first]!r}"
            )
    return lines


def verify(npz: pl.Path, n_blocks: int, days: int) -> None:
    saved = load(npz)
    block_of, column = layout(saved, n_blocks)
    whole = run_whole(saved, days)
    blocks = [
        make_block(saved, block_of, column, n_blocks, block)
        for block in range(n_blocks + 1)
    ]
    main_stem = blocks[n_blocks]
    for _ in range(days):
        for block in blocks[:n_blocks]:
            block.run_copy()
            stop = block.sent_offset + block.outflow_sent.shape[0]
            main_stem.outflow_given[block.sent_offset : stop] = (
                block.outflow_sent
            )
        main_stem.run_copy()

    domain = {name: np.full_like(whole[name], np.nan) for name in WRITTEN}
    for block in blocks:
        for name in WRITTEN:
            domain[name][block.keep[block.own]] = block.arrays[name][block.own]
    lines = differences(domain, whole)
    if lines:
        sys.exit("\n".join([f"blocks={n_blocks} days={days}"] + lines))
    print(
        f"blocks={n_blocks} days={days}: all {block_of.shape[0]} segments "
        f"equal the whole network bit for bit in {len(WRITTEN)} arrays "
        f"(main stem {int(main_stem.own.sum())} segments, given the "
        f"hourly outflow of {main_stem.outflow_given.shape[0]} outlets)"
    )


def time_block(
    npz: pl.Path,
    n_blocks: int,
    block_id: int,
    seconds: float,
    start_at: float | None,
    copy: bool,
) -> None:
    saved = load(npz)
    block_of, column = layout(saved, n_blocks)
    if not copy:
        column[:] = -1  # the main stem without its tributaries' rows
    block = make_block(saved, block_of, column, n_blocks, block_id)
    del saved
    run = block.run_copy if copy else block.run_package
    fields = {
        "blocks": n_blocks,
        "block": block_id,
        "segments": int(block.own.sum()),
        "host": socket.gethostname(),
    }
    if block.keep.shape[0] == 0:
        print(*(f"{kk}={vv}" for kk, vv in fields.items()), "calls=0")
        return
    for _ in range(3):  # the first call compiles
        run()
    late_s = 0.0
    if start_at is not None:
        late_s = max(0.0, time.time() - start_at)
        time.sleep(max(0.0, start_at - time.time()))
    call_ms = []
    stop = time.perf_counter() + seconds
    while time.perf_counter() < stop:
        tic = time.perf_counter()
        run()
        call_ms.append(1000.0 * (time.perf_counter() - tic))
    fields |= {
        "calls": len(call_ms),
        "ms_median": f"{np.median(call_ms):.4f}",
        "ms_mean": f"{np.mean(call_ms):.4f}",
        "late_s": f"{late_s:.1f}",
    }
    print(*(f"{kk}={vv}" for kk, vv in fields.items()), flush=True)


def launch(
    npz: pl.Path,
    n_blocks: int,
    seconds: float,
    delay: float,
    local: bool,
    copy: bool,
) -> list[dict[str, str]]:
    """One count: its N + 1 processes (1 for the whole network), and
    the fields of the line each prints."""
    n_proc = 1 if n_blocks == 1 else n_blocks + 1
    command = [sys.executable, str(pl.Path(__file__).resolve()), "time"]
    command += [str(npz), "--blocks", str(n_blocks)]
    command += ["--seconds", str(seconds)]
    command += ["--start-at", str(time.time() + delay)]
    command += ["--copy"] if copy else []
    if local:
        procs = [
            subprocess.Popen(
                command,
                env=os.environ | {"SLURM_PROCID": str(block)},
                stdout=subprocess.PIPE,
                text=True,
            )
            for block in range(n_proc)
        ]
        text = "".join(proc.communicate()[0] for proc in procs)
        codes = [proc.returncode for proc in procs]
    else:
        srun = ["srun", "-n", str(n_proc), "-c", "1", "--mem=0"]
        done = subprocess.run(
            srun + command, stdout=subprocess.PIPE, text=True
        )
        text, codes = done.stdout, [done.returncode]
    rows = [
        dict(field.split("=", 1) for field in line.split())
        for line in text.splitlines()
        if line.startswith("blocks=")
    ]
    if any(codes) or len(rows) != n_proc:
        sys.exit(f"blocks={n_blocks}: {len(rows)} of {n_proc} lines\n{text}")
    return rows


def campaign(
    npz: pl.Path,
    counts: list[int],
    seconds: float,
    delay: float,
    local: bool,
    copy: bool,
) -> None:
    n_seg = load(npz)["tosegment0"].shape[0]
    kernel = "the kernel copy" if copy else "the package kernel"
    print(
        f"{npz}: {n_seg} segments, {kernel}, {seconds} s per count, "
        "ms per step"
    )
    print(
        "| processes | main stem segments | largest block | "
        "slowest block ms | typical block ms | main stem ms | sum ms | "
        "speedup | bound | core ms | late |"
    )
    print("|" + "---|" * 11)
    whole_ms = None
    for n_blocks in counts:
        rows = launch(npz, n_blocks, seconds, delay, local, copy)
        blocks = [rr for rr in rows if int(rr["block"]) < n_blocks]
        mains = [rr for rr in rows if int(rr["block"]) == n_blocks]
        block_ms = [float(rr.get("ms_median", 0.0)) for rr in blocks]
        n_main = int(mains[0]["segments"]) if mains else 0
        main_ms = float(mains[0]["ms_median"]) if n_main else 0.0
        largest = max(int(rr["segments"]) for rr in blocks)
        total_ms = max(block_ms) + main_ms
        if whole_ms is None:
            whole_ms = total_ms  # the first count is the reference
        n_late = sum(float(rr.get("late_s", 0.0)) > 0.0 for rr in rows)
        print(
            f"| {n_blocks} | {n_main} | {largest} | {max(block_ms):.3f} | "
            f"{np.median(block_ms):.3f} | {main_ms:.3f} | {total_ms:.3f} | "
            f"{whole_ms / total_ms:.1f} | {n_seg / (largest + n_main):.1f} | "
            f"{sum(block_ms) + main_ms:.3f} | {n_late} |",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    modes = parser.add_subparsers(dest="mode", required=True)

    mode = modes.add_parser("save")
    mode.add_argument("source", type=pl.Path)
    mode.add_argument("npz", type=pl.Path)
    mode.add_argument("--days", type=int, default=3)

    mode = modes.add_parser("verify")
    mode.add_argument("npz", type=pl.Path)
    mode.add_argument("--blocks", type=int, required=True)
    mode.add_argument("--days", type=int, default=10)

    mode = modes.add_parser("time")
    mode.add_argument("npz", type=pl.Path)
    mode.add_argument("--blocks", type=int, required=True)
    mode.add_argument(
        "--block", type=int, default=int(os.environ.get("SLURM_PROCID", 0))
    )
    mode.add_argument("--seconds", type=float, default=20.0)
    mode.add_argument("--start-at", type=float, default=None)
    mode.add_argument("--copy", action="store_true")

    mode = modes.add_parser("campaign")
    mode.add_argument("npz", type=pl.Path)
    mode.add_argument(
        "--counts", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64]
    )
    mode.add_argument("--seconds", type=float, default=20.0)
    mode.add_argument(
        "--delay",
        type=float,
        default=60.0,
        help="seconds from the launch to the common start of the timing",
    )
    mode.add_argument("--local", action="store_true")
    mode.add_argument("--copy", action="store_true")

    args = parser.parse_args()
    if args.mode == "save":
        save(args.source, args.npz, args.days)
    elif args.mode == "verify":
        verify(args.npz, args.blocks, args.days)
    elif args.mode == "time":
        time_block(
            args.npz,
            args.blocks,
            args.block,
            args.seconds,
            args.start_at,
            args.copy,
        )
    else:
        campaign(
            args.npz,
            args.counts,
            args.seconds,
            args.delay,
            args.local,
            args.copy,
        )


if __name__ == "__main__":
    main()
