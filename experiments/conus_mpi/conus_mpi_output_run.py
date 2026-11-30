"""ONE run of a translated domain under MPI (ModelMPI, mpixarray) that
WRITES OUTPUT: the control file's requested variables, the hru ones
streamed by every rank to one NetCDF file, the segment ones written by
rank 0 to a zarr store.

    srun -n N -c 1 --mem=0 python conus_mpi_output_run.py \
        TRANSLATION_YAML --out DIR [--days D] [--depth W]
        [--transposed] [--serial-grids-all-ranks] [--no-output]
        [--float32]
        [--channel-divided] [--channel-blocks K] [--time-pieces]
        [--tag TEXT] [--progress]

Rank 0 prints the names sent to each store and the control file's
requested names that are not written, then ONE line of ``key=value``
fields:

- ranks, hrus, days, depth, transposed, serial_grids_all_ranks,
  channel_divided, output, float32
- n_hru_names, n_segment_names: the variables written to each store
- build_s: mpi_model_from_translation, slowest rank
- run_s: model.run, slowest rank (its reads and writes are inside it)
- step_ms: run_s / days
- finalize_s: model.finalize, slowest rank
- rss_peak_mb_max, rss_peak_mb_sum: peak memory (ru_maxrss) of the
  largest rank, and summed over the ranks
- hru_nc_gb, segment_zarr_gb: the two stores on disk

--out DIR    where the two stores go: hru_<tag>.nc and
             segment_<tag>.zarr, the tag made of the rank count and
             the options. A store that exists stops the run before
             the build. On Lustre set the directory's striping first:
             lfs setstripe -c 8 -S 4M DIR
--days D     the run's length from the control file's start_time
             (default 366; 0 = the control file's whole window)
--depth W    control["mpi_window_steps"]: days per read and per write
             (default 183). Each rank holds W x its block of every
             streamed input (the file's dtype) and output (float64).
--transposed read the (nhru, time) forcing file (the yaml's
             forcing_file_transpose)
--serial-grids-all-ranks
             control["serial_grids_all_ranks"]: the channel runs on
             every rank, not on rank 0 only
--no-output  write nothing (no store, no output buffers): against the
             same run with output, the difference prices the writes
--float32    control["output_parallel_netcdf_dtype"] = "float32": the
             hru NetCDF file and each rank's output buffers in
             float32
--channel-blocks K
             with --channel-divided: PRMSChannelMPI.n_blocks_max = K,
             the network cut into at most K blocks; the ranks past K
             hold a block without segments
--channel-divided
             PRMSChannelMPI in the channel's slot: the segments divided
             over the ranks (hydrology/prms_channel_mpi.py), not routed
             by rank 0 alone. Rank 0 prints the segments each rank
             routes. The segment store must equal the store of the
             same run without the option bit for bit:
                 srun -n 1 -c 1 --mem=0 python \
                     conus_mpi_output_run.py --same-store A.zarr B.zarr
--same-store A B
             no run: compare two segment stores, every variable as
             64-bit patterns, and print one line per variable
--time-pieces
             time the calls ModelMPI.run makes at each step, on every
             rank: each process's advance and calculate, each Map's
             apply (a MapMPI's in two parts: the partial product and
             the Allreduce), rank 0's collect of the segment output
             and, in a divided channel, its parts. Rank 0 prints one line per
             piece in ms per step: rank 0's, the median of the ranks,
             the largest. Read it with two things in mind:
             - a call that ends in a message (a MapMPI's apply, the
               channel's two Gatherv) includes the WAIT for the
               slowest rank, so a slow hru kernel on one rank is seen
               on the others in the next apply;
             - "the rest of run()" is the run less the pieces: the
               window reads, the refill of the input buffers, the
               copy of each hru output row and the window writes.
--tag TEXT   added to the stores' names, for a repeat of a run
--progress   mpixarray's progress bar on rank 0 (it counts windows)
"""

import argparse
import faulthandler
import pathlib as pl
import resource
import sys
import time
from typing import Any

# a process killed by a signal (an abort inside a library) prints
# where python was
faulthandler.enable()

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from mpi4py import MPI  # noqa: E402

from pws_phoenix.hydrology.prms_channel_mpi import (  # noqa: E402
    PRMSChannelMPI,
)
from pws_phoenix.maps import MapMPI, _apply_sparse_rows  # noqa: E402
from pws_phoenix.prms_translate import (  # noqa: E402
    from_control,
    load_control,
    mpi_model_from_translation,
)

DT = np.float64(86400.0)


def peak_mb() -> float:
    """The process's peak resident memory so far, MB (ru_maxrss is
    kilobytes on Linux and bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024.0**2 if sys.platform == "darwin" else 1024.0)


def size_gb(path: pl.Path) -> float:
    """A file's size, or the summed size of a directory's files."""
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / 1e9
    return (
        sum(ff.stat().st_size for ff in path.rglob("*") if ff.is_file()) / 1e9
    )


def same_store(store_a: pl.Path, store_b: pl.Path) -> None:
    """One line per variable of two zarr stores: equal as 64-bit
    patterns, or the count of values that are not."""
    import xarray as xr

    ds_a = xr.open_zarr(store_a, consolidated=False)
    ds_b = xr.open_zarr(store_b, consolidated=False)
    names_a, names_b = sorted(ds_a.data_vars), sorted(ds_b.data_vars)
    if names_a != names_b:
        sys.exit(f"the stores hold different variables: {names_a}, {names_b}")
    n_differ = 0
    for name in names_a:
        aa, bb = ds_a[name].values, ds_b[name].values
        if aa.shape != bb.shape:
            sys.exit(f"{name}: shapes {aa.shape} and {bb.shape}")
        n_bad = int((aa.view(np.int64) != bb.view(np.int64)).sum())
        n_differ += n_bad > 0
        print(f"{name} shape={aa.shape} values_not_equal={n_bad}")
    print("SAME" if n_differ == 0 else f"{n_differ} VARIABLE(S) DIFFER")


# a piece whose name starts with this is INSIDE the divided channel's
# calculate, the piece listed above it
INSIDE = "    "


def split_map_apply(
    mm: MapMPI, map_name: str, pieces: dict[str, float]
) -> None:
    """Replace this rank's ``mm.apply`` by the same two calls
    (``MapMPI.apply``), each timed: the partial product, then the
    Allreduce (which holds the wait for the slowest rank). The pieces
    are INSIDE ``map {map_name}.apply``, which the caller wraps around
    this."""
    piece = f"map {map_name}.apply"
    product = INSIDE + f"{map_name} partial product"
    allreduce = INSIDE + f"{map_name} Allreduce"

    def apply() -> None:
        tic = time.perf_counter()
        _apply_sparse_rows(
            mm._partial, mm._rows, mm._indptr, mm._cols, mm._vals, mm._source
        )
        tac = time.perf_counter()
        mm._comm.Allreduce(mm._partial, mm._target)
        pieces[product] += tac - tic
        pieces[allreduce] += time.perf_counter() - tac

    # INSIDE pieces follow their outer piece in the table: the outer
    # name goes in first
    pieces[piece] = 0.0
    pieces[product] = 0.0
    pieces[allreduce] = 0.0
    mm.apply = apply  # type: ignore[method-assign]


def time_pieces(model: Any, pieces: dict[str, float]) -> None:
    """Replace, on this rank's objects, the calls ModelMPI.run makes
    at each step by ones that add their seconds to ``pieces[name]``.
    The names are in the order of a step."""

    def wrap(owner: object, method: str, piece: str) -> None:
        call = getattr(owner, method)
        pieces[piece] = 0.0

        def timed(*args: Any, **kwargs: Any) -> Any:
            tic = time.perf_counter()
            result = call(*args, **kwargs)
            pieces[piece] += time.perf_counter() - tic
            return result

        setattr(owner, method, timed)

    for name, inp in model.inputs_dict.items():
        wrap(inp, "advance", f"input {name}.advance")
    for name, proc in model.model_dict.items():
        wrap(proc, "advance", f"{name}.advance")
    map_names = {id(mm): name for name, mm in model.maps.items()}
    for name, proc in model.model_dict.items():
        for mm in model._proc_maps[name]:
            if isinstance(mm, MapMPI):
                split_map_apply(mm, map_names[id(mm)], pieces)
            wrap(mm, "apply", f"map {map_names[id(mm)]}.apply")
        wrap(proc, "calculate", f"{name}.calculate")
        if not (isinstance(proc, PRMSChannelMPI) and proc._comm is not None):
            continue
        wrap(proc._block, "take_inputs", INSIDE + "block take_inputs")
        wrap(proc._block, "run", INSIDE + "block run")
        # the main stem is on rank 0 only: the other ranks keep 0.0
        pieces[INSIDE + "main stem take_inputs"] = 0.0
        pieces[INSIDE + "main stem run"] = 0.0
        if proc._main is not None:
            wrap(proc._main, "take_inputs", INSIDE + "main stem take_inputs")
            wrap(proc._main, "run", INSIDE + "main stem run")
        # _gather is called at each step (inside calculate) and once
        # by gather_all after the last step
        each_step, at_end = (
            INSIDE + "gather at each step",
            f"{name}.gather_all",
        )
        pieces[each_step] = 0.0
        gather, names_each_step = proc._gather, proc._each_step

        def timed_gather(what: Any) -> None:
            tic = time.perf_counter()
            gather(what)
            piece = each_step if what is names_each_step else at_end
            pieces[piece] += time.perf_counter() - tic

        proc._gather = timed_gather
        pieces[at_end] = 0.0
    if model.output is not None:
        wrap(
            model.output,
            "collect_current_timestep",
            "segment output.collect_current_timestep",
        )


def print_pieces(
    by_rank: list[dict[str, float]], run_seconds: list[float], n_days: int
) -> None:
    """Rank 0's table of the pieces, ms per step."""
    n_ranks = len(by_rank)
    # rank 0 has every piece; a rank without one spent nothing in it
    names = list(by_rank[0])
    rows: list[tuple[str, np.ndarray]] = []
    in_steps = np.zeros(n_ranks)
    # the latest piece that is not INSIDE another, and the sum of the
    # pieces inside it so far
    outer = inside = np.zeros(n_ranks)
    outer_name = ""
    for ii, piece in enumerate(names):
        seconds = np.array([pieces.get(piece, 0.0) for pieces in by_rank])
        rows.append((piece, seconds))
        if not piece.startswith(INSIDE):
            outer, inside, outer_name = seconds, np.zeros(n_ranks), piece
            in_steps = in_steps + seconds
            continue
        inside = inside + seconds
        if ii + 1 == len(names) or not names[ii + 1].startswith(INSIDE):
            rest = (
                "the rest"
                if outer_name.endswith(".apply")
                else "the outlets' Gatherv, the rest"
            )
            rows.append((INSIDE + rest, outer - inside))
    rows.append(("the rest of run()", np.array(run_seconds) - in_steps))
    rows.append(("run()", np.array(run_seconds)))
    width = max(len(piece) for piece, _ in rows)
    print(
        "# ms per step; a call that ends in a message includes the wait "
        "for the slowest rank"
    )
    print(f"# {'piece':<{width}} {'rank 0':>9} {'median':>9} {'largest':>9}")
    for piece, seconds in rows:
        ms = 1000.0 * seconds / n_days
        print(
            f"# {piece:<{width}} {ms[0]:9.3f} {np.median(ms):9.3f} "
            f"{ms.max():9.3f}"
        )


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--same-store":
        if MPI.COMM_WORLD.rank == 0:
            same_store(pl.Path(sys.argv[2]), pl.Path(sys.argv[3]))
        return
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("translation_yaml", type=pl.Path)
    parser.add_argument("--out", type=pl.Path, required=True)
    parser.add_argument("--days", type=int, default=366)
    parser.add_argument("--depth", type=int, default=183)
    parser.add_argument("--transposed", action="store_true")
    parser.add_argument("--serial-grids-all-ranks", action="store_true")
    parser.add_argument("--no-output", action="store_true")
    parser.add_argument("--float32", action="store_true")
    parser.add_argument("--channel-divided", action="store_true")
    parser.add_argument("--channel-blocks", type=int, default=0)
    parser.add_argument("--time-pieces", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    tag = f"n{comm.size}_d{args.days}_w{args.depth}"
    if args.transposed:
        tag += "_transposed"
    if args.serial_grids_all_ranks:
        tag += "_allranks"
    if args.float32:
        tag += "_float32"
    if args.channel_divided:
        tag += "_divided"
    if args.channel_blocks:
        tag += f"_blocks{args.channel_blocks}"
    if args.tag:
        tag += f"_{args.tag}"
    hru_nc = args.out / f"hru_{tag}.nc"
    segment_zarr = args.out / f"segment_{tag}.zarr"
    # the same files on every rank: all ranks stop together
    existing = [
        str(pp)
        for pp in (hru_nc, segment_zarr)
        if pp.exists() and not args.no_output
    ]
    if existing or not args.out.is_dir():
        if comm.rank == 0:
            print(
                f"stopped before the build: {existing} exist(s)"
                if existing
                else f"stopped before the build: no directory {args.out}",
                flush=True,
            )
        return

    control: dict[str, object] = {
        "mpi_window_steps": args.depth,
        "serial_grids_all_ranks": args.serial_grids_all_ranks,
        "progress": args.progress,
        "numba_n_threads": 1,
    }
    if not args.no_output:
        control["output_parallel_netcdf"] = hru_nc
        if args.float32:
            control["output_parallel_netcdf_dtype"] = "float32"
        control["output_serial_zarr"] = segment_zarr
    info = yaml.safe_load(args.translation_yaml.read_text())
    control_copy = args.translation_yaml.parent / info["control_copy"]
    cfg = from_control(load_control(control_copy), control_copy)
    if args.days > 0:
        control["end_time"] = cfg.start_time + np.timedelta64(
            args.days - 1, "D"
        )

    tic = time.perf_counter()
    replace_classes = None
    if args.channel_divided:
        replace_classes = {"prms_channel": PRMSChannelMPI}
        if args.channel_blocks:
            PRMSChannelMPI.n_blocks_max = args.channel_blocks
    model = mpi_model_from_translation(
        args.translation_yaml,
        control,
        transposed=args.transposed,
        replace_classes=replace_classes,
    )
    build_s = time.perf_counter() - tic
    if args.channel_divided:
        channel = model.model_dict["prms_channel"]
        block_sizes = comm.gather(channel._block.n_own)
        if comm.rank == 0:
            main_stem = channel._main
            print(
                f"# channel divided: segments by rank {block_sizes}, "
                f"main stem {main_stem.n_own}, given the outflow of "
                f"{main_stem.outflow_given.shape[0]} outlets; rank 0 is "
                f"given {list(channel._each_step.names)} at each step",
                flush=True,
            )

    hru_names = list(model._output_map)
    all_names = list(model._control.get("output_var_names", ()))
    segment_names = [nn for nn in all_names if nn not in hru_names]
    if comm.rank == 0:
        print(f"# to {hru_nc}: {hru_names}", flush=True)
        print(f"# to {segment_zarr}: {segment_names}", flush=True)
        not_written = [
            nn for nn in cfg.output_var_names if nn not in all_names
        ]
        print(f"# requested, not written: {not_written}", flush=True)

    pieces: dict[str, float] = {}
    if args.time_pieces:
        time_pieces(model, pieces)

    comm.Barrier()
    tic = time.perf_counter()
    model.run(DT)
    run_s = time.perf_counter() - tic

    tic = time.perf_counter()
    model.finalize()
    finalize_s = time.perf_counter() - tic

    n_days = int(model.ntime)
    start, stop = model._decomp_slice
    seconds = comm.gather((build_s, run_s, finalize_s))
    peaks = comm.gather(peak_mb())
    pieces_by_rank = comm.gather(pieces)
    n_hru = comm.allreduce(int(stop - start))
    if comm.rank != 0:
        return
    assert seconds is not None and peaks is not None
    assert pieces_by_rank is not None
    if args.time_pieces:
        print_pieces(pieces_by_rank, [ss[1] for ss in seconds], n_days)
    build_max, run_max, finalize_max = (max(col) for col in zip(*seconds))
    fields = {
        "ranks": comm.size,
        "hrus": n_hru,
        "days": n_days,
        "depth": args.depth,
        "transposed": int(args.transposed),
        "serial_grids_all_ranks": int(args.serial_grids_all_ranks),
        "channel_divided": int(args.channel_divided),
        "output": int(not args.no_output),
        "float32": int(args.float32),
        "n_hru_names": len(hru_names),
        "n_segment_names": len(segment_names),
        "build_s": f"{build_max:.1f}",
        "run_s": f"{run_max:.1f}",
        "step_ms": f"{1000.0 * run_max / n_days:.2f}",
        "finalize_s": f"{finalize_max:.1f}",
        "rss_peak_mb_max": f"{max(peaks):.0f}",
        "rss_peak_mb_sum": f"{sum(peaks):.0f}",
        "hru_nc_gb": f"{0.0 if args.no_output else size_gb(hru_nc):.2f}",
        "segment_zarr_gb": (
            f"{0.0 if args.no_output else size_gb(segment_zarr):.2f}"
        ),
    }
    print(" ".join(f"{kk}={vv}" for kk, vv in fields.items()), flush=True)


if __name__ == "__main__":
    main()
