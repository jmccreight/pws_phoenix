"""The hru NetCDF output of ModelMPI WITHOUT a model: the mpixarray
calls ModelMPI._build and ModelMPI.run make for the streamed output,
on buffers of the same shape, timed. No forcing is read and no process
runs, so the creation of the file and its writes are timed alone.

    srun -n N -c 1 --mem=0 python netcdf_write_probe.py --out DIR
        [--days D] [--depth W] [--n-vars V] [--nhru H]
        [--dtype float64|float32] [--alignment BYTES]
        [--libver NAME] [--fill-time never|ifset|alloc]
        [--chunk-hrus N] [--create-only] [--keep] [--tag TEXT] [--progress]

The chain is ModelMPI's: open_dataset -> parallelize(dims=["nhru"])
-> as_iterable("time", chunk_size=W) -> open_writer -> declare the V
(time, nhru) buffers with to_file=True -> create -> iterate -> write
each buffer once per window -> finalize. The opened file holds only
the two coordinates (rank 0 writes it first, beside the output).

The script uses mpixarray alone, not pws_phoenix. The NetCDF file and
the coordinate file are DELETED at the end unless --keep.

Rank 0 prints a comment line when the ranks have started, when the
coordinate file is written, when the writer is open, when the
variables are declared and when create() is back (the last three with
their seconds; a run that stalls shows where), one with each window's
write time (the largest rank's), then ONE line of ``key=value``
fields:

- ranks, hrus, days, depth, n_vars, dtype, alignment, libver,
  fill_time
- collective: the MPIX_COLLECTIVE_IO environment variable ("auto"
  when unset: mpixarray writes collectively on a parallel file system,
  independently elsewhere; 1 and 0 force one or the other)
- create_only
- chunks: V x windows x ranks, the chunks of one window by one rank's
  block when the blocks line up
- create_s: open_writer, the V declarations and create(), slowest rank
- write_s, write_s_rank0, write_s_median, slowest_rank: each rank's
  summed time in the write calls; the largest, rank 0's, the median,
  and which rank had the largest. In a collective write a rank may
  wait for the others, so the ranks' times can be near each other.
- write_step_ms: write_s / days
- gb_per_s: the bytes written / write_s
- run_s: the whole loop (the fills of the buffers and the writes),
  slowest rank
- finalize_s: slowest rank
- rss_peak_mb_max: peak memory (ru_maxrss) of the largest rank
- file_gb: the file's size; disk_gb: the blocks it holds on disk
  (a file can be sized without being written)
- disk_dtype, disk_chunks: the first variable as stored
- chunks_allocated: the first variable's chunks that have a place in
  the file (after --create-only: whether creation allocates them)
- chunk0_offset: the byte offset of the first variable's first chunk
  (with --alignment: a multiple of BYTES)
- last_row_ok: 1 when the first variable's last time row, read back,
  holds the value the last window wrote (-1 with --create-only)

--out DIR    where the file goes: probe_<tag>.nc, the tag made of the
             rank count and the options. A file that exists stops the
             run. On Lustre set the directory's striping first:
             lfs setstripe -c 8 -S 4M DIR
--days D     the length of the time axis (default 17167, the CONUS
             record)
--depth W    days per window: per write, and per chunk (default 183)
--n-vars V   the number of (time, nhru) variables (default 31)
--nhru H     the size of the distributed grid (default 114958)
--dtype      the buffers' dtype, in memory and on disk (default
             float64). Each rank holds V x W x its block.
--alignment BYTES
             open_writer(alignment_threshold=BYTES,
             alignment_interval=BYTES): HDF5 puts every object of at
             least BYTES at a multiple of BYTES (0 = unset, the
             default). 4194304 = a 4 MB Lustre stripe.
--libver NAME
             open_writer(libver=NAME), h5py's file format bound, e.g.
             latest (default: unset). It chooses the kind of index
             HDF5 keeps of a variable's chunks. With latest the
             creation of the whole CONUS record did not end on
             Hovenweep (Nov 29, 2026: cancelled after 35 minutes, the
             file's time stamp not moving; 5 minutes without it).
--fill-time never|ifset|alloc
             in each variable's declaration: when HDF5 writes the fill
             value into a variable's chunks (default: unset, which is
             h5py's ifset). Without it the creation writes the whole
             file once (Hovenweep, Nov 29, 2026: every block on disk
             after create() alone, 490 GB in 311 s). never: a chunk
             that no write reaches is not defined.
--chunk-hrus N
             in each variable's declaration: chunks={"time": W,
             "nhru": N}, the file's tiles W days by N hrus (default:
             unset, mpixarray's choice: W by the block of the rank that
             holds hru 0). N = all the hrus: one tile per window and
             variable, each rank writing its part of it, so no tile
             runs past the last hru (Dec 1, 2026: with 114,958 hrus
             over 16 ranks the default tiles are 7,185 wide and the
             last rank's 7,183 hrus take 500 s against 274 with
             114,960). mpixarray's docstring (nc_DataArray
             __default_chunks) warns that a tile shared by two ranks
             can lose one rank's write: see last_row_ok.
--create-only
             stop after create(): the time to create the file for any
             number of chunks, without the writes
--keep       do not delete the two files at the end
--tag TEXT   added to the file's name, for a repeat of a run
--progress   mpixarray's progress bar on rank 0 (it counts windows)
"""

import argparse
import faulthandler
import os
import pathlib as pl
import resource
import sys
import time

# a process killed by a signal (an abort inside a library) prints
# where python was
faulthandler.enable()

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

GRID = "nhru"


def peak_mb() -> float:
    """The process's peak resident memory so far, MB (ru_maxrss is
    kilobytes on Linux and bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024.0**2 if sys.platform == "darwin" else 1024.0)


def as_stored(
    path: pl.Path, name: str, last_value: float | None
) -> dict[str, object]:
    """One variable of the closed file, read with h5py alone: its
    dtype, its chunk shape, how many of its chunks have a place in the
    file, the byte offset of the first of them, and whether its last
    time row holds last_value everywhere (None: not read)."""
    import h5py

    with h5py.File(path, "r") as h5:
        dset = h5[name]
        n_allocated = dset.id.get_num_chunks() if dset.chunks else 0
        offset = dset.id.get_chunk_info(0).byte_offset if n_allocated else -1
        last_row_ok = -1
        if last_value is not None:
            last_row_ok = int(bool((dset[-1, :] == last_value).all()))
        return {
            "disk_dtype": dset.dtype,
            "disk_chunks": (
                "x".join(str(cc) for cc in dset.chunks)
                if dset.chunks
                else "contiguous"
            ),
            "chunks_allocated": n_allocated,
            "chunk0_offset": offset,
            "last_row_ok": last_row_ok,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=pl.Path, required=True)
    parser.add_argument("--days", type=int, default=17167)
    parser.add_argument("--depth", type=int, default=183)
    parser.add_argument("--n-vars", type=int, default=31)
    parser.add_argument("--nhru", type=int, default=114958)
    parser.add_argument(
        "--dtype", choices=("float64", "float32"), default="float64"
    )
    parser.add_argument("--alignment", type=int, default=0)
    parser.add_argument("--libver", default="")
    parser.add_argument(
        "--fill-time", choices=("never", "ifset", "alloc"), default=""
    )
    parser.add_argument("--chunk-hrus", type=int, default=0)
    parser.add_argument("--create-only", action="store_true")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()

    import mpix
    from mpixarray import open_dataset

    comm = mpix.world_comm()
    if comm.rank == 0:
        print(f"# {comm.size} ranks started", flush=True)
    tag = (
        f"n{comm.size}_d{args.days}_w{args.depth}_v{args.n_vars}"
        f"_{args.dtype}_a{args.alignment}"
    )
    if args.libver:
        tag += f"_{args.libver}"
    if args.fill_time:
        tag += f"_fill{args.fill_time}"
    if args.chunk_hrus:
        tag += f"_c{args.chunk_hrus}"
    if args.create_only:
        tag += "_createonly"
    if args.tag:
        tag += f"_{args.tag}"
    out_nc = args.out / f"probe_{tag}.nc"
    coords_nc = args.out / f"probe_{tag}_coords.nc"
    # Rank 0 ALONE looks, and tells the others: rank 0 writes the
    # coordinate file next, so a rank that looked for itself after
    # that would see the file, return alone, and leave the others
    # waiting in the Barrier below (the stalls on Hovenweep of
    # Nov 29 and 30, 2026).
    stopped = None
    if comm.rank == 0:
        existing = [str(pp) for pp in (out_nc, coords_nc) if pp.exists()]
        if existing:
            stopped = f"stopped: {existing} exist(s)"
        elif not args.out.is_dir():
            stopped = f"stopped: no directory {args.out}"
        if stopped:
            print(stopped, flush=True)
    if comm.bcast(stopped):
        return

    # The file as_iterable streams: the two coordinates and nothing
    # else (ModelMPI's holds the forcing too; nothing is read here).
    if comm.rank == 0:
        days = np.arange(args.days) * np.timedelta64(1, "D")
        xr.Dataset(
            coords={
                "time": np.datetime64("1979-01-01", "ns") + days,
                GRID: np.arange(args.nhru),
            }
        ).to_netcdf(coords_nc, engine="h5netcdf")
        print(f"# written: {coords_nc.name}", flush=True)
    comm.Barrier()

    dtype = np.dtype(args.dtype).type
    names = [f"v{ii:02d}_out" for ii in range(args.n_vars)]
    n_windows = -(-args.days // args.depth)

    ds_input = open_dataset(str(coords_nc), comm=comm)
    ds_mpi = ds_input.mpi.parallelize("single", dims=[GRID], comm=comm)
    comm = ds_mpi.mpi.get_cartesian_communicator(comm=comm)
    ds_stream = ds_mpi.mpi.as_iterable(
        "time", chunk_size=args.depth, comm=comm
    )

    writer_kwargs: dict[str, object] = {}
    if args.alignment:
        writer_kwargs["alignment_threshold"] = args.alignment
        writer_kwargs["alignment_interval"] = args.alignment
    if args.libver:
        writer_kwargs["libver"] = args.libver

    declare_kwargs: dict[str, object] = {}
    if args.fill_time:
        declare_kwargs["fill_time"] = args.fill_time
    if args.chunk_hrus:
        declare_kwargs["chunks"] = {"time": args.depth, GRID: args.chunk_hrus}

    def said(what: str, since: float) -> None:
        if comm.rank == 0:
            seconds = time.perf_counter() - since
            print(f"# {what}: {seconds:.1f} s", flush=True)

    comm.Barrier()
    tic = time.perf_counter()
    ds_stream.mpi.open_writer(str(out_nc), comm=comm, **writer_kwargs)
    said("writer open", tic)
    tic_part = time.perf_counter()
    for name in names:
        ds_stream.mpi[name] = {
            "dims": ("time", GRID),
            "dtype": dtype,
            "fill_value": dtype(0.0),
            "to_file": True,
            "comm": comm,
        } | declare_kwargs
    said(f"{args.n_vars} variables declared", tic_part)
    tic_part = time.perf_counter()
    ds_stream.mpi.create(verbose=False)
    said("create() back", tic_part)
    create_s = time.perf_counter() - tic

    # one entry per window: this rank's time in the window's writes
    window_s = np.zeros(n_windows)
    comm.Barrier()
    tic_run = time.perf_counter()
    if not args.create_only:
        ww = 0
        for step in ds_stream.mpi.iterate(comm=comm, progress=args.progress):
            # every page of every buffer is touched, as the model's
            # copy of each step's row does; not in the write's time
            for name in names:
                step[name].values[...] = ww
            tic = time.perf_counter()
            for name in names:
                step[name].mpi.write()
            window_s[ww] = time.perf_counter() - tic
            ww += 1
    run_s = time.perf_counter() - tic_run

    tic = time.perf_counter()
    ds_stream.mpi.finalize()
    ds_input.mpi.finalize()
    finalize_s = time.perf_counter() - tic

    n_block = int(ds_mpi.sizes[GRID])
    seconds = comm.gather((create_s, run_s, finalize_s))
    windows_by_rank = comm.gather(window_s)
    peaks = comm.gather(peak_mb())
    n_hru = comm.allreduce(n_block)
    if comm.rank != 0:
        return
    assert seconds is not None and peaks is not None
    assert windows_by_rank is not None
    create_max, run_max, finalize_max = (max(col) for col in zip(*seconds))
    by_window = np.array(windows_by_rank)  # (ranks, windows)
    by_rank = by_window.sum(axis=1)
    write_max = float(by_rank.max())
    written_gb = (
        args.n_vars * args.days * n_hru * np.dtype(dtype).itemsize / 1e9
    )
    if not args.create_only:
        print(
            "# write s by window, the largest rank's: "
            + " ".join(f"{ss:.2f}" for ss in by_window.max(axis=0)),
            flush=True,
        )
    stat = out_nc.stat()
    fields: dict[str, object] = {
        "ranks": comm.size,
        "hrus": n_hru,
        "days": args.days,
        "depth": args.depth,
        "n_vars": args.n_vars,
        "dtype": args.dtype,
        "alignment": args.alignment,
        "libver": args.libver or "unset",
        "fill_time": args.fill_time or "unset",
        "chunk_hrus": args.chunk_hrus or "unset",
        "collective": os.environ.get("MPIX_COLLECTIVE_IO", "auto"),
        "create_only": int(args.create_only),
        "chunks": args.n_vars * n_windows * comm.size,
        "create_s": f"{create_max:.1f}",
        "write_s": f"{write_max:.1f}",
        "write_s_rank0": f"{by_rank[0]:.1f}",
        "write_s_median": f"{np.median(by_rank):.1f}",
        "slowest_rank": int(by_rank.argmax()),
        "write_step_ms": f"{1000.0 * write_max / args.days:.2f}",
        "gb_per_s": (
            f"{written_gb / write_max:.2f}" if write_max > 0.0 else "0.00"
        ),
        "run_s": f"{run_max:.1f}",
        "finalize_s": f"{finalize_max:.1f}",
        "rss_peak_mb_max": f"{max(peaks):.0f}",
        "file_gb": f"{stat.st_size / 1e9:.2f}",
        "disk_gb": f"{stat.st_blocks * 512 / 1e9:.2f}",
    } | as_stored(
        out_nc,
        names[0],
        None if args.create_only else float(n_windows - 1),
    )
    if not args.keep:
        out_nc.unlink()
        coords_nc.unlink()
    print(" ".join(f"{kk}={vv}" for kk, vv in fields.items()), flush=True)


if __name__ == "__main__":
    main()
