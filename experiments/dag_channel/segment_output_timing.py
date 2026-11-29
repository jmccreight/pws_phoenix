"""What rank 0's zarr write of the segment output costs, and what
changes it (dag_research.md section 13.5: 8.9 ms per CONUS step).

The data are pywatershed's ucb_2yr answers for three segment variables
(1,942 segments), set side by side COPIES times, each copy multiplied
by its own factor so that no copy repeats another's bytes: 58,260
segments at 30 copies, CONUS has 58,489.

Each case does what data_io.Output does: one row per variable copied
into a (time chunk, nsegment) buffer at each step, and the buffer
written as a region of the zarr array when it is full. The copies and
the writes are timed apart. The first case is data_io.Output itself.

    python experiments/dag_channel/segment_output_timing.py <test_data>/ucb_2yr/output \
        <a directory for the stores> [--days 366] [--copies 30]
"""

import argparse
import pathlib as pl
import shutil
import time

import numpy as np
import xarray as xr
import zarr
import zarr.codecs

from pws_phoenix.data_io import Output

NAMES = ("seg_outflow", "seg_lateral_inflow", "seg_upstream_inflow")


def load(source: pl.Path, days: int, copies: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    factors = rng.uniform(0.5, 1.5, copies)
    data = {}
    for name in NAMES:
        with xr.open_dataset(source / f"{name}.nc") as ds:
            base = ds[name].values[:days]
        n_seg = base.shape[1]
        wide = np.empty((days, n_seg * copies))
        for cc in range(copies):
            wide[:, cc * n_seg : (cc + 1) * n_seg] = base * factors[cc]
        data[name] = wide
    return data


def store_bytes(store: pl.Path) -> int:
    return sum(pp.stat().st_size for pp in store.rglob("*") if pp.is_file())


class OneVariable:
    """What data_io.Output asks of a process, for one variable."""

    def __init__(self, name: str, n_seg: int) -> None:
        self.name = name
        self.array = xr.DataArray(np.zeros(n_seg), dims=["nsegment"])

    def get_var_names(self, include_budget: bool = False) -> list[str]:
        return [self.name]

    def __getitem__(self, name: str) -> xr.DataArray:
        return self.array


def run_output_class(
    data: dict[str, np.ndarray], store: pl.Path, time_chunk: int
) -> tuple[float, float, int]:
    """data_io.Output as it is. Returns (seconds in the steps that
    wrote no chunk, seconds in the steps that wrote one and in
    finalize, bytes in the store)."""
    days, n_seg = data[NAMES[0]].shape
    procs = {name: OneVariable(name, n_seg) for name in NAMES}
    times = np.arange(days).astype("datetime64[D]").astype("datetime64[ns]")
    out = Output(time_chunk, list(NAMES), store, times)
    out.initialize_variable_tracking(procs)
    copy_s = write_s = 0.0
    for tt in range(days):
        for name in NAMES:
            procs[name].array.values[:] = data[name][tt]
        tic = time.perf_counter()
        out.collect_current_timestep(tt)
        took = time.perf_counter() - tic
        if (tt + 1) % time_chunk == 0:
            write_s += took
        else:
            copy_s += took
    tic = time.perf_counter()
    out.finalize()
    write_s += time.perf_counter() - tic
    return copy_s, write_s, store_bytes(store)


def run_case(
    data: dict[str, np.ndarray],
    store: pl.Path,
    time_chunk: int,
    space_chunks: int,
    dtype: type,
    **create: object,
) -> tuple[float, float, int]:
    """The same two operations with the array created otherwise.
    Returns (seconds copying rows, seconds writing chunks, bytes in
    the store)."""
    days, n_seg = data[NAMES[0]].shape
    group = zarr.open_group(store, mode="w")
    arrays = {
        name: group.create_array(
            name,
            shape=(days, n_seg),
            chunks=(time_chunk, -(-n_seg // space_chunks)),
            dtype=dtype,
            **create,
        )
        for name in NAMES
    }
    buffers = {name: np.empty((time_chunk, n_seg), dtype) for name in NAMES}
    copy_s = write_s = 0.0
    for tt in range(days):
        row = tt % time_chunk
        tic = time.perf_counter()
        for name in NAMES:
            buffers[name][row] = data[name][tt]
        copy_s += time.perf_counter() - tic
        if row == time_chunk - 1 or tt == days - 1:
            tic = time.perf_counter()
            for name in NAMES:
                arrays[name][tt - row : tt + 1] = buffers[name][: row + 1]
            write_s += time.perf_counter() - tic
    return copy_s, write_s, store_bytes(store)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=pl.Path)
    parser.add_argument("work", type=pl.Path)
    parser.add_argument("--days", type=int, default=366)
    parser.add_argument("--copies", type=int, default=30)
    args = parser.parse_args()

    data = load(args.source, args.days, args.copies)
    days, n_seg = data[NAMES[0]].shape
    raw = 8 * days * n_seg * len(NAMES)
    print(
        f"# {len(NAMES)} variables, {days} days, {n_seg} segments, "
        f"{raw / 1e6:.0f} MB as float64"
    )
    print(f"# zarr {zarr.__version__}")
    blosc = zarr.codecs.BloscCodec
    cases: list[tuple[str, int, int, type, dict[str, object]]] = [
        ("as Output creates it (zstd)", 365, 1, np.float64, {}),
        ("no compressor", 365, 1, np.float64, {"compressors": None}),
        (
            "blosc lz4, bytes shuffled",
            365,
            1,
            np.float64,
            {"compressors": blosc(cname="lz4", shuffle="shuffle")},
        ),
        (
            "blosc zstd, bytes shuffled",
            365,
            1,
            np.float64,
            {"compressors": blosc(cname="zstd", shuffle="shuffle")},
        ),
        ("zstd, 16 chunks along nsegment", 365, 16, np.float64, {}),
        ("zstd, a chunk of 30 days", 30, 1, np.float64, {}),
        ("zstd, stored as float32", 365, 1, np.float32, {}),
        ("no compressor, float32", 365, 1, np.float32, {"compressors": None}),
    ]
    print(
        f"{'case':34s} {'copies, s':>10s} {'writes, s':>10s} "
        f"{'ms per step':>12s} {'store, MB':>10s} {'raw / store':>12s}"
    )

    def report(label: str, copy_s: float, write_s: float, size: int) -> None:
        print(
            f"{label:34s} {copy_s:10.3f} {write_s:10.3f} "
            f"{1000 * (copy_s + write_s) / days:12.2f} "
            f"{size / 1e6:10.0f} {raw / size:12.2f}",
            flush=True,
        )

    store = args.work / "segment_output_timing.zarr"
    for repeat in range(2):
        print(f"# repeat {repeat}")
        shutil.rmtree(store, ignore_errors=True)
        report("data_io.Output", *run_output_class(data, store, 365))
        for label, time_chunk, space_chunks, dtype, create in cases:
            shutil.rmtree(store, ignore_errors=True)
            report(
                label,
                *run_case(
                    data, store, time_chunk, space_chunks, dtype, **create
                ),
            )
    shutil.rmtree(store, ignore_errors=True)


if __name__ == "__main__":
    main()
