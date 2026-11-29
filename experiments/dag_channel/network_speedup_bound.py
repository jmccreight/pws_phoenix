"""Upper bounds on the speedup of a threaded channel, from the network.

    python network_speedup_bound.py FILE [--widths]

FILE is a netCDF file that holds `tosegment` (1-based, 0 = outlet),
or a translation yaml (its `parameter_file` is read).

Every segment is counted as one unit of work, and starting threads
is counted as free: these are bounds from the network alone. Three
ways to divide the work over P threads:

levels    a segment's level is the longest path to it from a
          headwater; the segments of one level run together.
          time = sum over levels of ceil(width / P)
basins    whole basins (one per outlet) are packed onto the threads.
          time = the most loaded thread
subtrees  segments with more than `cut` segments upstream of and
          including them are the main stem; the subtrees that drain
          into it are packed onto the threads, then the main stem
          runs on one thread.
          time = the most loaded thread + main stem; best `cut`
"""

import argparse
import heapq
import pathlib as pl

import numpy as np
import xarray as xr
import yaml

N_THREADS = (2, 4, 8, 16, 32, 64, 128)


def levels_and_sizes(to_seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per segment: its level, and the count of segments upstream of
    and including it. `to_seg` is 0-based, negative = outlet."""
    n_seg = to_seg.shape[0]
    n_up_left = np.bincount(to_seg[to_seg >= 0], minlength=n_seg)
    level = np.zeros(n_seg, dtype=np.int64)
    size = np.ones(n_seg, dtype=np.int64)
    ready = np.flatnonzero(n_up_left == 0).tolist()
    n_done = 0
    while ready:
        iseg = ready.pop()
        n_done += 1
        jseg = to_seg[iseg]
        if jseg < 0:
            continue
        level[jseg] = max(level[jseg], level[iseg] + 1)
        size[jseg] += size[iseg]
        n_up_left[jseg] -= 1
        if n_up_left[jseg] == 0:
            ready.append(jseg)
    if n_done != n_seg:
        raise ValueError(f"{n_seg - n_done} segments are on a cycle")
    return level, size


def most_loaded(pieces: np.ndarray, n_threads: int) -> int:
    """Pack the pieces onto the threads, largest first, each onto the
    least loaded thread; return the largest load."""
    loads = [0] * n_threads
    for piece in np.sort(pieces)[::-1].tolist():
        heapq.heapreplace(loads, loads[0] + piece)
    return max(loads)


def subtree_time(
    to_seg: np.ndarray, size: np.ndarray, n_threads: int
) -> tuple[int, int, int]:
    """Best (time, cut, main stem count) over a range of cuts."""
    n_seg = to_seg.shape[0]
    best = (n_seg, n_seg, 0)
    for cut in np.unique(np.geomspace(1, n_seg, 80).astype(np.int64)):
        main = size > cut
        drains_to_main = np.where(to_seg >= 0, main[to_seg], True)
        pieces = size[~main & drains_to_main]
        n_main = int(main.sum())
        time = most_loaded(pieces, n_threads) + n_main
        if time < best[0]:
            best = (time, int(cut), n_main)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("file", type=pl.Path)
    parser.add_argument("--widths", action="store_true")
    args = parser.parse_args()

    nc_file = args.file
    if nc_file.suffix in (".yaml", ".yml"):
        info = yaml.safe_load(nc_file.read_text())
        nc_file = nc_file.parent / info["parameter_file"]
    with xr.open_dataset(nc_file) as ds:
        to_seg = ds["tosegment"].values.astype(np.int64) - 1

    n_seg = to_seg.shape[0]
    level, size = levels_and_sizes(to_seg)
    widths = np.bincount(level)
    n_levels = widths.shape[0]
    basins = size[to_seg < 0]

    print(f"file: {nc_file}")
    print(f"segments: {n_seg}    outlets: {basins.shape[0]}")
    print(f"levels: {n_levels}    segments / levels: {n_seg / n_levels:.1f}")
    print(
        f"headwater segments (level 0): {widths[0]} "
        f"({100 * widths[0] / n_seg:.0f}%)"
    )
    print(
        f"largest basin: {basins.max()} segments "
        f"({100 * basins.max() / n_seg:.0f}%)"
    )
    for n_threads in (8, 64):
        narrow = widths < n_threads
        print(
            f"levels narrower than {n_threads}: {narrow.sum()} of "
            f"{n_levels}, holding {widths[narrow].sum()} segments"
        )
    if args.widths:
        print("level widths:")
        print(np.array2string(widths, max_line_width=79, threshold=10**6))

    print()
    print("speedup bound by method (cut, main stem count for subtrees)")
    print(f"{'threads':>7} {'levels':>8} {'basins':>8} {'subtrees':>9}")
    for n_threads in N_THREADS:
        by_levels = n_seg / np.ceil(widths / n_threads).sum()
        by_basins = n_seg / most_loaded(basins, n_threads)
        time, cut, n_main = subtree_time(to_seg, size, n_threads)
        print(
            f"{n_threads:>7} {by_levels:>8.1f} {by_basins:>8.1f} "
            f"{n_seg / time:>9.1f}   (cut {cut}, main stem {n_main})"
        )


if __name__ == "__main__":
    main()
