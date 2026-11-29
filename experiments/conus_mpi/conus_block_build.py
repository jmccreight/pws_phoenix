"""Time and size the build of ONE block of hrus read alone from a
translated domain, then its runs: the shape of a by-hru calibration
(independent serial Models, no MPI, no messages).

    python conus_block_build.py TRANSLATION_YAML --blocks N
        [--block I] [--transposed] [--days D] [--runs R]
        [--collect NAME ...] [--verify]

The process takes block I of N equal blocks of the domain's hrus; I
defaults to SLURM_PROCID (0 without it), so

    srun -n N -c 1 --mem=0 python conus_block_build.py YAML --blocks N

starts N processes, one per block. Each prints ONE line of
``key=value`` fields:

- block, hrus, host, cores (the cores the process may run on)
- kit_s: assemble_from_translation(hru_block=...), the reads of the
  block's parameters, derived parameters and forcing
- model_s: kit.model()
- run1_s, run2_s, ...: each run of the window (reset() between runs)
- step_ms_median, step_ms_mean: over the steps of the LAST run, its
  first step left out
- rss_*_mb: the process's peak memory (ru_maxrss) after the imports,
  the kit, the model and the runs

--days D     the run's length from the control file's start_time
             (default 366; 0 = the control file's whole window)
--collect    variables kept in memory for the whole run
             (default hru_actet; give no name for none)
--verify     instead of a block: verify_translation(yaml), its
             seconds and peak memory. Run it in ONE process.
--no-mpi-init   set MPI4PY_RC_INITIALIZE=0 before any import, so that
             importing mpi4py does not initialize MPI. In an
             environment that holds mpixarray, xarray's first
             open_dataset imports it (xarray loads every installed
             backend), and with it mpi4py: each process is then an
             MPI rank although nothing here uses MPI. The field
             mpi_init reports it: no (mpi4py not imported), 0, 1.

THE CAMPAIGN. From a shell inside an salloc allocation, ONE command
launches every case under srun, keeps each case's raw lines in a log
directory, and prints a short table to paste:

    python conus_block_build.py YAML --campaign one   # one node
    python conus_block_build.py YAML --campaign extra two   # two nodes
    python conus_block_build.py YAML --campaign all

``one``: the check, one block alone, then every block on one node.
``extra`` (needs two nodes): the whole record from the (time, nhru)
file; the two-node block size on one node; the one-node block size on
two nodes. ``two``: every core of two nodes. As a batch job:
conus_block_build.sbatch beside this file.

--counts A B C   processes of the three sizes of case (default
                 64 128 256: one node, one full node, two nodes)
--local          launch with plain processes (SLURM_PROCID set by
                 hand) instead of srun: a check on a small domain
--log-dir DIR    where the raw lines go (default
                 ./conus_block_build_logs/<date_time>)
--summarize DIR  print the table again from a log directory
"""

import argparse
import collections
import faulthandler
import os
import pathlib as pl
import resource
import socket
import subprocess
import sys
import time

# a process killed by a signal (an abort inside a library) prints
# where python was
faulthandler.enable()
if "--no-mpi-init" in sys.argv:
    os.environ["MPI4PY_RC_INITIALIZE"] = "0"
time_start = time.perf_counter()

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
import yaml  # noqa: E402

from pws_phoenix.prms_translate import (  # noqa: E402
    assemble_from_translation,
    from_control,
    load_control,
    verify_translation,
)
from pws_phoenix.prms_translate.parameters import SLOT_GRIDS  # noqa: E402

DT = np.float64(86400.0)


def peak_mb() -> float:
    """The process's peak resident memory so far, MB (ru_maxrss is
    kilobytes on Linux and bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024.0**2 if sys.platform == "darwin" else 1024.0)


def mpi_init() -> str:
    if "mpi4py.MPI" not in sys.modules:
        return "no"
    return str(int(sys.modules["mpi4py.MPI"].Is_initialized()))


def cores() -> str:
    if not hasattr(os, "sched_getaffinity"):
        return "na"
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) > 4:
        return f"{allowed[0]}-{allowed[-1]}({len(allowed)})"
    return ",".join(str(cc) for cc in allowed)


def cases(counts: list[int]) -> dict[str, list[tuple]]:
    """Per campaign: (tag, nodes, processes, arguments) of each case."""
    small, node, two_nodes = (str(cc) for cc in counts)
    whole = ["--transposed", "--days", "0"]
    return {
        "one": [
            ("verify", 1, 1, ["--verify"]),
            (f"alone_1of{small}_366d", 1, 1, ["--blocks", small]),
            (f"{small}_366d_time_first", 1, int(small), ["--blocks", small]),
            (
                f"{small}_366d_transposed",
                1,
                int(small),
                ["--blocks", small, "--transposed"],
            ),
            (
                f"{small}_whole_transposed",
                1,
                int(small),
                ["--blocks", small] + whole,
            ),
            (
                f"{node}_whole_transposed",
                1,
                int(node),
                ["--blocks", node] + whole,
            ),
        ],
        "extra": [
            ("verify", 1, 1, ["--verify"]),
            (
                f"{small}_whole_time_first",
                1,
                int(small),
                ["--blocks", small, "--days", "0"],
            ),
            (
                f"{node}of{two_nodes}_whole_transposed_1node",
                1,
                int(node),
                ["--blocks", two_nodes] + whole,
            ),
            (
                f"{node}_whole_transposed_2nodes",
                2,
                int(node),
                ["--blocks", node] + whole,
            ),
        ],
        "two": [
            (
                f"{two_nodes}_whole_transposed_2nodes_no_mpi_init",
                2,
                int(two_nodes),
                ["--blocks", two_nodes, "--no-mpi-init"] + whole,
            ),
            (
                f"{two_nodes}_whole_transposed_2nodes",
                2,
                int(two_nodes),
                ["--blocks", two_nodes] + whole,
            ),
        ],
    }


def launch(
    nodes: int, n_proc: int, arguments: list[str], local: bool
) -> tuple[int, str]:
    """Run one case; its return code and everything it printed."""
    command = [sys.executable, __file__] + arguments
    if not local:
        srun = ["srun", "-N", str(nodes), "-n", str(n_proc), "-c", "1"]
        if nodes > 1:
            srun += ["--ntasks-per-node", str(n_proc // nodes)]
        done = subprocess.run(
            srun + ["--mem=0"] + command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return done.returncode, done.stdout
    started = [
        subprocess.Popen(
            command,
            env=os.environ | {"SLURM_PROCID": str(ii)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for ii in range(n_proc)
    ]
    outputs = [pp.communicate()[0] for pp in started]
    return max(pp.returncode for pp in started), "".join(outputs)


def med_max(rows: list[dict[str, str]], key: str, digits: int) -> str:
    values = [float(rr[key]) for rr in rows if key in rr]
    if not values:
        return "na"
    return f"{np.median(values):.{digits}f}/{max(values):.{digits}f}"


def summarize(log_dir: pl.Path) -> None:
    """The table of a log directory: one row per case, the values as
    median/max over its processes."""
    header = (
        f"{'case':<42}{'n':>4}{'days':>6}{'wall_s':>7}  "
        f"{'kit_s':>11}  {'model_s':>9}  {'run2_s':>13}  "
        f"{'step_ms':>11}  {'slow':>4}  {'rss_mb':>9}  {'rss_gb':>6}"
    )
    print(
        "values are median/max over a case's processes; slow = "
        "processes over 1.5 x the median step; rss_gb = sum of peaks"
    )
    print(header)
    notes = []
    for log in sorted(
        log_dir.glob("*.log"), key=lambda pp: pp.stat().st_mtime
    ):
        lines = log.read_text().splitlines()
        rows = [
            dict(tok.split("=", 1) for tok in ll.split())
            for ll in lines
            if ll.startswith(("block=", "host="))
        ]
        meta = dict(
            tok.split("=", 1)
            for ll in lines
            if ll.startswith("#campaign")
            for tok in ll.split()[1:]
        )
        tag = log.stem.split("_", 1)[1]
        if rows and "verify_s" in rows[0]:
            print(
                f"{tag:<42}{len(rows):>4}{'':>6}"
                f"{meta.get('wall_s', 'na'):>7}  verify_s="
                f"{rows[0]['verify_s']} rss_mb={rows[0]['rss_verify_mb']}"
            )
        else:
            steps = [
                float(rr["step_ms_median"])
                for rr in rows
                if "step_ms_median" in rr
            ]
            limit = 1.5 * np.median(steps) if steps else 0.0
            slow = [
                rr
                for rr in rows
                if float(rr.get("step_ms_median", 0.0)) > limit
            ]
            peaks = [
                float(rr["rss_run_mb"]) for rr in rows if "rss_run_mb" in rr
            ]
            print(
                f"{tag:<42}{len(rows):>4}"
                f"{rows[0].get('days', 'na') if rows else 'na':>6}"
                f"{meta.get('wall_s', 'na'):>7}  "
                f"{med_max(rows, 'kit_s', 2):>11}  "
                f"{med_max(rows, 'model_s', 2):>9}  "
                f"{med_max(rows, 'run2_s', 1):>13}  "
                f"{med_max(rows, 'step_ms_median', 3):>11}  "
                f"{len(slow):>4}  {med_max(rows, 'rss_run_mb', 0):>9}  "
                f"{sum(peaks) / 1024.0:>6.1f}"
            )
            for rr in sorted(
                slow, key=lambda rr: -float(rr["step_ms_median"])
            )[:6]:
                notes.append(
                    f"  slow in {tag}: block {rr['block']} {rr['host']} "
                    f"cores {rr['cores']} step_ms "
                    f"{rr['step_ms_median']} run2_s {rr.get('run2_s')}"
                )
            hosts = sorted({rr["host"] for rr in rows})
            if len(hosts) > 1:
                for host in hosts:
                    on_host = [rr for rr in rows if rr["host"] == host]
                    notes.append(
                        f"  {tag} on {host}: {len(on_host)} processes, "
                        f"step_ms {med_max(on_host, 'step_ms_median', 3)}"
                    )
        if meta.get("returncode", "0") != "0":
            other = [
                ll
                for ll in lines
                if not ll.startswith(("block=", "host=", "#campaign"))
            ]
            # the processes print the same lines: each distinct line
            # once, with its count, in the order first seen
            counts = collections.Counter(ll.strip() for ll in other)
            notes.append(
                f"  {tag}: return code {meta['returncode']}, "
                f"{len(other)} other lines, {len(counts)} distinct; "
                "count x line, the first 30:"
            )
            notes += [
                f"    {nn:>4} x {ll[:150]}"
                for ll, nn in list(counts.items())[:30]
            ]
        with_mpi = [rr for rr in rows if rr.get("mpi_init") == "1"]
        if with_mpi:
            notes.append(
                f"  {tag}: MPI was initialized in {len(with_mpi)} of "
                f"{len(rows)} processes"
            )
    print("\n".join(notes))
    print(f"raw lines: {log_dir}")


def campaign(args: argparse.Namespace) -> None:
    chosen = cases(args.counts)
    todo = [
        case
        for name in (
            ["one", "extra", "two"]
            if "all" in args.campaign
            else args.campaign
        )
        for case in chosen[name]
    ]
    log_dir = args.log_dir or pl.Path("conus_block_build_logs") / (
        time.strftime("%Y%m%d_%H%M%S")
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    for ii, (tag, nodes, n_proc, arguments) in enumerate(todo):
        print(f"running {tag} ...", file=sys.stderr, flush=True)
        time_0 = time.perf_counter()
        returncode, output = launch(
            nodes,
            n_proc,
            [str(args.translation_yaml)] + arguments,
            args.local,
        )
        wall = time.perf_counter() - time_0
        (log_dir / f"{ii:02d}_{tag}.log").write_text(
            output + f"#campaign wall_s={wall:.0f} returncode={returncode}\n"
        )
    summarize(log_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("translation_yaml", type=pl.Path, nargs="?")
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument(
        "--block", type=int, default=int(os.environ.get("SLURM_PROCID", "0"))
    )
    parser.add_argument("--transposed", action="store_true")
    parser.add_argument("--days", type=int, default=366)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--collect", nargs="*", default=["hru_actet"])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--no-mpi-init", action="store_true")
    parser.add_argument(
        "--campaign", nargs="+", choices=["one", "extra", "two", "all"]
    )
    parser.add_argument("--counts", type=int, nargs=3, default=[64, 128, 256])
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--log-dir", type=pl.Path)
    parser.add_argument("--summarize", type=pl.Path)
    args = parser.parse_args()
    if args.summarize is not None:
        summarize(args.summarize)
        return
    if args.campaign is not None:
        campaign(args)
        return

    fields: dict[str, object] = {"host": socket.gethostname()}
    fields["cores"] = cores()
    fields["import_s"] = f"{time.perf_counter() - time_start:.2f}"
    fields["rss_import_mb"] = f"{peak_mb():.0f}"

    if args.verify:
        time_0 = time.perf_counter()
        verify_translation(args.translation_yaml)
        fields["verify_s"] = f"{time.perf_counter() - time_0:.2f}"
        fields["rss_verify_mb"] = f"{peak_mb():.0f}"
        fields["mpi_init"] = mpi_init()
        print(" ".join(f"{kk}={vv}" for kk, vv in fields.items()), flush=True)
        return

    # the domain's number of hrus and the control file's start_time
    info = yaml.safe_load(args.translation_yaml.read_text())
    domain_dir = args.translation_yaml.parent
    with xr.open_dataset(domain_dir / info["parameter_file"]) as params:
        nhru = params.sizes["nhru"]
    control_copy = domain_dir / info["control_copy"]
    cfg = from_control(load_control(control_copy), control_copy)

    bounds = np.linspace(0, nhru, args.blocks + 1).astype(int)
    start, stop = int(bounds[args.block]), int(bounds[args.block + 1])
    control: dict[str, object] = {"calibration_mode": True}
    if args.collect:
        control["collect_var_names"] = args.collect
    if args.days > 0:
        control["end_time"] = cfg.start_time + np.timedelta64(
            args.days - 1, "D"
        )
    hru_slots = [slot for slot, grid in SLOT_GRIDS.items() if grid == "nhru"]
    hru_slots = [slot for slot in hru_slots if slot in cfg.classes]

    fields = {"block": f"{args.block}/{args.blocks}"} | fields
    fields["hrus"] = f"{start}-{stop}({stop - start})"
    fields["file"] = "transposed" if args.transposed else "time_first"

    time_0 = time.perf_counter()
    kit = assemble_from_translation(
        args.translation_yaml,
        control=control,
        processes=hru_slots,
        hru_block=(start, stop),
        transposed=args.transposed,
    )
    fields["kit_s"] = f"{time.perf_counter() - time_0:.2f}"
    fields["rss_kit_mb"] = f"{peak_mb():.0f}"

    time_0 = time.perf_counter()
    model = kit.model()
    fields["model_s"] = f"{time.perf_counter() - time_0:.2f}"
    fields["rss_model_mb"] = f"{peak_mb():.0f}"
    fields["days"] = model.ntime

    step_s = np.empty(model.ntime)
    for rr in range(args.runs):
        if rr > 0:
            model.reset()
        time_0 = time.perf_counter()
        for tt in range(model.ntime):
            time_step = time.perf_counter()
            model.step(DT)
            step_s[tt] = time.perf_counter() - time_step
        fields[f"run{rr + 1}_s"] = f"{time.perf_counter() - time_0:.2f}"
    if model.ntime > 1:
        fields["step_ms_median"] = f"{np.median(step_s[1:]) * 1e3:.3f}"
        fields["step_ms_mean"] = f"{step_s[1:].mean() * 1e3:.3f}"
    fields["rss_run_mb"] = f"{peak_mb():.0f}"
    fields["mpi_init"] = mpi_init()
    # printed before finalize(): a process that dies in finalize() or
    # at exit still reports
    print(" ".join(f"{kk}={vv}" for kk, vv in fields.items()), flush=True)
    model.finalize()


if __name__ == "__main__":
    main()
