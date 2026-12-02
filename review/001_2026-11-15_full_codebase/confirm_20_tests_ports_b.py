"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 20
(20_tests_ports_b.md), the port tests, part B.

Three kinds of probe. (a) A name of a test module or of the package
is replaced IN THIS PROCESS ONLY (no file is edited) and the test
file is run with pytest in this process. (b) A run the slice has no
test for: PRMSRunoffAg from disk, and the live pair PRMSRunoffAg ->
PRMSSoilzoneAgObsET, on the analysis configuration with the dynamic
`ag_frac`, compared with the analysis answers. (c) Facts read from
the parameter files and the answer files.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_20_tests_ports_b.py

A probe can be chosen by a part of its name, for example `20_3`.

In every run here a Discretization given a Path loads its file and
closes it (`grid_files_loaded`), and the time limit is set again
after every test (`arm`): see confirm_19_tests_ports_a.py and
finding 2.10.

The pair of 20.1 is not on the list at the end of the findings file;
it is the run the note of slice 10 asks for ("no comparison of the
coupled pair at or after step 366").

Not probed here: 20.5 and 20.11 (the MPI script); 20.6 (reading; its
NoDprst part was run under 19.7); 20.12 (compared with the coverage
reports earlier in step 0b, but for the iteration limit, which is
under 20.7 here); 20.13 (reading).
"""

import collections
import contextlib
import faulthandler
import io
import os
import pathlib as pl
import sys
import tempfile
import time
import warnings

import numpy as np
import pytest
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.hydrology.prms_runoff import PRMSRunoffAg
from pws_phoenix.hydrology.prms_soilzone_ag import PRMSSoilzoneAgObsET
from pws_phoenix.model import Model

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HARNESS_DIR = ROOT / "tests"
sys.path.insert(0, str(HARNESS_DIR))
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
FGR = DATA / "fgr_ag_2yr"
SPINUP = FGR / "output_spinup"
ANALYSIS = FGR / "output_analysis"

# the answer directories the 12 files of the slice read
SLICE_ANSWER_DIRS = (
    DATA / "drb_2yr" / "output",
    DATA / "drb_2yr" / "output_no_dprst",
    SPINUP,
    ANALYSIS,
)
# 20.2: the parameters that decide whether a domain has the case
PARAMETER_NAMES = (
    "sat_threshold",
    "dprst_frac",
    "dprst_frac_open",
    "pref_flow_den",
    "pref_flow_infil_frac",
    "hru_type",
    "hru_percent_imperv",
)
# 20.2: the answers the finding says are zero
ZERO_NAMES = (
    "dunnian_flow",
    "dprst_vol_clos",
    "dprst_vol_clos_frac",
    "dprst_area_clos",
    "dprst_area_clos_max",
    "pref_flow",
    "pref_flow_in",
    "pref_flow_infil",
    "pref_flow_stor",
    "pref_flow_stor_change",
    "pref_flow_stor_prev",
    "pref_flow_max",
)
# 20.10: the change variables the ObsET test leaves out
FIVE = (
    "ag_soil_moist_change",
    "ag_soil_rechr_change",
    "slow_stor_change",
    "soil_lower_change",
    "soil_rechr_change",
)
# rtol = atol, from looser than the Ag standard down to bit for bit
LADDER = (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-8, 1.0e-10, 0.0)
# the whole script: a run that has not ended by then prints the stack
# and exits (a netCDF open that does not return was met in slice 17)
LIMIT_SECONDS = 20 * 60

RESULTS: list[tuple[str, str]] = []
CURRENT = {"test": ""}
DEADLINE = [0.0]


def arm() -> None:
    """Set the limit again: pytest's faulthandler plugin cancels a
    pending dump on a test exception (confirm_19_tests_ports_a.py)."""
    left = max(DEADLINE[0] - time.monotonic(), 1.0)
    faulthandler.dump_traceback_later(left, exit=True)


@contextlib.contextmanager
def grid_files_loaded():
    """A Discretization given a Path loads the file and closes it.
    As the package is, the file stays open (finding 2.10), and with
    one model still held, or a test that did not pass, a later open
    of the same file does not return."""
    original = Discretization.__init__

    def init(self, dims, *, parameters=None, **kwargs):
        if isinstance(parameters, pl.Path):
            parameters = xr.load_dataset(parameters)
        original(self, dims, parameters=parameters, **kwargs)

    with replaced(Discretization, "__init__", init):
        yield


def report(finding: str, confirmed: bool | None, observed: str) -> None:
    verdict = {True: "CONFIRMED", False: "NOT CONFIRMED", None: "SEE OUTPUT"}
    RESULTS.append((finding, verdict[confirmed]))
    print(f"[{finding}] {verdict[confirmed]}: {observed}", flush=True)


def progress(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def describe(exc: BaseException | None) -> str:
    if exc is None:
        return "no error"
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {first[:200]}"


def short_id(nodeid: str) -> str:
    path, _, rest = nodeid.partition("::")
    return f"{path.rsplit('/', 1)[-1]}::{rest}"


@contextlib.contextmanager
def replaced(owner, name: str, new):
    """Set `owner.name` for the block, then put back what was there."""
    had = name in vars(owner)
    old = vars(owner).get(name)
    setattr(owner, name, new)
    try:
        yield
    finally:
        if had:
            setattr(owner, name, old)
        else:
            delattr(owner, name)


class Tally:
    """Counts outcomes, keeps the named fixture values per test, and
    says which test is being set up or run."""

    def __init__(self, keep: tuple[str, ...] = ()) -> None:
        self.keep = keep
        self.outcomes: collections.Counter = collections.Counter()
        self.passed: list[str] = []
        self.not_passed: list[str] = []
        self.funcargs: dict[str, dict] = {}
        self.reasons: dict[str, str] = {}

    def pytest_runtest_logstart(self, nodeid, location):
        CURRENT["test"] = short_id(nodeid)
        arm()

    def pytest_runtest_call(self, item):
        for name in self.keep:
            if name in item.funcargs:
                held = self.funcargs.setdefault(short_id(item.nodeid), {})
                held[name] = item.funcargs[name]

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.outcome != "passed":
            self.outcomes[report.outcome] += 1
            if report.outcome == "passed":
                self.passed.append(short_id(report.nodeid))
            else:
                self.not_passed.append(short_id(report.nodeid))
                crash = getattr(report.longrepr, "reprcrash", None)
                message = str(getattr(crash, "message", "")).strip()
                self.reasons[short_id(report.nodeid)] = (
                    message.splitlines()[0][:200] if message else ""
                )
                arm()


def run(
    *names: str,
    tally: Tally | None = None,
    label: str = "",
    extra: tuple[str, ...] = (),
) -> Tally:
    """pytest in this process, so a change made here is what it runs."""
    tally = tally or Tally()
    began = time.perf_counter()
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        pytest.main(
            [
                *(str(HARNESS_DIR / nn) for nn in names),
                *extra,
                "-q",
                "--capture=no",
                "--rootdir",
                str(ROOT),
                "-p",
                "no:cacheprovider",
            ],
            plugins=[tally],
        )
    arm()
    progress(
        f"  {label or ', '.join(names)}: {counts(tally)} in "
        f"{time.perf_counter() - began:.0f} s"
    )
    return tally


def counts(tally: Tally) -> str:
    return ", ".join(f"{vv} {kk}" for kk, vv in sorted(tally.outcomes.items()))


def outcome_text(tally: Tally) -> str:
    return counts(tally) + (
        f"; not passed: {tally.reasons}" if tally.not_passed else ""
    )


def all_passed(tally: Tally) -> bool:
    return set(tally.outcomes) == {"passed"}


def kept_run(tally: Tally) -> dict | None:
    """The `model_run` fixture value of the first test that had one."""
    for held in tally.funcargs.values():
        if "model_run" in held:
            return held["model_run"]
    return None


def written(model_run: dict) -> xr.Dataset:
    return xr.load_dataset(
        model_run["control"]["output_serial_zarr"],
        engine="zarr",
        consolidated=False,
    )


def answer(directory: pl.Path, name: str) -> np.ndarray:
    """An answer file as `(time, hru)`, loaded and closed."""
    return xr.load_dataarray(directory / f"{name}.nc").values


def tightest(ours: np.ndarray, theirs: np.ndarray) -> str:
    """The last tolerance of LADDER (rtol = atol) at which every value
    is close, going down from the first."""
    met = "none of the ladder"
    for tol in LADDER:
        if not np.isclose(
            ours, theirs, rtol=tol, atol=tol, equal_nan=True
        ).all():
            break
        met = "bit for bit" if tol == 0.0 else f"{tol:.0e}"
    return met


def outside(
    name: str,
    ours: np.ndarray,
    theirs: np.ndarray,
    tol: tuple[float, float],
    where: np.ndarray | None = None,
) -> str:
    """What `np.testing.assert_allclose(ours, theirs, *tol)` would
    object to, over the `(time, hru)` entries of `where` (None: all).
    An empty string when it would pass."""
    bad = ~np.isclose(ours, theirs, rtol=tol[0], atol=tol[1], equal_nan=True)
    if where is not None:
        bad &= where
    if not bad.any():
        return ""
    days = np.nonzero(bad.any(axis=1))[0]
    gap = np.abs(ours - theirs)[bad]
    return (
        f"`{name}` (rtol {tol[0]:g}, atol {tol[1]:g}): {int(bad.sum())} "
        f"HRU-days on {int(bad.any(axis=0).sum())} HRUs, days "
        f"{int(days[0])} to {int(days[-1])}, largest difference "
        f"{float(np.nanmax(gap)):.3g}"
    )


def compared(
    names,
    ours,
    directory: pl.Path,
    tolerances: dict,
    default: tuple[float, float],
    where=None,
) -> tuple[list[str], list[str]]:
    """Each name of `ours` against its answer file: the names within
    the tolerance, and a note for each that is not. `where` is one
    mask for every name, or a dict of masks by name."""
    within, notes = [], []
    for nn in names:
        mask = where.get(nn) if isinstance(where, dict) else where
        note = outside(
            nn,
            ours[nn].values,
            answer(directory, nn),
            tolerances.get(nn, default),
            mask,
        )
        if note:
            notes.append(note)
        else:
            within.append(nn)
    return within, notes


def analysis_forcings(names) -> dict[str, xr.DataArray]:
    return {
        nn: xr.load_dataarray(ANALYSIS / f"{nn}.nc").rename({"nhm_id": "nhru"})
        for nn in names
    }


def change_days(ag_frac: np.ndarray) -> np.ndarray:
    """The steps on which `ag_frac` differs from the step before."""
    return np.nonzero((np.diff(ag_frac, axis=0) != 0.0).any(axis=1))[0] + 1


def periods(n_time: int, n_hru: int, days: np.ndarray) -> dict:
    """Masks of the days before the first change, the change days,
    and the days after the first change that are not change days."""
    index = np.arange(n_time)[:, None] * np.ones((1, n_hru), dtype=np.int64)
    first = int(days[0]) if days.size else n_time
    on_change = np.isin(index, days)
    return {
        "before the change": index < first,
        "on the change day": on_change,
        "after the change": (index > first) & ~on_change,
    }


# ---- 20.2, 20.8: facts from the parameter and answer files --------------


def domain_parameters(domain: pl.Path) -> dict[str, np.ndarray]:
    """The first array of each name of PARAMETER_NAMES in the
    domain's `parameters_*.nc` files, each loaded and closed."""
    found: dict[str, np.ndarray] = {}
    for file_name in sorted(domain.glob("parameters_*.nc")):
        parameters = xr.load_dataset(file_name)
        for nn in PARAMETER_NAMES:
            if nn in parameters and nn not in found:
                found[nn] = parameters[nn].values
    return found


def probe_20_2_parameters():
    """20.2 says it did not read whether any other domain in
    `test_data/` has `sat_threshold < 999`, closed depressions or
    `pref_flow_den > 0`; 8.6, 8.7, 9.3, 9.4 and 10.6 say the same of
    HRUs that are not LAND and of HRUs with no pervious area."""
    for domain in sorted(dd for dd in DATA.iterdir() if dd.is_dir()):
        held = domain_parameters(domain)
        if "sat_threshold" not in held:
            continue
        notes = [f"{held['sat_threshold'].shape[0]} HRUs"]
        notes.append(
            f"`sat_threshold` min {float(held['sat_threshold'].min()):g}, "
            f"below 999 on {int((held['sat_threshold'] < 999.0).sum())}"
        )
        if "dprst_frac" in held and "dprst_frac_open" in held:
            has = held["dprst_frac"] > 0.0
            part_closed = held["dprst_frac_open"] < 1.0
            notes.append(
                f"`dprst_frac > 0` on {int(has.sum())}, `dprst_frac_open < 1` "
                f"on {int(part_closed.sum())}, both (a closed depression) "
                f"on {int((has & part_closed).sum())}"
            )
        for nn, text in (
            ("pref_flow_den", "> 0"),
            ("pref_flow_infil_frac", "!= 0"),
        ):
            if nn not in held:
                notes.append(f"`{nn}` is in no parameter file")
                continue
            hit = held[nn] > 0.0 if text == "> 0" else held[nn] != 0.0
            notes.append(
                f"`{nn} {text}` on {int(hit.sum())} (values from "
                f"{float(held[nn].min()):g} to {float(held[nn].max()):g})"
            )
        if "hru_type" in held:
            values, n_each = np.unique(held["hru_type"], return_counts=True)
            notes.append(
                "`hru_type` counts "
                f"{dict(zip(values.tolist(), n_each.tolist(), strict=True))}"
            )
        if "hru_percent_imperv" in held and "dprst_frac" in held:
            covered = held["hru_percent_imperv"] + held["dprst_frac"]
            notes.append(
                "`hru_percent_imperv + dprst_frac >= 1` (no pervious "
                f"area) on {int((covered >= 1.0).sum())}, largest "
                f"{float(covered.max()):.4g}"
            )
        report(f"20.2 (parameters of {domain.name})", None, "; ".join(notes))


def probe_20_2_answers():
    """20.2 and 20.8: which of the answers named as zero are zero on
    every HRU and every day, in every answer directory of
    `test_data/`; and whether an answer the slice reads holds nan."""
    confirmed = True
    for domain in sorted(dd for dd in DATA.iterdir() if dd.is_dir()):
        for directory in sorted(domain.glob("output*")):
            there = [
                nn for nn in ZERO_NAMES if (directory / f"{nn}.nc").exists()
            ]
            if not there:
                continue
            zero, not_zero = [], []
            for nn in there:
                values = answer(directory, nn)
                if (values == 0.0).all():
                    zero.append(nn)
                else:
                    not_zero.append(
                        f"`{nn}` (not zero on {int((values != 0.0).sum())} "
                        f"of {values.size}, largest "
                        f"{float(np.nanmax(np.abs(values))):.4g})"
                    )
            in_slice = directory in SLICE_ANSWER_DIRS
            if in_slice and not_zero:
                confirmed = False
            report(
                f"20.2, 20.8 (answers of {domain.name}/{directory.name}"
                f"{', read by the slice' if in_slice else ''})",
                None,
                f"zero on every HRU and day: {zero or 'none'}; not zero: "
                f"{not_zero or 'none'}",
            )
    report(
        "20.2, 20.8 (the four answer directories the slice reads)",
        confirmed,
        "every answer named in ZERO_NAMES that is there is zero on every "
        "HRU and day"
        if confirmed
        else "an answer named as zero is not zero (the lines above)",
    )
    total, notes = 0, []
    for directory in SLICE_ANSWER_DIRS:
        for file_name in sorted(directory.glob("*.nc")):
            try:
                values = xr.load_dataarray(file_name).values
            except ValueError:  # a file of more than one variable
                notes.append(f"{directory.name}/{file_name.name}: not read")
                continue
            if values.dtype.kind != "f":
                continue
            total += 1
            missing = int((~np.isfinite(values)).sum())
            if missing:
                notes.append(
                    f"{directory.name}/{file_name.name}: {missing} not finite"
                )
    report(
        "checklist T, nan in the answers",
        None,
        f"{total} float answer files in the four directories the slice "
        "reads (every file, read by a test or not); "
        + ("; ".join(notes) if notes else "every value is finite"),
    )


def probe_20_12_aet_observed():
    """10.7 and 20.12: does `aet_observed.nc` hold -1.0 (missing), or
    another negative, on an ag HRU-day of the ObsET run?"""
    import test_prms_soilzone_ag_obs_et as obs_tests

    template = analysis_forcings(("potet",))["potet"]
    ag_frac = obs_tests._dynamic_ag_frac(template).values
    observed = (
        xr.load_dataarray(FGR / "aet_observed.nc")
        .sel(time=template["time"])
        .transpose("time", ...)
        .values
    )
    is_ag = ag_frac > 0.0
    report(
        "20.12, 10.7 (`aet_observed` on ag HRU-days)",
        None,
        f"{int(is_ag.sum())} ag HRU-days of {is_ag.size}; "
        f"`aet_observed == -1.0` on {int(((observed == -1.0) & is_ag).sum())}"
        " of them; another negative value on "
        f"{int(((observed < 0.0) & (observed != -1.0) & is_ag).sum())}; nan "
        f"on {int((np.isnan(observed) & is_ag).sum())}; on HRU-days that "
        f"are not ag, -1.0 on {int(((observed == -1.0) & ~is_ag).sum())}",
    )


# ---- 20.1: the dynamic `ag_frac`, compared with the analysis answers ----


def model_ran(process_dict: dict, output_names: list[str], budget) -> dict:
    """One Model on fgr_ag_2yr, run over the whole record. Returns
    what it wrote, the processes, the error (or None) and the number
    of warnings."""
    with tempfile.TemporaryDirectory() as out_dir:
        control = {
            "output_var_names": output_names,
            "budget": budget,
            "output_serial_zarr": pl.Path(out_dir) / "probe.zarr",
            "time_chunk_size": 61,
        }
        discretizations = {
            "nhru": Discretization(
                ["nhru"],
                parameters=xr.load_dataset(FGR / "parameters_dis_hru.nc"),
            ),
        }
        error = None
        model = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with Model(
                    process_dict, control, discretizations=discretizations
                ) as model:
                    model.run(np.float64(1.0), np.int32(model.ntime))
            except Exception as exc:
                error = exc
        output = None
        if model is not None:
            output = xr.load_dataset(
                control["output_serial_zarr"],
                engine="zarr",
                consolidated=False,
            )
    return {
        "output": output,
        "model": model,
        "error": error,
        "n_warnings": len(caught),
        "first_warning": str(caught[0].message)[:300] if caught else "",
    }


def ran_with_budget(make_process_dict, output_names: list[str]) -> dict:
    """`budget = "error"`; when that raises, again with "warn", so
    that the whole record is there to compare."""
    ran = model_ran(make_process_dict(), output_names, "error")
    ran["budget_note"] = (
        f'`budget = "error"`: {describe(ran["error"])}, '
        f"{ran['n_warnings']} warnings"
    )
    if ran["error"] is not None:
        first_error = ran["budget_note"]
        ran = model_ran(make_process_dict(), output_names, "warn")
        ran["budget_note"] = (
            f'{first_error}; again with `budget = "warn"`: '
            f"{describe(ran['error'])}, {ran['n_warnings']} warnings, the "
            f"first: {ran['first_warning']}"
        )
    return ran


def by_period(
    names, output, tolerances, default, masks: dict, where=None
) -> str:
    """The comparison with the analysis answers, period by period."""
    parts = []
    for label, period in masks.items():
        if isinstance(where, dict):
            mask = {nn: period & where[nn] for nn in where}
            mask = {nn: mask.get(nn, period) for nn in names}
        else:
            mask = period if where is None else period & where
        within, notes = compared(
            names, output, ANALYSIS, tolerances, default, mask
        )
        parts.append(
            f"{label}: {len(within)} of {len(names)} variables within the "
            f"test's tolerance" + (f", not within: {notes}" if notes else "")
        )
    return "; ".join(parts)


def residual_note(output: xr.Dataset, name: str, days: np.ndarray) -> str:
    residual = np.abs(output[name].values)
    on_change = residual[days].max() if days.size else float("nan")
    return (
        f"`{name}`: largest over the record {float(np.nanmax(residual)):.3g}"
        f", on the change day {float(on_change):.3g}"
    )


def probe_20_1_runoff_dynamic():
    """PRMSRunoffAg alone, the fixture of tests/test_prms_runoff_ag.py
    with `output_analysis/` and the dynamic `ag_frac` of the ObsET
    test, compared with the analysis answers."""
    import test_prms_runoff_ag as runoff_tests
    import test_prms_soilzone_ag_obs_et as obs_tests

    forcings = analysis_forcings(runoff_tests.DISK_INPUT_NAMES)
    ag_frac = obs_tests._dynamic_ag_frac(forcings["potet"])
    days = change_days(ag_frac.values)
    changed = (
        ag_frac.values[days[0]] != ag_frac.values[days[0] - 1]
        if days.size
        else np.zeros(ag_frac.shape[1], dtype=bool)
    )

    def make_process_dict() -> dict:
        return {
            "prms_runoff_ag": {
                "class": PRMSRunoffAg,
                "discretization": "nhru",
                "parameters": xr.load_dataset(
                    FGR / "parameters_PRMSRunoffAg.nc"
                ),
                "ag_frac": ag_frac,
                **forcings,
            },
        }

    names = list(runoff_tests.ANSWER_NAMES)
    ran = ran_with_budget(
        make_process_dict, names + [runoff_tests.RESIDUAL_NAME]
    )
    report(
        "20.1 (PRMSRunoffAg alone, the dynamic `ag_frac`: the budget)",
        None,
        f"`ag_frac` changes on steps {days.tolist()} "
        f"({[str(tt)[:10] for tt in ag_frac['time'].values[days]]}), on "
        f"{int(changed.sum())} of {changed.shape[0]} HRUs; "
        f"{ran['budget_note']}"
        + (
            "; "
            + residual_note(ran["output"], runoff_tests.RESIDUAL_NAME, days)
            if ran["output"] is not None
            else ""
        ),
    )
    if ran["output"] is None:
        return
    default = (runoff_tests.RTOL, runoff_tests.ATOL)
    masks = periods(ag_frac.shape[0], ag_frac.shape[1], days)
    whole, whole_notes = compared(
        names, ran["output"], ANALYSIS, runoff_tests.PER_VAR_TOL, default
    )
    proc = ran["model"].model_dict["prms_runoff_ag"]
    statics = [
        f"`{nn}` {tightest(proc[nn].values, answer(ANALYSIS, nn)[0, :])}"
        for nn in runoff_tests.STATIC_ANSWER_NAMES
    ]
    report(
        "20.1 (PRMSRunoffAg alone, the dynamic `ag_frac`: the answers)",
        None,
        f"against `output_analysis/`, the tolerances of "
        f"tests/test_prms_runoff_ag.py: {len(whole)} of {len(names)} "
        f"variables within them over the whole record; "
        + by_period(
            names, ran["output"], runoff_tests.PER_VAR_TOL, default, masks
        )
        + "; the HRUs whose `ag_frac` changes, after the change: "
        + by_period(
            names,
            ran["output"],
            runoff_tests.PER_VAR_TOL,
            default,
            {"after the change": masks["after the change"]},
            where=np.tile(changed, (ag_frac.shape[0], 1)),
        )
        + f"; the statics against the first day (closest tolerance): "
        f"{', '.join(statics)}",
    )


def probe_20_1_pair_dynamic():
    """The live pair on the analysis configuration: PRMSRunoffAg ->
    PRMSSoilzoneAgObsET, the process_dict of
    tests/test_prms_runoff_soilzone_ag.py with the ObsET class, the
    dynamic `ag_frac` and `aet_observed`. No test builds this pair
    from disk inputs."""
    import test_prms_runoff_soilzone_ag as chain_tests
    import test_prms_soilzone_ag_obs_et as obs_tests

    runoff_forcings = analysis_forcings(chain_tests.RUNOFF_DISK_INPUTS)
    soilzone_forcings = analysis_forcings(chain_tests.SOILZONE_DISK_INPUTS)
    template = runoff_forcings["potet"]
    ag_frac = obs_tests._dynamic_ag_frac(template)
    aet_observed = (
        xr.load_dataarray(FGR / "aet_observed.nc")
        .sel(time=template["time"])
        .assign_coords(nhru=template["nhru"])
    )
    days = change_days(ag_frac.values)

    def make_process_dict() -> dict:
        return {
            "prms_runoff_ag": {
                "class": PRMSRunoffAg,
                "discretization": "nhru",
                "parameters": xr.load_dataset(
                    FGR / "parameters_PRMSRunoffAg.nc"
                ),
                "ag_frac": ag_frac,
                **runoff_forcings,
            },
            "prms_soilzone_ag_obs": {
                "class": PRMSSoilzoneAgObsET,
                "discretization": "nhru",
                "parameters": xr.load_dataset(
                    FGR / "parameters_PRMSSoilzoneAg.nc"
                ),
                "aet_observed": aet_observed,
                **soilzone_forcings,
            },
        }

    runoff_names = list(chain_tests.RUNOFF_ANSWER_NAMES)
    soil_names = list(obs_tests.ANSWER_NAMES)
    residuals = [
        "PRMSRunoffAg_mass_residual",
        obs_tests.RESIDUAL_NAME,
    ]
    ran = ran_with_budget(
        make_process_dict, runoff_names + soil_names + residuals
    )
    report(
        "20.1 (the live pair, the dynamic `ag_frac`: the budgets)",
        None,
        ran["budget_note"]
        + (
            "; "
            + "; ".join(
                residual_note(ran["output"], nn, days) for nn in residuals
            )
            if ran["output"] is not None
            else ""
        ),
    )
    if ran["output"] is None:
        return
    n_time, n_hru = ag_frac.shape
    masks = periods(n_time, n_hru, days)
    not_ag = ag_frac.values <= 0.0
    tolerances = {**obs_tests.PER_VAR_TOL, "dprst_vol_open": (3.0e-4, 3.0e-4)}
    default = (obs_tests.RTOL, obs_tests.ATOL)
    report(
        "20.1 (the live pair, the dynamic `ag_frac`: runoff's answers)",
        None,
        "against `output_analysis/`, the tolerances of the chain test: "
        + by_period(runoff_names, ran["output"], tolerances, default, masks),
    )
    report(
        "20.1 (the live pair, the dynamic `ag_frac`: the soil zone's answers)",
        None,
        "against `output_analysis/`, the tolerances and the mask of the "
        "ObsET test (9 variables on HRU-days that are not ag): "
        + by_period(
            soil_names,
            ran["output"],
            tolerances,
            default,
            masks,
            where={nn: not_ag for nn in obs_tests.NOT_AG_ONLY_NAMES},
        ),
    )


# ---- 20.3, 20.4: the mask, and the variables the chain leaves out -------


def ag_note(
    names, model_run: dict, directory, tolerances, default, is_ag
) -> str:
    """The masked variables on ag HRU-days alone."""
    output = written(model_run)
    names = [nn for nn in names if nn in output]
    within, notes = compared(
        names, output, directory, tolerances, default, is_ag
    )
    return (
        f"on the {int(is_ag.sum())} ag HRU-days "
        f"({int(is_ag.any(axis=0).sum())} HRUs) alone, of the "
        f"{len(names)} masked variables written: within the test's "
        f"tolerance {within or 'none'}; not within: {notes or 'none'}"
    )


def static_ag(n_time: int) -> np.ndarray:
    ag_static = xr.load_dataarray(FGR / "ag_frac_static.nc").values
    return np.tile(ag_static > 0.0, (n_time, 1))


def unchanged_note(tally: Tally, file_name: str) -> str:
    """When a changed run did not pass: the same file as it is."""
    if all_passed(tally):
        return ""
    again = run(file_name, label=f"{file_name}, unchanged")
    return f"; the same file unchanged: {outcome_text(again)}"


def probe_20_3_soilzone_ag():
    import test_prms_soilzone_ag as soil_tests

    masked = soil_tests.NOT_AG_ONLY_NAMES
    tally = Tally(keep=("model_run",))
    with replaced(soil_tests, "NOT_AG_ONLY_NAMES", ()):
        run(
            "test_prms_soilzone_ag.py",
            tally=tally,
            label="test_prms_soilzone_ag.py, no mask",
        )
    model_run = kept_run(tally)
    note = ""
    if model_run is not None:
        n_time = written(model_run).sizes["time"]
        note = "; " + ag_note(
            masked,
            model_run,
            SPINUP,
            soil_tests.PER_VAR_TOL,
            (soil_tests.RTOL, soil_tests.ATOL),
            static_ag(n_time),
        )
    tally.funcargs.clear()
    report(
        "20.3 (tests/test_prms_soilzone_ag.py, `NOT_AG_ONLY_NAMES` empty)",
        None,
        outcome_text(tally)
        + note
        + unchanged_note(tally, "test_prms_soilzone_ag.py"),
    )


def probe_20_3_obs_et():
    import test_prms_soilzone_ag_obs_et as obs_tests

    masked = obs_tests.NOT_AG_ONLY_NAMES
    tally = Tally(keep=("model_run",))
    with replaced(obs_tests, "NOT_AG_ONLY_NAMES", ()):
        run(
            "test_prms_soilzone_ag_obs_et.py",
            tally=tally,
            label="test_prms_soilzone_ag_obs_et.py, no mask",
        )
    model_run = kept_run(tally)
    note = ""
    if model_run is not None:
        note = "; " + ag_note(
            masked,
            model_run,
            ANALYSIS,
            obs_tests.PER_VAR_TOL,
            (obs_tests.RTOL, obs_tests.ATOL),
            model_run["ag_frac"].values > 0.0,
        )
    tally.funcargs.clear()
    report(
        "20.3 (tests/test_prms_soilzone_ag_obs_et.py, `NOT_AG_ONLY_NAMES` "
        "empty)",
        None,
        outcome_text(tally)
        + note
        + unchanged_note(tally, "test_prms_soilzone_ag_obs_et.py"),
    )


def probe_20_4_chain():
    """The chain with every soil-zone answer variable of
    tests/test_prms_soilzone_ag.py (and its tolerances), first with
    the mask as it is (20.4), then with the mask empty (20.3)."""
    import test_prms_runoff_soilzone_ag as chain_tests
    import test_prms_soilzone_ag as soil_tests

    in_chain = set(chain_tests.SOILZONE_ANSWER_NAMES)
    left_out = [nn for nn in soil_tests.ANSWER_NAMES if nn not in in_chain]
    never = [nn for nn in chain_tests.NOT_AG_ONLY_NAMES if nn not in in_chain]
    report(
        "20.4 (the counts)",
        (len(in_chain), len(soil_tests.ANSWER_NAMES), len(left_out))
        == (38, 55, 17),
        f"the chain compares {len(in_chain)} soil-zone variables, "
        f"tests/test_prms_soilzone_ag.py {len(soil_tests.ANSWER_NAMES)}; "
        f"left out of the chain ({len(left_out)}): {left_out}; names of "
        f"the chain's `NOT_AG_ONLY_NAMES` it never compares: {never}",
    )
    tolerances = {**chain_tests.PER_VAR_TOL, **soil_tests.PER_VAR_TOL}
    file_name = "test_prms_runoff_soilzone_ag.py"
    masked = chain_tests.NOT_AG_ONLY_NAMES
    no_mask = Tally(keep=("model_run",))
    with (
        replaced(
            chain_tests, "SOILZONE_ANSWER_NAMES", soil_tests.ANSWER_NAMES
        ),
        replaced(chain_tests, "PER_VAR_TOL", tolerances),
    ):
        all_55 = run(file_name, label="the chain, all 55, the mask as it is")
        with replaced(chain_tests, "NOT_AG_ONLY_NAMES", ()):
            run(file_name, tally=no_mask, label="the chain, all 55, no mask")
    report(
        "20.4 (the chain with all 55 soil-zone answer variables)",
        None,
        outcome_text(all_55) + unchanged_note(all_55, file_name),
    )
    model_run = kept_run(no_mask)
    note = ""
    if model_run is not None:
        n_time = written(model_run).sizes["time"]
        note = "; " + ag_note(
            masked,
            model_run,
            SPINUP,
            tolerances,
            (chain_tests.RTOL, chain_tests.ATOL),
            static_ag(n_time),
        )
    no_mask.funcargs.clear()
    report(
        "20.3 (the chain with all 55, `NOT_AG_ONLY_NAMES` empty)",
        None,
        outcome_text(no_mask) + note,
    )


# ---- 20.7: the iteration ------------------------------------------------


@contextlib.contextmanager
def iterations_noted(seen: dict):
    """After every step of a PRMSSoilzoneAgObsET: its `iter_count`
    (one number, the same on every HRU) and the end statuses."""
    original = PRMSSoilzoneAgObsET.calculate

    def calculate(self, dt, time):
        original(self, dt, time)
        seen["count"].append(int(self._refs["iter_count"].max()))
        seen["status"].update(self._refs["iter_end_status"].tolist())
        seen["limit"] = self._max_iter

    with replaced(PRMSSoilzoneAgObsET, "calculate", calculate):
        yield


def no_second_pass(ag_soilwater_deficit, ag_irrigation_add, *rest):
    """In place of `_adjust_irrigation`: no HRU asks for irrigation,
    so no day has a second pass."""
    ag_soilwater_deficit[:] = 0.0
    return False, 0, 0.0


def probe_20_7_iterations():
    file_name = "test_prms_soilzone_ag_obs_et.py"
    target = f"{file_name}::TestPRMSSoilzoneAgObsET::test_iteration_ran"
    seen = {"count": [], "status": collections.Counter(), "limit": None}
    with iterations_noted(seen):
        as_it_is = run(file_name, label="the ObsET test as it is")
    count = np.array(seen["count"])
    if count.size == 0:
        report(
            "20.7, 20.12 (`iter_count` over the ObsET run as it is)",
            None,
            f"no step of a PRMSSoilzoneAgObsET ran: {outcome_text(as_it_is)}",
        )
        return
    report(
        "20.7, 20.12 (`iter_count` over the ObsET run as it is)",
        None,
        f"{outcome_text(as_it_is)}; {count.shape[0]} steps; a second pass "
        f"(`iter_count >= 2`) on {int((count >= 2).sum())} days, the "
        f"largest `iter_count` {int(count.max())}, on the last day "
        f"{int(count[-1])}; `max_soilzone_ag_iter` = {seen['limit']}, "
        f"reached on {int((count >= seen['limit']).sum())} days; end "
        f"statuses over all HRU-days: {dict(sorted(seen['status'].items()))}",
    )
    seen = {"count": [], "status": collections.Counter(), "limit": None}
    with (
        iterations_noted(seen),
        replaced(
            PRMSSoilzoneAgObsET,
            "_adjust_irrigation",
            staticmethod(no_second_pass),
        ),
    ):
        changed = run(file_name, label="the ObsET test, no second pass")
    count = np.array(seen["count"])
    report(
        "20.7",
        target in changed.passed and count.size > 0 and int(count.max()) == 1,
        f"with `_adjust_irrigation` asking for no second pass (largest "
        f"`iter_count` over {count.shape[0]} steps: "
        f"{int(count.max()) if count.size else 'no step ran'}): "
        f"`test_iteration_ran` passes: {target in changed.passed}; the "
        f"file: {outcome_text(changed)}",
    )


# ---- 20.9: a test that asserts nothing ----------------------------------


def probe_20_9_statics():
    """With `np.testing.assert_allclose` raising on any call, a
    parametrization that still passes made no comparison."""

    from numpy import testing as numpy_testing

    def called(*args, **kwargs):
        raise AssertionError("np.testing.assert_allclose was called")

    with replaced(numpy_testing, "assert_allclose", called):
        tally = run(
            "test_prms_no_dprst_parity.py",
            label="test_static_init_quantities, assert_allclose raising",
            extra=("-k", "test_static_init_quantities"),
        )
    still = sorted(nn.split("::")[-1] for nn in tally.passed)
    report(
        "20.9",
        len(tally.passed) == 2 and len(tally.not_passed) == 1,
        "`test_static_init_quantities` with `np.testing.assert_allclose` "
        f"raising when called: passed {still}; not passed "
        f"{tally.reasons}",
    )


# ---- 20.10: the five change variables -----------------------------------


def probe_20_10_change_variables():
    import test_prms_soilzone_ag_obs_et as obs_tests

    file_name = "test_prms_soilzone_ag_obs_et.py"
    tally = Tally(keep=("model_run",))
    with replaced(obs_tests, "ANSWER_NAMES", obs_tests.ANSWER_NAMES + FIVE):
        run(file_name, tally=tally, label="the ObsET test, the five added")
    model_run = kept_run(tally)
    note = ""
    if model_run is not None:
        output = written(model_run)
        ag_frac = model_run["ag_frac"].values
        days = change_days(ag_frac)
        masks = periods(ag_frac.shape[0], ag_frac.shape[1], days)
        other_days = masks["before the change"] | masks["after the change"]
        default = (obs_tests.RTOL, obs_tests.ATOL)
        parts = []
        for label, mask in (
            ("the days that are not a change day, every HRU", other_days),
            (
                "the days that are not a change day, HRU-days that are not ag",
                other_days & (ag_frac <= 0.0),
            ),
            (
                f"the change day (steps {days.tolist()})",
                masks["on the change day"],
            ),
        ):
            within, notes = compared(
                FIVE, output, ANALYSIS, obs_tests.PER_VAR_TOL, default, mask
            )
            parts.append(
                f"{label}: within the tolerance {within or 'none'}; not "
                f"within: {notes or 'none'}"
            )
        note = "; " + "; ".join(parts)
    tally.funcargs.clear()
    report(
        "20.10 (the five change variables added to the ObsET test)",
        None,
        outcome_text(tally) + note,
    )


def main() -> None:
    wanted = sys.argv[1:]
    probes = {
        "probe_20_2_parameters": probe_20_2_parameters,
        "probe_20_2_answers": probe_20_2_answers,
        "probe_20_12_aet_observed": probe_20_12_aet_observed,
        "probe_20_9_statics": probe_20_9_statics,
        "probe_20_1_runoff_dynamic": probe_20_1_runoff_dynamic,
        "probe_20_1_pair_dynamic": probe_20_1_pair_dynamic,
        "probe_20_3_soilzone_ag": probe_20_3_soilzone_ag,
        "probe_20_3_obs_et": probe_20_3_obs_et,
        "probe_20_4_chain": probe_20_4_chain,
        "probe_20_7_iterations": probe_20_7_iterations,
        "probe_20_10_change_variables": probe_20_10_change_variables,
    }
    DEADLINE[0] = time.monotonic() + LIMIT_SECONDS
    arm()
    with grid_files_loaded():
        for name, probe in probes.items():
            if wanted and not any(ww in name for ww in wanted):
                continue
            progress(name)
            try:
                probe()
            except Exception as exc:
                report(name, None, f"the probe raised: {describe(exc)}")
    faulthandler.cancel_dump_traceback_later()
    print("\nSummary")
    for finding, verdict in RESULTS:
        print(f"  {finding}: {verdict}")


if __name__ == "__main__":
    main()
