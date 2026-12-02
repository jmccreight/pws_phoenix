"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 19
(19_tests_ports_a.md), the port tests, part A.

Three kinds of probe. (a) A change is made to the package IN THIS
PROCESS ONLY (no file is edited) and the named test files are run
with pytest in this process: the finding says they still pass. Each
change has a direct check that it ran, or a second change that must
make a test fail. (b) A run the slice has no test for (the channel
alone; the snow comparison with pywatershed's numpy path over the
whole record and every variable both classes have). (c) Facts read
from the declarations and the answer files.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_19_tests_ports_a.py

A probe can be chosen by a part of its name, for example `19_7`.
`quick` leaves out the wider file list of 19.7.

In every run here a Discretization given a Path loads its file and
closes it (`grid_files_loaded`): as the package is, the open of
`parameters_dis_seg.nc` did not return in the second channel run
(finding 2.10; the stack named it), and a second run of this script
stopped in 19.8 after a test that did not pass (no stack: pytest had
cancelled the limit, see `arm`).

Not probed here: 19.3, 19.9 and the MPI halves of 19.5 and 19.6 (the
MPI script); 19.10 (compared with the coverage reports earlier in
step 0b); 19.5 (its edit of `pptmix` is run by the units test only,
by the same reports); 19.11 (reading).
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
import types

import numpy as np
import pytest
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.hydrology import prms_hydraulic_geometry as geometry_module
from pws_phoenix.hydrology.prms_channel import PRMSChannel
from pws_phoenix.hydrology.prms_groundwater import PRMSGroundwaterNoDprst
from pws_phoenix.hydrology.prms_snow import PRMSSnow
from pws_phoenix.model import Model
from pws_phoenix.prms_translate import seg_inflow_from_segment_flow_init

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HARNESS_DIR = ROOT / "tests"
sys.path.insert(0, str(HARNESS_DIR))
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
DRB = DATA / "drb_2yr"

NINE = (
    "test_prms_groundwater.py",
    "test_prms_canopy.py",
    "test_prms_channel.py",
    "test_prms_hydraulic_geometry.py",
    "test_prms_atmosphere.py",
    "test_prms_atmosphere_transp_frost.py",
    "test_prms_solar_geometry.py",
    "test_prms_snow.py",
    "test_prms_snow_ab_numpy.py",
)
# the other serial files that name the groundwater classes, or build
# a model from a control file, a translation or a yaml
WIDER = (
    "test_hru_block_from_translation.py",
    "test_model_from_translation.py",
    "test_init_replay.py",
    "test_input_spec.py",
    "test_numba_threads.py",
    "test_model_contract_graph.py",
    "test_preprocess.py",
    "test_prms_no_dprst.py",
    "test_prms_no_dprst_parity.py",
    "test_prms_stream_temp_chain.py",
    "test_prms_stream_temp_full_chain.py",
    "test_prms_translate.py",
    "test_prms_translate_ag.py",
    "test_prms_translate_flow_graph.py",
    "test_restart_processes.py",
)
# the names that hold the answer lists of each file of the slice
ANSWER_LISTS = {
    "test_prms_groundwater": ("ANSWER_NAMES",),
    "test_prms_canopy": ("ANSWER_NAMES",),
    "test_prms_channel": ("ANSWER_NAMES",),
    "test_prms_hydraulic_geometry": ("ANSWER_NAMES",),
    "test_prms_atmosphere": ("ANSWER_NAMES",),
    "test_prms_atmosphere_transp_frost": ("ANSWER_NAMES",),
    "test_prms_solar_geometry": ("TABLE_NAMES",),
    "test_prms_snow": ("ANSWER_NAMES", "FRACTION_ANSWER_NAMES"),
}
# rtol = atol, from pywatershed's channel standard down to bit for bit
LADDER = (1.0e-7, 1.0e-10, 1.0e-11, 1.0e-12, 1.0e-13, 1.0e-14, 0.0)
# the whole script: a run that has not ended by then prints the stack
# and exits (a netCDF open that does not return was met in slice 17)
LIMIT_SECONDS = 20 * 60

RESULTS: list[tuple[str, str]] = []
CURRENT = {"test": ""}
DEADLINE = [0.0]


def arm() -> None:
    """Set the limit again. The second run of this script passed
    its limit with no stack printed, after tests that did not pass:
    pytest's faulthandler plugin cancels a pending dump on a test
    exception (`pytest_exception_interact`; from memory of its
    source, not read here)."""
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
            if report.outcome != "passed":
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


def differs(ours: np.ndarray, theirs: np.ndarray) -> np.ndarray:
    """Where two arrays differ; nan on both sides is no difference
    (as in `np.testing.assert_array_equal`)."""
    return ~((ours == theirs) | (np.isnan(ours) & np.isnan(theirs)))


def tightest(ours: np.ndarray, theirs: np.ndarray) -> str:
    """The last tolerance of LADDER (rtol = atol) at which every value
    is close, going down from the first."""
    met = "none of the ladder"
    for tol in LADDER:
        if not np.isclose(ours, theirs, rtol=tol, atol=tol).all():
            break
        met = "bit for bit" if tol == 0.0 else f"{tol:.0e}"
    return met


# ---- facts from the answer files ----------------------------------------


def probe_19_nan():
    """Checklist T: no test of the slice asserts that a compared
    answer is finite. Is every answer the slice reads finite?"""
    import importlib

    notes = []
    total = 0
    for module_name, list_names in ANSWER_LISTS.items():
        module = importlib.import_module(module_name)
        for list_name in list_names:
            for nn in getattr(module, list_name):
                values = xr.load_dataarray(module.GEN_DIR / f"{nn}.nc").values
                total += 1
                missing = int((~np.isfinite(values)).sum())
                if missing:
                    notes.append(f"{module_name} {nn}: {missing} not finite")
    report(
        "checklist T, nan in the answers",
        None,
        f"{total} answer files of the 8 files that read answers; "
        + ("; ".join(notes) if notes else "every value is finite"),
    )
    transp_on = xr.load_dataarray(DRB / "output" / "transp_on.nc")
    last = transp_on.values[-1, :]
    report(
        "19.6 (`transp_on` on the last day of drb_2yr)",
        None,
        f"{str(transp_on['time'].values[-1])[:10]}: {int((last == 1).sum())}"
        f" of {last.shape[0]} HRUs have `transp_on == 1`",
    )


# ---- 19.4: snow ---------------------------------------------------------


def probe_19_4_facts():
    import test_prms_snow_ab_numpy as ab_module

    variables = tuple(PRMSSnow.get_variables())
    restart = set(PRMSSnow.get_restart_variables())
    left_out = [nn for nn in variables if nn not in ab_module.CHECK]
    left_out_restart = [nn for nn in left_out if nn in restart]
    report(
        "19.4 (the counts)",
        (len(variables), len(left_out), len(left_out_restart)) == (36, 22, 14),
        f"PRMSSnow declares {len(variables)} variables; `CHECK` names "
        f"{len(ab_module.CHECK)}; in neither `CHECK` nor a list of "
        f"tests/test_prms_snow.py: {len(left_out)}, of which restart "
        f"variables ({len(left_out_restart)}): {left_out_restart}; the "
        f"others: {[nn for nn in left_out if nn not in restart]}; "
        f"`N_STEPS` = {ab_module.N_STEPS}",
    )


def probe_19_4_whole_record():
    """The A/B test's two runs again (the bodies of its fixtures
    `pyws_states` and `our_states`, in that order), over the whole
    record and with every variable both classes have, then its own
    rule for the HRUs the logged departure can touch."""
    import test_prms_snow_ab_numpy as ab_module
    from pywatershed.base.control import Control
    from pywatershed.hydrology.prms_snow import PRMSSnow as PywsSnow
    from pywatershed.parameters import Parameters, PrmsParameters

    gen = DRB / "output"
    forcings = {
        nn: xr.load_dataarray(gen / f"{nn}.nc").rename({"nhm_id": "nhru"})
        for nn in PRMSSnow.get_inputs()
    }
    n_steps = int(forcings["net_rain"].sizes["time"])

    control = Control.load_prms(DRB / "nhm.control", warn_unused_options=False)
    control.options["verbosity"] = 0
    dis = Parameters.from_netcdf(DRB / "parameters_dis_hru.nc", encoding=False)
    params = PrmsParameters.from_netcdf(DRB / "parameters_PRMSSnow.nc")
    pyws = PywsSnow(
        control=control,
        discretization=dis,
        parameters=params,
        **{key: gen / f"{key}.nc" for key in PywsSnow.get_inputs()},
        calc_method="numpy",
    )
    nhru = params.dims["nhru"]
    ours_names = tuple(PRMSSnow.get_variables())
    names = tuple(
        nn for nn in ours_names if np.shape(getattr(pyws, nn, None)) == (nhru,)
    )
    only_ours = [nn for nn in ours_names if nn not in names]
    pyws_states = {nn: np.zeros((n_steps, nhru)) for nn in names}
    began = time.perf_counter()
    for istep in range(n_steps):
        control.advance()
        pyws.advance()
        pyws.calculate(1.0)
        for nn in names:
            pyws_states[nn][istep, :] = getattr(pyws, nn)
    pyws.finalize()
    progress(
        f"  pywatershed, numpy: {n_steps} steps in "
        f"{time.perf_counter() - began:.0f} s"
    )

    our_params = xr.load_dataset(DRB / "parameters_PRMSSnow.nc")
    soltab = xr.load_dataarray(gen / "soltab_horad_potsw.nc").rename(
        {"doy": "ndoy", "nhm_id": "nhru"}
    )
    our_params = xr.merge(
        [our_params, soltab.to_dataset(name="soltab_horad_potsw")]
    )
    kept_names = tuple(dict.fromkeys(names + ab_module.TRIGGER_NAMES))
    our_states = {nn: np.zeros((n_steps, nhru)) for nn in kept_names}
    with tempfile.TemporaryDirectory() as out_dir:
        model = Model(
            {
                "prms_snow": {
                    "class": PRMSSnow,
                    "discretization": "nhru",
                    "parameters": our_params,
                    **forcings,
                }
            },
            {
                "output_var_names": ["pkwater_equiv"],
                "output_serial_zarr": pl.Path(out_dir) / "ab.zarr",
                "time_chunk_size": 61,
            },
            discretizations={
                "nhru": Discretization(
                    ["nhru"],
                    parameters=xr.load_dataset(DRB / "parameters_dis_hru.nc"),
                )
            },
        )
        proc = model.model_dict["prms_snow"]
        orig_calculate = proc.calculate

        def capturing(dt, clock):
            orig_calculate(dt, clock)
            for nn in kept_names:
                our_states[nn][clock.current_index, :] = proc[nn].values

        proc.calculate = capturing
        began = time.perf_counter()
        with model:
            model.run(np.float64(1.0), np.int32(n_steps))
        progress(
            f"  ours: {n_steps} steps in {time.perf_counter() - began:.0f} s"
        )

    # the test's rule, its lines 198-205
    pk_def_prev = np.zeros_like(our_states["pk_def"])
    pk_def_prev[1:] = our_states["pk_def"][:-1]
    trigger = (
        (our_states["freeh2o_prev"] > 0.0)
        & (pk_def_prev > 0.0)
        & (our_states["net_rain"] > 0.0)
    )
    window = ab_module.N_STEPS
    affected_window = trigger[:window].any(axis=0)
    affected = trigger.any(axis=0)
    restart = set(PRMSSnow.get_restart_variables())

    def unequal(nn: str, stop: int, keep: np.ndarray) -> np.ndarray:
        return differs(
            our_states[nn][:stop][:, keep], pyws_states[nn][:stop][:, keep]
        )

    in_window = [
        nn for nn in names if unequal(nn, window, ~affected_window).any()
    ]
    equal_whole, differ_whole = [], []
    for nn in names:
        bad = unequal(nn, n_steps, ~affected)
        if not bad.any():
            equal_whole.append(nn)
            continue
        first_day = int(np.nonzero(bad.any(axis=1))[0][0])
        gap = np.abs(
            our_states[nn][:, ~affected] - pyws_states[nn][:, ~affected]
        )
        differ_whole.append(
            f"{nn} ({'in `CHECK`' if nn in ab_module.CHECK else 'not in `CHECK`'}"
            f"{', restart' if nn in restart else ''}): "
            f"{int(bad.any(axis=0).sum())} HRUs, first on day {first_day}, "
            f"largest difference {np.nanmax(gap):.3g}"
        )
    report(
        "19.4 (the first 120 days, every variable both classes have)",
        None,
        f"{len(names)} of our {len(ours_names)} variables are `(nhru,)` "
        f"attributes of pywatershed's PRMSSnow (not there: {only_ours}); "
        f"HRUs the rule excuses in the first {window} days: "
        f"{int(affected_window.sum())}; on the other HRUs, variables that "
        f"are NOT bit for bit: {in_window or 'none'}",
    )
    report(
        f"19.4 (all {n_steps} days)",
        None,
        f"HRUs the rule excuses over {n_steps} days: {int(affected.sum())} "
        f"(`MAX_AFFECTED_HRUS` = {ab_module.MAX_AFFECTED_HRUS}); on the "
        f"other {int((~affected).sum())} HRUs {len(equal_whole)} "
        f"variables are bit for bit on every day: {equal_whole}; not bit "
        f"for bit ({len(differ_whole)}): {differ_whole or 'none'}. A "
        "difference in a variable outside `CHECK` can be one of meaning "
        "(when the two classes set it), not of arithmetic.",
    )


# ---- 19.7: the cold-start default of groundwater ------------------------


@contextlib.contextmanager
def groundwater_default(value: float, seen: dict):
    """`init_state` of the groundwater classes leaves `value` in
    `gwres_stor` (PRMSGroundwater inherits the method), and every
    Model that holds one is noted: was `gwres_stor` supplied or
    restarted, and does it still hold `value` after the build?"""
    original = PRMSGroundwaterNoDprst.init_state
    model_init = Model.__init__

    def init_state(self, time):
        original(self, time)
        self._refs["gwres_stor"][:] = value
        seen["calls"] += 1

    def init(self, process_dict, control, *args, **kwargs):
        model_init(self, process_dict, control, *args, **kwargs)
        for key, proc in self.model_dict.items():
            if not isinstance(proc, PRMSGroundwaterNoDprst):
                continue
            given = "gwres_stor" in process_dict[key] or bool(
                control.get("restart_read")
            )
            still = bool(np.all(proc["gwres_stor"].values == value))
            seen["models"].append((CURRENT["test"], given, still))

    with (
        replaced(PRMSGroundwaterNoDprst, "init_state", init_state),
        replaced(Model, "__init__", init),
    ):
        yield


def models_note(seen: dict) -> tuple[str, list[str]]:
    models = seen["models"]
    on_default = sorted(
        {test for test, given, still in models if still or not given}
    )
    return (
        f"the changed `init_state` ran {seen['calls']} times; "
        f"{len(models)} models hold a groundwater process, "
        f"{sum(given for _, given, _ in models)} of them with "
        f"`gwres_stor` supplied or restarted and "
        f"{sum(still for _, _, still in models)} with the changed "
        "default still in it after the build",
        on_default,
    )


def probe_19_7_default():
    seen = {"calls": 0, "models": []}
    with groundwater_default(0.0, seen):
        tally = run(*NINE, label="the nine files, default 0.0")
    note, on_default = models_note(seen)
    report(
        "19.7",
        all_passed(tally) and seen["calls"] > 0 and not on_default,
        f"`gwres_stor` default 0.0 in place of 2.0, the nine serial files "
        f"of the slice: {outcome_text(tally)}; {note}",
    )
    if "quick" in sys.argv[1:]:
        return
    seen = {"calls": 0, "models": []}
    with groundwater_default(0.0, seen):
        tally = run(*WIDER, label="the wider list, default 0.0")
    note, on_default = models_note(seen)
    text = (
        f"{len(WIDER)} more serial files (those that name a groundwater "
        "class or build a model from a control file, a translation or a "
        f"yaml): {outcome_text(tally)}; {note}; tests that built a model "
        f"on the default: {on_default or 'none'}"
    )
    if not all_passed(tally):
        files = sorted({nn.split("::")[0] for nn in tally.not_passed})
        again = run(*files, label="the files not passed, unchanged")
        text += f"; the same files unchanged: {outcome_text(again)}"
    report("19.7 (the wider list)", None, text)


# ---- 19.8: hydraulic geometry -------------------------------------------


def probe_19_8_full():
    import test_prms_hydraulic_geometry as geometry_tests

    full = geometry_module.PRMSHydraulicGeometryFull
    width_only = geometry_module.PRMSHydraulicGeometryWidthOnly
    file_name = DRB / "parameters_PRMSHydraulicGeometryWidthOnly.nc"
    full_file = DRB / "parameters_PRMSHydraulicGeometryFull.nc"
    notes = []
    if full_file.exists():
        in_file = xr.load_dataset(full_file)
        held = [
            f"`{nn}` {np.unique(in_file[nn].values).tolist()[:4]}"
            for nn in ("depth_alpha", "depth_m")
            if nn in in_file
        ]
        notes.append(
            f"{full_file.name} (read by no test) holds "
            + (", ".join(held) or "neither `depth_alpha` nor `depth_m`")
        )

    def other_values() -> xr.Dataset:
        parameters = xr.load_dataset(file_name)
        nseg = parameters.sizes["nsegment"]
        parameters["depth_alpha"] = (("nsegment",), np.full(nseg, 0.5))
        parameters["depth_m"] = (("nsegment",), np.full(nseg, 0.2))
        return parameters

    def one_run(proc_class, parameters) -> tuple[dict | None, str]:
        with tempfile.TemporaryDirectory() as out_dir:
            try:
                output = geometry_tests._run_one(
                    proc_class, parameters, pl.Path(out_dir)
                )
            except Exception as exc:
                return None, describe(exc)
        return {nn: output[nn].values for nn in output.data_vars}, "no error"

    # the finding's example: Full without its override
    with replaced(full, "_set_depth_params", width_only._set_depth_params):
        tally = run(
            "test_prms_hydraulic_geometry.py",
            label="Full without its `_set_depth_params`",
        )
        overridden, error = one_run(full, other_values())
    defaults, _ = one_run(width_only, xr.load_dataset(file_name))
    supplied, supplied_error = one_run(full, other_values())
    if overridden is None:
        notes.append(
            "Full without its override, given 0.5 and 0.2: the build "
            f"raises ({error})"
        )
    else:
        notes.append(
            "Full without its override, given 0.5 and 0.2: no raise, "
            "`seg_flow_depth` equal to WidthOnly's: "
            f"{np.array_equal(overridden['seg_flow_depth'], defaults['seg_flow_depth'])}"
        )
    report(
        "19.8 (the override removed)",
        all_passed(tally),
        f"tests/test_prms_hydraulic_geometry.py: {outcome_text(tally)}; "
        + "; ".join(notes),
    )
    # the run the finding asks for: other values, the power law by hand
    if supplied is None:
        report("19.8 (other values)", None, f"raised: {supplied_error}")
        return
    seg_outflow = xr.load_dataarray(
        geometry_tests.GEN_DIR / "seg_outflow.nc"
    ).values
    flow_cms = seg_outflow * geometry_module._CFS_TO_CMS
    by_hand = np.where(flow_cms > 0.0, 0.5 * flow_cms**0.2, 0.0)
    report(
        "19.8 (other values)",
        None,
        "Full as it is, given `depth_alpha` 0.5 and `depth_m` 0.2: "
        "`seg_flow_depth` against `0.5 * flow_cms ** 0.2` by numpy, "
        f"closest tolerance met: {tightest(supplied['seg_flow_depth'], by_hand)}; it "
        "differs from WidthOnly's on "
        f"{float(differs(supplied['seg_flow_depth'], defaults['seg_flow_depth']).mean()):.1%}"
        " of the segment-days",
    )


# ---- 19.1 and 19.2: the channel -----------------------------------------


def drb_segments() -> tuple[np.ndarray, np.ndarray]:
    """drb_2yr's 0-based `tosegment` and the package's order."""
    dis_seg = xr.load_dataset(DRB / "parameters_dis_seg.nc")
    order = Discretization(["nsegment"], parameters=dis_seg).topological_order(
        "tosegment"
    )
    return (dis_seg["tosegment"].values - 1).astype("int64"), order.copy()


def is_valid(order: np.ndarray, to_seg0: np.ndarray) -> bool:
    n_seg = to_seg0.shape[0]
    if not np.array_equal(np.sort(order), np.arange(n_seg)):
        return False
    position = np.empty(n_seg, dtype=np.int64)
    position[order] = np.arange(n_seg)
    below = to_seg0 >= 0
    return bool(np.all(position[below] < position[to_seg0[below]]))


def order_by_distance(to_seg0: np.ndarray) -> np.ndarray:
    """Another valid order: the segments farthest from an outlet
    first (a segment is one step farther than the one below it)."""
    n_seg = to_seg0.shape[0]
    distance = np.zeros(n_seg, dtype=np.int64)
    for iseg in range(n_seg):
        jseg = iseg
        while to_seg0[jseg] >= 0:
            jseg = to_seg0[jseg]
            distance[iseg] += 1
    return np.argsort(-distance, kind="stable").astype("int64")


def order_test_passes(order: np.ndarray, to_seg0: np.ndarray) -> bool:
    """`test_segment_order_is_dis_derived` itself, on an order."""
    import test_prms_channel as channel_tests

    held = order.copy()
    held.flags.writeable = False
    proc = {
        "segment_order": types.SimpleNamespace(values=held),
        "tosegment0": types.SimpleNamespace(values=to_seg0),
    }
    model = types.SimpleNamespace(model_dict={"prms_channel": proc})
    instance = channel_tests.TestPRMSChannelSubmodel()
    try:
        instance.test_segment_order_is_dis_derived({"model": model})
    except AssertionError:
        return False
    return True


def repeated_order(
    to_seg0: np.ndarray, order: np.ndarray
) -> tuple[np.ndarray, int, int] | None:
    """An order that names one headwater segment twice and leaves
    another out, and that the test passes when the array from
    `np.empty_like` happens to hold zeros."""
    has_upstream = np.zeros(to_seg0.shape[0], dtype=bool)
    has_upstream[to_seg0[to_seg0 >= 0]] = True
    headwaters = np.nonzero(~has_upstream & (to_seg0 >= 0))[0]
    for left_out in headwaters:
        for twice in headwaters:
            if twice == left_out:
                continue
            bad = order.copy()
            bad[np.nonzero(order == left_out)[0][0]] = twice
            with replaced(np, "empty_like", np.zeros_like):
                passes = order_test_passes(bad, to_seg0)
            if passes:
                return bad, int(left_out), int(twice)
    return None


def probe_19_2_permutation():
    to_seg0, order = drb_segments()
    found = repeated_order(to_seg0, order)
    if found is None:
        report("19.2", False, "no such order was found among the headwaters")
        return
    bad, left_out, twice = found
    passes = sum(order_test_passes(bad, to_seg0) for _ in range(200))
    report(
        "19.2",
        True,
        f"an order of drb_2yr's {order.shape[0]} segments with segment "
        f"{twice} twice and segment {left_out} left out (not a "
        f"permutation: {not is_valid(bad, to_seg0)}): "
        "`test_segment_order_is_dis_derived` passes when the array from "
        "`np.empty_like` holds zeros, and in "
        f"{passes} of 200 calls with `np.empty_like` as it is; the "
        f"package's own order passes: {order_test_passes(order, to_seg0)}",
    )


def channel_run(order: np.ndarray | None, label: str) -> tuple[Tally, dict]:
    """tests/test_prms_channel.py, `snow_disk` mode, with the order
    the grid computes replaced by `order` (None: as it is). Returns
    the outcomes and what the run wrote."""

    def given(self, to_index="tosegment", one_based=True):
        return order.copy()

    tally = Tally(keep=("model_run",))
    extra = ("-k", "snow_disk")
    if order is None:
        run("test_prms_channel.py", tally=tally, label=label, extra=extra)
    else:
        with replaced(Discretization, "topological_order", given):
            run("test_prms_channel.py", tally=tally, label=label, extra=extra)
    written = {}
    for held in tally.funcargs.values():
        model_run = held["model_run"]
        proc = model_run["model"].model_dict["prms_channel"]
        written["segment_order"] = proc["segment_order"].values.copy()
        with xr.open_zarr(
            model_run["control"]["output_serial_zarr"], consolidated=False
        ) as ds:
            for nn in ds.data_vars:
                written[str(nn)] = ds[nn].values
        break
    tally.funcargs.clear()
    return tally, written


def probe_19_1_order():
    import test_prms_channel as channel_tests

    to_seg0, order = drb_segments()
    other = order_by_distance(to_seg0)
    answers = {
        nn: xr.load_dataarray(channel_tests.GEN_DIR / f"{nn}.nc").values
        for nn in channel_tests.ANSWER_NAMES
    }
    as_is_tally, as_is = channel_run(None, "`snow_disk`, the order as it is")
    report(
        "19.1 (what the chain meets)",
        None,
        f"`snow_disk` mode as it is: {outcome_text(as_is_tally)}; closest "
        "tolerance (rtol = atol) at which every segment-day agrees with "
        "pywatershed's answers: "
        + ", ".join(
            f"`{nn}` {tightest(as_is[nn], answers[nn])}"
            for nn in channel_tests.ANSWER_NAMES
        ),
    )
    other_tally, with_other = channel_run(other, "`snow_disk`, another order")
    took = np.array_equal(with_other.get("segment_order"), other)
    changed = {
        nn: (
            f"{float(differs(with_other[nn], as_is[nn]).mean()):.2%} of "
            "segment-days, largest "
            f"{float(np.nanmax(np.abs(with_other[nn] - as_is[nn]))):.3g}"
        )
        for nn in channel_tests.ANSWER_NAMES
        if differs(with_other[nn], as_is[nn]).any()
    }
    report(
        "19.1 (another valid order, the answer to 16.16)",
        all_passed(other_tally) and took and is_valid(other, to_seg0),
        f"an order by distance from the outlet (valid: "
        f"{is_valid(other, to_seg0)}; "
        f"{int((other != order).sum())} of {order.shape[0]} positions "
        f"differ from the package's; the model's `segment_order` is it: "
        f"{took}): {outcome_text(other_tally)}; outputs that differ from "
        f"the run as it is: {changed or 'none, all six are bit for bit'}",
    )
    found = repeated_order(to_seg0, order)
    if found is None:
        return
    bad_tally, _ = channel_run(found[0], "`snow_disk`, a repeated segment")
    report(
        "19.2 (the suite still sees an order that is not a permutation)",
        not all_passed(bad_tally),
        f"the order of 19.2 given to the model: {outcome_text(bad_tally)}",
    )


def probe_19_1_alone():
    """PRMSChannel as the one process of a Model, fed pywatershed's
    three lateral volumes summed onto the segments in HRU order."""
    import test_prms_channel as channel_tests

    gen = channel_tests.GEN_DIR
    channel_parameters = xr.load_dataset(DRB / "parameters_PRMSChannel.nc")
    dis_seg = xr.load_dataset(DRB / "parameters_dis_seg.nc")
    hru_segment = channel_parameters["hru_segment"].values
    n_seg = channel_parameters.sizes["nsegment"]
    inside = hru_segment > 0
    forcings = {}
    for source in ("sroff_vol", "ssres_flow_vol", "gwres_flow_vol"):
        on_hru = xr.load_dataarray(gen / f"{source}.nc").transpose("time", ...)
        summed = np.zeros((on_hru.sizes["time"], n_seg))
        for tt in range(summed.shape[0]):
            np.add.at(
                summed[tt], hru_segment[inside] - 1, on_hru.values[tt, inside]
            )
        forcings[f"seg_{source}"] = xr.DataArray(
            summed,
            dims=("time", "nsegment"),
            coords={"time": on_hru["time"].values},
        )
    process_dict = {
        "prms_channel": {
            "class": PRMSChannel,
            "discretization": "nsegment",
            "parameters": channel_parameters,
            "seg_inflow": seg_inflow_from_segment_flow_init(
                channel_parameters["segment_flow_init"], dis_seg["tosegment"]
            ),
            **forcings,
        },
    }
    discretizations = {
        "nsegment": Discretization(
            ["nsegment"],
            parameters=dis_seg,
            topo_order={"segment_order": "tosegment"},
        ),
    }
    with tempfile.TemporaryDirectory() as out_dir:
        control = {
            "output_var_names": list(channel_tests.ANSWER_NAMES),
            "output_serial_zarr": pl.Path(out_dir) / "alone.zarr",
            "time_chunk_size": 61,
        }
        with Model(
            process_dict, control, discretizations=discretizations
        ) as model:
            model.run(channel_tests.S_PER_TIME, np.int32(model.ntime))
        output = xr.load_dataset(
            control["output_serial_zarr"], engine="zarr", consolidated=False
        )
    notes = []
    for nn in channel_tests.ANSWER_NAMES:
        answer = xr.load_dataarray(gen / f"{nn}.nc").values
        notes.append(f"`{nn}` {tightest(output[nn].values, answer)}")
    report(
        "19.1 (the channel alone)",
        None,
        "PRMSChannel alone, fed pywatershed's `sroff_vol`, "
        "`ssres_flow_vol` and `gwres_flow_vol`; closest tolerance (rtol "
        "= atol) at which every segment-day agrees with pywatershed's "
        "answers: " + ", ".join(notes),
    )


def main() -> None:
    wanted = [ww for ww in sys.argv[1:] if ww != "quick"]
    probes = {
        "probe_19_nan": probe_19_nan,
        "probe_19_4_facts": probe_19_4_facts,
        "probe_19_2_permutation": probe_19_2_permutation,
        "probe_19_1_alone": probe_19_1_alone,
        "probe_19_1_order": probe_19_1_order,
        "probe_19_8_full": probe_19_8_full,
        "probe_19_7_default": probe_19_7_default,
        "probe_19_4_whole_record": probe_19_4_whole_record,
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
