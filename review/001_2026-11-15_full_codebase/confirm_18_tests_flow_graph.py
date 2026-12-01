"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 18
(18_tests_flow_graph.md), the FlowGraph tests.

Two kinds of probe. (a) A change is made to the package IN THIS
PROCESS ONLY (no file is edited) and the named test files are run
with pytest in this process: the finding says they still pass. A
changed kernel is a new `numba.njit` function compiled from the
module's own source with one passage replaced, set on the node type
(or on the module) before a graph class is composed. Each technique
has a control that MUST fail or a direct check that the change ran.
(b) Facts read from the test data or from what the unchanged tests
build.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_18_tests_flow_graph.py

A probe can be chosen by a part of its name, for example `18_3`.

Not probed here: 18.6 (the MPI script); 18.7 (compared with the
coverage report earlier in step 0b); 18.8, 18.9 items 1 to 5, 7, 8 and
the items of 18.5 other than the first (reading). Left for the fix
phase: pywatershed's hourly node driven at 24 substeps (18.2).
"""

import collections
import contextlib
import faulthandler
import inspect
import io
import os
import pathlib as pl
import sys
import textwrap
import time

import numpy as np
import pytest
from pytest import hookimpl
import xarray as xr
from pws_phoenix import flow_graph as flow_graph_module
from pws_phoenix.hydrology import obsin_flow_node as obsin_module
from pws_phoenix.hydrology import starfit_daily_flow_node as daily_module
from pws_phoenix.hydrology import starfit_source_sink_flow_node as ss_module
from pws_phoenix.model import Model
from pws_phoenix.process import _resolved_fields

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HARNESS_DIR = ROOT / "tests"
sys.path.insert(0, str(HARNESS_DIR))
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))

SIX = (
    "test_flow_graph.py",
    "test_flow_graph_build.py",
    "test_obsin_source_sink_nodes.py",
    "test_starfit_flow_node.py",
    "test_starfit_daily_parity.py",
    "test_mixed_channel_starfit.py",
)
# the whole script: a run that has not ended by then prints the stack
# and exits (a netCDF open that does not return was met in slice 17)
LIMIT_SECONDS = 40 * 60

RESULTS: list[tuple[str, str]] = []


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


def recompiled(module, name: str, old: str | None, new: str | None, **extra):
    """The function `module.name` built again from its source, with
    the one passage `old` replaced by `new` (None: the source as it
    is), in a copy of the module's globals plus `extra`. For an njit
    function the source includes its decorator, so the result is a new
    Dispatcher."""
    func = getattr(module, name)
    source = textwrap.dedent(inspect.getsource(getattr(func, "py_func", func)))
    if old is not None:
        if source.count(old) != 1:
            raise RuntimeError(
                f"{name}: the passage to replace is there "
                f"{source.count(old)} times, not once"
            )
        source = source.replace(old, new)
    namespace = dict(vars(module))
    namespace.update(extra)
    exec(compile(source, f"<{name}, changed by the probe>", "exec"), namespace)
    return namespace[name]


class Tally:
    """Counts outcomes; keeps the named fixture values per test, every
    Model that holds a FlowGraph, and the writeable flags of the
    shared domain data when its fixture is made."""

    def __init__(self, keep: tuple[str, ...] = ()) -> None:
        self.keep = keep
        self.outcomes: collections.Counter = collections.Counter()
        self.not_passed: list[str] = []
        self.funcargs: dict[str, dict] = {}
        self.domain_factory = None
        self.flags_at_first: dict[str, bool] = {}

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

    @hookimpl(hookwrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        outcome = yield
        if fixturedef.argname == "pyws_domain" and outcome.excinfo is None:
            self.domain_factory = outcome.get_result()
            self.flags_at_first = domain_flags(self.domain_factory)


def domain_flags(factory) -> dict[str, bool]:
    """The writeable flag of each array of the cached drb_2yr data."""
    data = factory("drb_2yr")
    flags = {}
    for key, value in data.items():
        if isinstance(value, xr.Dataset):
            for nn in value.variables:
                flags[f"{key}.{nn}"] = value[nn].values.flags.writeable
        elif isinstance(value, xr.DataArray):
            flags[key] = value.values.flags.writeable
        elif isinstance(value, np.ndarray):
            flags[key] = value.flags.writeable
    return flags


def run(*names: str, tally: Tally | None = None, label: str = "") -> Tally:
    """pytest in this process, so a change made here is what it runs."""
    tally = tally or Tally()
    began = time.perf_counter()
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        pytest.main(
            [
                *(str(HARNESS_DIR / nn) for nn in names),
                "-q",
                "--capture=no",
                "--rootdir",
                str(ROOT),
                "-p",
                "no:cacheprovider",
            ],
            plugins=[tally],
        )
    progress(
        f"  {label or ', '.join(names)}: {counts(tally)} in "
        f"{time.perf_counter() - began:.0f} s"
    )
    return tally


def counts(tally: Tally) -> str:
    return ", ".join(f"{vv} {kk}" for kk, vv in sorted(tally.outcomes.items()))


def outcome_text(tally: Tally) -> str:
    return counts(tally) + (
        f"; not passed: {tally.not_passed}" if tally.not_passed else ""
    )


def all_passed(tally: Tally) -> bool:
    return set(tally.outcomes) == {"passed"}


# ---- the unchanged tests, with more written and more kept ---------------

GRAPH_MODELS: list[Model] = []


@contextlib.contextmanager
def models_kept(more_output: bool):
    """Every Model that holds a FlowGraph is kept in GRAPH_MODELS.
    `more_output`: a STARFIT graph of tests/test_starfit_flow_node.py
    also writes every float64 variable it has (the test asks for
    three), into the store the test names."""
    original = Model.__init__

    def init(self, process_dict, control, *args, **kwargs):
        graphs = [
            entry["class"]
            for entry in process_dict.values()
            if isinstance(entry.get("class"), type)
            and issubclass(entry["class"], flow_graph_module.FlowGraphBase)
        ]
        if more_output and any(
            cls.__name__.endswith(("cmsGraph", "cfsGraph")) for cls in graphs
        ):
            fields = _resolved_fields(graphs[0])
            names = list(control["output_var_names"])
            names += [
                nn
                for nn in graphs[0].get_var_names(include_budget=True)
                if nn not in names and fields[nn].dtype is np.float64
            ]
            control = {**control, "output_var_names": names}
        original(self, process_dict, control, *args, **kwargs)
        if graphs:
            GRAPH_MODELS.append(self)

    with replaced(Model, "__init__", init):
        yield


BASELINE: dict = {}


def baseline() -> dict:
    """The six files as they are, run once: the fixture values and
    the STARFIT stores are what the fact probes read."""
    if BASELINE:
        return BASELINE
    tally = Tally(keep=("graph_run", "pyws_results", "phoenix_run"))
    GRAPH_MODELS.clear()
    with models_kept(more_output=True):
        run(*SIX, tally=tally, label="the six files, unchanged")
    stores = {}
    for test_id, held in tally.funcargs.items():
        if "test_starfit_flow_node.py" not in test_id:
            continue
        scenario = test_id.rsplit("[", 1)[1].rstrip("]")
        if scenario in stores:
            continue
        graph_run = held["graph_run"]
        with xr.open_zarr(
            graph_run["control"]["output_serial_zarr"], consolidated=False
        ) as ds:
            stores[scenario] = {
                "values": {str(nn): ds[nn].values for nn in ds.data_vars},
                "graph_run": graph_run,
            }
    BASELINE.update(tally=tally, stores=stores)
    report(
        "the six files, unchanged",
        None,
        f"{outcome_text(tally)}; STARFIT scenarios kept: {sorted(stores)}",
    )
    return BASELINE


# ---- 18.1: the storage diversion ----------------------------------------


def probe_18_1_facts():
    stores = baseline()["stores"]
    notes = []
    for units in ("cms", "cfs"):
        plain = stores[f"starfit-{units}"]["values"]
        with_ss = stores[f"starfit_source_sink-{units}"]["values"]
        differ = {
            nn: float(np.nanmax(np.abs(with_ss[nn] - plain[nn])))
            for nn in sorted(set(plain) & set(with_ss))
            if not np.array_equal(with_ss[nn], plain[nn], equal_nan=True)
        }
        proc = stores[f"starfit_source_sink-{units}"]["graph_run"][
            "model"
        ].model_dict["flow_graph"]
        at_min = proc["lake_storage_old_sub"].values == 0.0
        storage = with_ss["lake_storage"]
        applied = with_ss.get("lake_sink_source")
        notes.append(
            f"{units}: of the {len(set(plain) & set(with_ss))} variables "
            f"both graphs write, on all {storage.shape[0]} days, the "
            f"largest |source/sink run - plain run| is "
            f"{differ or 'zero in every one'}; `at_min.sum()` in "
            f"test_applied_diversion (the last day) = {int(at_min.sum())} "
            f"of {at_min.size}; reservoir-days with lake_storage == 0: "
            f"{int(np.count_nonzero(storage == 0.0))} of {storage.size}, "
            f"in {int(np.count_nonzero((storage == 0.0).any(axis=0)))} "
            f"reservoir(s); smallest nonzero storage "
            f"{float(np.min(storage[storage > 0.0])):.6g}"
            + (
                ""
                if applied is None
                else "; lake_sink_source over all days takes the values "
                f"{np.unique(applied).tolist()[:6]}"
            )
        )
    report("18.1 facts", None, " | ".join(notes))


SINK_AS_WRITTEN = """        else:
            storage += source_sink_vol
"""
SINK_SIGN_CHANGED = """        else:
            storage -= source_sink_vol
"""
SINK_LOUD = """        else:
            storage += source_sink_vol - 1.0
"""


def with_changed_sink(new: str) -> Tally:
    calculations = recompiled(
        ss_module, "_source_sink_calculations", SINK_AS_WRITTEN, new
    )
    substep = recompiled(
        ss_module,
        "_substep",
        None,
        None,
        _source_sink_calculations=calculations,
    )
    node = ss_module.StarfitSourceSinkFlowNode
    with replaced(node, "substep", substep):
        return run(
            "test_starfit_flow_node.py",
            label=f"18.1, the sink line as `{new.strip().splitlines()[-1]}`",
        )


def probe_18_1_sign():
    control = with_changed_sink(SINK_LOUD)
    changed = with_changed_sink(SINK_SIGN_CHANGED)
    report(
        "18.1 sign",
        all_passed(changed) and not all_passed(control),
        "tests/test_starfit_flow_node.py with the applied sink "
        "SUBTRACTED from storage (`storage -= source_sink_vol` in the "
        f"last branch): {outcome_text(changed)}. Control, the same "
        "line with 1 MCM taken off each substep, must not pass: "
        f"{outcome_text(control)}",
    )


# ---- 18.3: the obsin latch ----------------------------------------------

LATCH_AS_WRITTEN = "    if state.node_outflow_substep[inode] >= 0.0:\n"
LATCH_GONE = "    if state.node_obs_flow[inode] >= 0.0:\n"
PASS_AS_WRITTEN = "        state.node_outflow_substep[inode] = inflow\n"
PASS_LOUD = "        state.node_outflow_substep[inode] = inflow + 1.0\n"


def probe_18_3_latch():
    files = ("test_obsin_source_sink_nodes.py", "test_flow_graph.py")
    node = obsin_module.ObsInFlowNode
    loud = recompiled(obsin_module, "_substep", PASS_AS_WRITTEN, PASS_LOUD)
    with replaced(node, "substep", loud):
        control = run(*files, label="18.3 control, pass-through plus 1")
    no_latch = recompiled(
        obsin_module, "_substep", LATCH_AS_WRITTEN, LATCH_GONE
    )
    with replaced(node, "substep", no_latch):
        changed = run(*files, label="18.3, no latch")
    report(
        "18.3 latch",
        all_passed(changed) and not all_passed(control),
        f"{' and '.join(files)} with the latch gone (a negative "
        "observation passes EACH substep's inflow through: the test is "
        "on `node_obs_flow`, not on the outflow the first substep "
        f"set): {outcome_text(changed)}. Control, the passed-through "
        "inflow plus 1, must not pass: "
        f"{outcome_text(control)}",
    )


# ---- 18.4 item 2: the outlet mask of `outflows` -------------------------

MASK_AS_WRITTEN = """            if to_graph_index[jj] < 0:
                state.outflows[jj] = state.node_outflows[jj]
"""
MASK_INVERTED = """            if to_graph_index[jj] >= 0:
                state.outflows[jj] = state.node_outflows[jj]
"""


def probe_18_4_mask():
    builder = recompiled(
        flow_graph_module,
        "_build_graph_kernel",
        MASK_AS_WRITTEN,
        MASK_INVERTED,
    )
    GRAPH_MODELS.clear()
    with (
        replaced(flow_graph_module, "_build_graph_kernel", builder),
        models_kept(more_output=False),
    ):
        changed = run(*SIX, label="18.4, the outlet mask inverted")
    ran = inverted = 0
    for model in GRAPH_MODELS:
        for proc in model.model_dict.values():
            if "outflows" not in type(proc).get_var_names():
                continue
            node_outflows = proc["node_outflows"].values
            if not np.any(node_outflows != 0.0):
                continue
            ran += 1
            outlet = proc["to_graph_index"].values < 0
            outflows = proc["outflows"].values
            if np.all(outflows[outlet] == 0.0) and np.array_equal(
                outflows[~outlet], node_outflows[~outlet]
            ):
                inverted += 1
    GRAPH_MODELS.clear()
    scan = [
        f"{path.name}:{number}"
        for path in sorted(HARNESS_DIR.glob("*.py"))
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if '"outflows"' in line or "'outflows'" in line
    ]
    report(
        "18.4 mask",
        all_passed(changed) and ran > 0 and inverted == ran,
        "the six files with `outflows` filled at every node that is NOT "
        f"an outlet and zero at the outlets: {outcome_text(changed)}. "
        f"Direct check that the change ran: of {ran} graph models that "
        f"were run, {inverted} end with `outflows` zero at every outlet "
        "and equal to `node_outflows` elsewhere. Lines of tests/ that "
        f"name the variable in quotes: {scan or 'none'}",
    )


# ---- 18.2: the daily type's unit factors in a cfs graph -----------------


def probe_18_2_factors():
    original = daily_module.initialize_starfit_type
    seen = []

    def as_if_cms(dataset, n_substeps, io_in_cfs, type_name, **kwargs):
        seen.append(bool(io_in_cfs))
        return original(dataset, n_substeps, False, type_name, **kwargs)

    with replaced(daily_module, "initialize_starfit_type", as_if_cms):
        changed = run(*SIX, label="18.2, the daily type's factors 1.0")
    report(
        "18.2 factors",
        all_passed(changed) and any(seen),
        "the six files with the DAILY type's `io_to_cms` and "
        "`cms_to_io` left at 1.0 in a cfs graph (its init told the "
        f"graph is in cms): {outcome_text(changed)}. The daily type "
        f"was initialized {len(seen)} time(s), {sum(seen)} of them in a "
        "cfs graph",
    )


# ---- 18.4 item 4 (and 6.5): the cfs run against the cms run -------------


def probe_18_4_units():
    from pws_phoenix.hydrology.starfit_flow_node import cms_to_cfs

    stores = baseline()["stores"]
    factors = {
        "1": 1.0,
        "cms_to_cfs": cms_to_cfs,
        "cms_to_cfs squared": cms_to_cfs**2,
        "1 / cms_to_cfs": 1.0 / cms_to_cfs,
    }
    notes = []
    for kind in ("starfit", "starfit_source_sink"):
        cms = stores[f"{kind}-cms"]
        cfs = stores[f"{kind}-cfs"]
        units = {}
        for key, held in (("cms", cms), ("cfs", cfs)):
            proc = held["graph_run"]["model"].model_dict["flow_graph"]
            units[key] = {
                nn: mm.units for nn, mm in _resolved_fields(type(proc)).items()
            }
        agree, differ = [], []
        for nn in sorted(set(cms["values"]) & set(cfs["values"])):
            if "_mass_" in nn:
                continue
            in_cms = cms["values"][nn]
            in_cfs = cfs["values"][nn]
            both = np.isfinite(in_cms) & np.isfinite(in_cfs)
            if not both.any() or not np.any(in_cms[both] != 0.0):
                agree.append(f"{nn} (zero or nan in the cms run)")
                continue
            share = {
                label: float(
                    np.mean(
                        np.isclose(
                            in_cfs[both],
                            in_cms[both] * factor,
                            rtol=1.0e-6,
                            atol=0.0,
                        )
                    )
                )
                for label, factor in factors.items()
            }
            best = max(share, key=lambda label: share[label])
            same_units = units["cms"].get(nn) == units["cfs"].get(nn)
            expected = "1" if same_units else "cms_to_cfs"
            text = (
                f"{nn}: declared {units['cms'].get(nn)} / "
                f"{units['cfs'].get(nn)}, so expected the cms values times "
                f"{expected}; the cfs values are the cms values times "
                f"{best} on {share[best]:.4f} of the node-days (times "
                f"{expected} on {share[expected]:.4f})"
            )
            (agree if best == expected else differ).append(text)
        notes.append(
            f"{kind}, every day of {len(agree) + len(differ)} variables "
            f"(budget terms left out): {len(agree)} as declared; "
            f"NOT as declared ({len(differ)}): {differ or 'none'}"
        )
    report("18.4 units", None, " | ".join(notes))


# ---- the checklist's nan item; 18.2, what the 15 reservoirs do ----------


def probe_18_nan():
    held = baseline()["tally"].funcargs
    module = sys.modules["test_starfit_flow_node"]
    with xr.load_dataset(module.ANSWER_FILE) as ds:
        answers = ds.isel(grand_id=module.STARFIT_INDS_TEST).load()
    reference = {
        nn: int(np.count_nonzero(~np.isfinite(answers[f"{nn}_mean"].values)))
        for nn in module.OUTPUT_VARS
    }
    parity = next(
        (vv for kk, vv in held.items() if "test_daily_series_match" in kk),
        None,
    )
    if parity is None:
        report("18 nan", None, f"reference means, not finite: {reference}")
        return
    pyws = parity["pyws_results"]
    ours = parity["phoenix_run"]
    not_finite = {
        nn: (
            int(np.count_nonzero(~np.isfinite(arr))),
            int(np.count_nonzero(~np.isfinite(ours[kk].values))),
        )
        for nn, arr in pyws.items()
        for kk in ["node_outflows" if nn == "lake_outflow" else nn]
    }
    spill = pyws["lake_spill"]
    storage = pyws["lake_storage"]
    report(
        "18 nan",
        None,
        f"values that are not finite. The STARFIT reference means of "
        f"the {answers.sizes['grand_id']} reservoirs: {reference}. The "
        f"daily parity, {spill.shape[0]} days by {spill.shape[1]} "
        f"reservoirs, (pywatershed's, the port's): {not_finite}. In "
        f"pywatershed's series: reservoirs that spill on some day "
        f"{int(np.count_nonzero((spill > 0.0).any(axis=0)))}, "
        f"reservoir-days with a spill "
        f"{int(np.count_nonzero(spill > 0.0))}, reservoir-days with "
        f"lake_storage == 0 {int(np.count_nonzero(storage == 0.0))}",
    )


# ---- 18.5 item 1: the walk in ucb_2yr -----------------------------------


def probe_18_5_walk():
    with xr.load_dataset(DATA / "ucb_2yr" / "parameters_dis_seg.nc") as ds:
        nhm_seg = ds["nhm_seg"].values
        tosegment0 = ds["tosegment"].values.astype(np.int64) - 1
    n_seg = nhm_seg.shape[0]
    where = {
        seg: int(np.where(nhm_seg == seg)[0][0]) for seg in (44426, 44409)
    }

    def path_down(start: int) -> list[int]:
        path = []
        ind = start
        while ind >= 0:
            path.append(ind)
            ind = tosegment0[ind]
        return path

    unaffected = np.full(n_seg, True)  # as the test builds it
    unaffected[path_down(where[44426])] = False
    below_44409 = path_down(where[44409])
    compared_below = int(np.count_nonzero(unaffected[below_44409]))
    report(
        "18.5 walk",
        None,
        f"ucb_2yr, {n_seg} segments. The walk down from 44426 marks "
        f"{n_seg - int(unaffected.sum())} segments as not compared; "
        f"44409 is {'ON' if not unaffected[where[44409]] else 'NOT on'} "
        f"that path, so `unaffected` is {bool(unaffected[where[44409]])} "
        f"for it. Going down from 44409 there are {len(below_44409)} "
        f"segments (itself included), of which {compared_below} are "
        f"compared with PRMS; 44426 is "
        f"{'below' if where[44426] in below_44409 else 'not below'} 44409",
    )


# ---- 18.9 item 6: shared arrays made read-only ---------------------------


def probe_18_9_flags():
    tally = Tally()
    run("test_flow_graph.py", "test_obsin_source_sink_nodes.py", tally=tally)
    notes = []
    confirmed = False
    if tally.domain_factory is not None:
        after = domain_flags(tally.domain_factory)
        frozen = sorted(
            nn
            for nn, flag in after.items()
            if tally.flags_at_first.get(nn) and not flag
        )
        confirmed = bool(frozen)
        notes.append(
            f"the session's drb_2yr data: {len(after)} arrays, all "
            f"writeable when the fixture was made: "
            f"{all(tally.flags_at_first.values())}; read-only after "
            f"tests/test_flow_graph.py ({len(frozen)}): {frozen}"
        )
    module = sys.modules.get("test_obsin_source_sink_nodes")
    if module is not None:
        held = {
            f"{cls_name}.{nn}": value.flags.writeable
            for cls_name, cls in vars(module).items()
            if isinstance(cls, type) and cls_name.startswith("Test")
            for nn, value in vars(cls).items()
            if isinstance(value, np.ndarray)
        }
        confirmed = confirmed or not all(held.values())
        notes.append(
            "class attributes of tests/test_obsin_source_sink_nodes.py "
            f"that are arrays, writeable after its tests: {held}"
        )
    report("18.9 item 6", confirmed, "; ".join(notes))


def main() -> None:
    wanted = sys.argv[1:]
    probes = {
        "probe_18_5_walk": probe_18_5_walk,
        "probe_18_1_facts": probe_18_1_facts,
        "probe_18_4_units": probe_18_4_units,
        "probe_18_nan": probe_18_nan,
        "probe_18_9_flags": probe_18_9_flags,
        "probe_18_1_sign": probe_18_1_sign,
        "probe_18_3_latch": probe_18_3_latch,
        "probe_18_4_mask": probe_18_4_mask,
        "probe_18_2_factors": probe_18_2_factors,
    }
    faulthandler.dump_traceback_later(LIMIT_SECONDS, exit=True)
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
