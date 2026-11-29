"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 16
(16_tests_framework.md). A finding of this slice says that a test
passes for a reason other than the one it names. Each probe changes
the package IN THIS PROCESS ONLY (no file is edited), runs the named
test with pytest in this process, and prints what happened.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_16_tests_framework.py

A probe can be chosen by a part of its name, for example `16_12`.

Not probed here: 16.1 (fixed); 16.2, 16.3, 16.9, 16.15 (compared with
the coverage report earlier in step 0b); 16.7 and the MPI halves of
16.4 and 16.5 (for the MPI script); 16.13, 16.17 (reading).
"""

import collections
import contextlib
import io
import pathlib as pl
import re
import sys
import tempfile

import numpy as np
import xarray as xr
from pws_phoenix import units as units_mod
from pws_phoenix.data_io import Output
from pws_phoenix.discretization import Discretization
from pws_phoenix.model import Model
from pws_phoenix.process import Process
from pytest import main as run_pytest

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HARNESS_DIR = ROOT / "tests"
sys.path.insert(0, str(HARNESS_DIR))

RESULTS: list[tuple[str, str]] = []


def report(finding: str, confirmed: bool | None, observed: str) -> None:
    verdict = {True: "CONFIRMED", False: "NOT CONFIRMED", None: "SEE OUTPUT"}
    RESULTS.append((finding, verdict[confirmed]))
    print(f"[{finding}] {verdict[confirmed]}: {observed}", flush=True)


def describe(exc: BaseException | None) -> str:
    if exc is None:
        return "no error"
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__module__}.{type(exc).__name__}: {first[:300]}"


class Tally:
    """Counts outcomes, keeps the ids that did not pass, the warnings
    pytest recorded, and the registry entry seen while a test ran."""

    def __init__(self) -> None:
        self.outcomes: collections.Counter = collections.Counter()
        self.not_passed: list[str] = []
        self.warnings: list[str] = []
        self.registry_seen: list[tuple[str, str, bool]] = []

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.outcome != "passed":
            self.outcomes[report.outcome] += 1
            if report.outcome != "passed":
                self.not_passed.append(short_id(report.nodeid))

    def pytest_warning_recorded(self, warning_message, when, nodeid):
        self.warnings.append(
            f"{warning_message.category.__name__}: "
            f"{str(warning_message.message).splitlines()[0][:160]}"
        )

    def pytest_runtest_call(self, item):
        cls = Process._registry.get("HumidityCarrier")
        if cls is not None:
            self.registry_seen.append(
                ("at the call", cls.__module__, package_carrier_visited())
            )

    def pytest_runtest_teardown(self, item):
        cls = Process._registry.get("HumidityCarrier")
        if cls is not None:
            self.registry_seen.append(
                ("after the body", cls.__module__, package_carrier_visited())
            )


def short_id(nodeid: str) -> str:
    path, _, rest = nodeid.partition("::")
    return f"{path.rsplit('/', 1)[-1]}::{rest}"


def package_carrier_visited() -> bool:
    """Is a class of pws_phoenix named HumidityCarrier among the values
    the registry walk of the units check visits?"""
    return any(
        cls.__name__ == "HumidityCarrier"
        and cls.__module__.startswith("pws_phoenix.")
        for cls in Process._registry.values()
    )


def run(*args: str) -> tuple[Tally, str]:
    """pytest in this process, so a change made here is what it runs."""
    tally = Tally()
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        run_pytest(
            [*args, "-q", "--rootdir", str(ROOT), "-p", "no:cacheprovider"],
            plugins=[tally],
        )
    return tally, text.getvalue()


def node(file_name: str, name: str = "") -> str:
    path = str(HARNESS_DIR / file_name)
    return f"{path}::{name}" if name else path


def counts(tally: Tally) -> str:
    return ", ".join(f"{vv} {kk}" for kk, vv in sorted(tally.outcomes.items()))


# ---- 16.4: the identity checks, with one process holding a copy --------


def probe_16_4():
    original = Process.__init__
    seen = []

    def with_a_copy(self, xarray_obj):
        original(self, xarray_obj)
        if type(self).__name__ == "Lower":
            name = "param_shared_name"
            self._refs[name] = self._refs[name].copy()
            seen.append(self._refs[name] is xarray_obj[name].values)

    Process.__init__ = with_a_copy
    try:
        tally, _ = run(node("test_up_low_regression.py"))
    finally:
        Process.__init__ = original
    ok = bool(seen) and not any(seen) and set(tally.outcomes) == {"passed"}
    report(
        "16.4",
        ok,
        f"every Lower built ({len(seen)}) was given a COPY of "
        "param_shared_name as its _refs entry, so the two processes "
        "do not share the array a kernel would read; "
        f"tests/test_up_low_regression.py: {counts(tally)}"
        + (f"; not passed: {tally.not_passed}" if tally.not_passed else ""),
    )


# ---- 16.5: the parameter conversion left out, or made wrong ------------


def probe_16_5():
    original = units_mod.reconcile
    name_run = node(
        "test_units_check.py", "test_convert_reproduces_declared_units_run"
    )
    notes = []
    all_pass = True
    for label, factor in (
        ("attrs set, values left as percent", None),
        ("values multiplied by 100 where 0.01 is right", 100.0),
    ):
        touched = []

        def changed(nn, da, declared, mode, patch, *, context):
            if nn == "param_up_0" and da.attrs.get("units") == "percent":
                if factor is not None:
                    da.values.flags.writeable = True
                    da.values[...] *= factor
                da.attrs["units"] = declared
                touched.append(float(np.max(da.values)))
                return None
            return original(nn, da, declared, mode, patch, context=context)

        units_mod.reconcile = changed
        try:
            tally, _ = run(name_run)
        finally:
            units_mod.reconcile = original
        all_pass &= bool(touched) and set(tally.outcomes) == {"passed"}
        notes.append(
            f"{label} (largest value then {touched[:1]}): {counts(tally)}"
        )
    scan = [
        line.strip()
        for line in (HARNESS_DIR / "test_units_check.py")
        .read_text()
        .splitlines()
        if "units_patch" in line and '"units": "convert"' in line
    ]
    report(
        "16.5",
        all_pass,
        "test_convert_reproduces_declared_units_run with the conversion "
        "of param_up_0 replaced: "
        + "; ".join(notes)
        + ". Lines of the file that set both units_patch and "
        f'"units": "convert": {len(scan)}',
    )


# ---- 16.6: finalize() that leaves the Output unfinalized ---------------


def probe_16_6():
    original = Output.finalize
    calls = []

    def leaves_flag(self):
        original(self)
        self._finalized = False
        calls.append(self.current_time_step % self.time_chunk_size)

    Output.finalize = leaves_flag
    try:
        tally, text = run(node("test_output_finalize.py"))
    finally:
        Output.finalize = original
    unraisable = [ww for ww in tally.warnings if "Unraisable" in ww]
    silent = "test_finalized_output_is_silent"
    ok = bool(calls) and not any(silent in nn for nn in tally.not_passed)
    report(
        "16.6",
        ok,
        f"with `_finalized` left False by finalize() ({len(calls)} "
        f"call(s), unwritten-step counts by the warning's formula "
        f"{calls}): tests/test_output_finalize.py {counts(tally)}"
        + (f"; not passed: {tally.not_passed}" if tally.not_passed else "")
        + f"; warnings pytest recorded: {len(tally.warnings)}, of them "
        f"about an exception that could not be raised: {len(unraisable)}"
        + (f" ({unraisable[0]})" if unraisable else ""),
    )


# ---- 16.8: a declared input in none of the three categories ------------


def probe_16_8():
    import test_input_spec as tis

    body = getattr(tis, "test_full_chain_contract")
    kept = Model.__dict__["input_spec"]  # the classmethod object
    first = Model.input_spec  # bound to Model
    names = []
    state = {"drop": None}

    def dropping(*args, **kwargs):
        spec = first(*args, **kwargs)
        for grid_spec in spec.get("optional", {}).values():
            held = grid_spec.get("internal_inputs")
            if held is None:
                continue
            if state["drop"] is None:
                names.extend(nn for nn in held if nn not in names)
            elif state["drop"] in held:
                if isinstance(held, dict):
                    del held[state["drop"]]
                else:
                    held.remove(state["drop"])
        return spec

    Model.input_spec = staticmethod(dropping)
    try:
        body()  # collects the names; the test as it is
        still_pass, caught = [], []
        for name in list(names):
            state["drop"] = name
            try:
                body()
                still_pass.append(name)
            except Exception as exc:
                caught.append(f"{name}: {type(exc).__name__}")
    finally:
        Model.input_spec = kept
    report(
        "16.8",
        bool(still_pass),
        f"test_full_chain_contract, with one name at a time removed "
        f"from `internal_inputs` (so that it is in no category): "
        f"{len(names)} names tried, the test still passes for "
        f"{len(still_pass)} and stops for {len(caught)}"
        + (f" ({caught})" if caught else "")
        + f"; first of those that pass: {still_pass[:5]}",
    )


# ---- 16.10: `is not` on a lazily opened file ---------------------------


def probe_16_10(tmp: pl.Path):
    path = tmp / "params.nc"
    xr.Dataset(
        {nn: ("space", np.arange(3.0) + ii) for ii, nn in enumerate("abc")}
    ).rename({"a": "v1", "b": "v2", "c": "v3"}).to_netcdf(path)
    ds = xr.open_dataset(path)
    subset = ds[["v1", "v2"]]
    before = ds["v1"].variable._in_memory
    from_subset = subset["v1"].values
    from_ds = ds["v1"].values
    again = ds["v1"].values
    facts = {
        "in memory before any .values": before,
        "subset values is not ds values": from_subset is not from_ds,
        "the two share memory": bool(np.shares_memory(from_subset, from_ds)),
        "ds in memory after": ds["v1"].variable._in_memory,
        "second ds values is the first": again is from_ds,
        "second shares memory with first": bool(
            np.shares_memory(again, from_ds)
        ),
    }
    ds.close()
    report(
        "16.10 lazy",
        facts["subset values is not ds values"]
        and facts["second shares memory with first"]
        and not facts["second ds values is the first"],
        "; ".join(f"{kk}: {vv}" for kk, vv in facts.items()),
    )

    arr = np.array([1.0, 2.0, 3.0])
    same_labels = xr.Dataset(coords={"space": [10, 20, 30]})
    same_labels["x"] = xr.DataArray(
        arr, dims=["space"], coords={"space": [10, 20, 30]}
    )
    other_labels = xr.Dataset(coords={"space": [10, 20, 30]})
    other_labels["x"] = xr.DataArray(
        arr, dims=["space"], coords={"space": [30, 20, 10]}
    )
    kept = same_labels["x"].values is arr
    moved = other_labels["x"].values is arr
    report(
        "16.10 labels",
        kept and not moved,
        "Dataset.__setitem__ of an array with an index coordinate on "
        f"the dim: same labels, `ds['x'].values is arr` = {kept}; labels "
        f"[30, 20, 10] into a dataset of [10, 20, 30], = {moved}, and the "
        f"stored values are {other_labels['x'].values.tolist()} for "
        f"{arr.tolist()}",
    )


# ---- 16.11: the budget tests -------------------------------------------


def probe_16_11():
    original = Process.check_budgets
    forced = []

    def always_warns(self, rtol, atol, warn, time):
        forced.append(warn)
        return original(self, rtol, atol, True, time)

    Process.check_budgets = always_warns
    try:
        tally, _ = run(node("test_budget.py", "test_leaky_none_is_silent"))
    finally:
        Process.check_budgets = original
    budget_warnings = [ww for ww in tally.warnings if "imbalanced" in ww]
    report(
        "16.11 silent",
        bool(budget_warnings) and set(tally.outcomes) == {"passed"},
        f"test_leaky_none_is_silent with the budget warning issued in "
        f"mode None ({len(forced)} checks): {counts(tally)}; warnings "
        f"about an imbalance that pytest recorded: {len(budget_warnings)}"
        + (f" (first: {budget_warnings[0]})" if budget_warnings else ""),
    )

    words = {"budget_rtol": 0, "budget_atol": 0}
    for path in sorted(HARNESS_DIR.glob("*.py")):
        text = path.read_text()
        for word in words:
            words[word] += len(re.findall(word, text))
    report(
        "16.11 rtol",
        words["budget_rtol"] == 0,
        f"occurrences in the test files: {words}",
    )


# ---- 16.12: a wrong vocabulary expression; the registry walk -----------


def probe_16_12_vocabulary():
    files = (
        "test_units.py",
        "test_units_check.py",
        "test_kernel_units.py",
        "test_prms_units.py",
    )
    wrong = {
        "acres": "hectare",
        "MCM": "1e3 * meter ** 3",
        "Mcf": "1e6 * meter ** 3",
        "cal/cm^2": "joule / centimeter ** 2",
    }
    baseline, _ = run(*(node(ff) for ff in files))
    report(
        "16.12 vocabulary, unchanged",
        None,
        f"{', '.join(files)}: {counts(baseline)}",
    )
    for key, expression in wrong.items():
        kept = units_mod.VOCABULARY[key]
        right = units_mod.quantity(key)
        units_mod.VOCABULARY[key] = expression
        try:
            ratio = (units_mod.quantity(key) / right).to("").magnitude
            tally, _ = run(*(node(ff) for ff in files))
        finally:
            units_mod.VOCABULARY[key] = kept
        report(
            f"16.12 vocabulary, {key}",
            set(tally.outcomes) == {"passed"},
            f"'{key}' = '{expression}' ({ratio:.6g} times the right "
            f"size): {counts(tally)}"
            + (
                f"; not passed: {tally.not_passed}" if tally.not_passed else ""
            ),
        )


def probe_16_12_registry():
    loaded_before = "pws_phoenix.prms_translate.assemble" in sys.modules
    tally, text = run(
        str(HARNESS_DIR),
        "--ignore-glob=*_mpi.py",
        "--continue-on-collection-errors",
        "-k",
        "test_registered_float_fields_declare_units",
    )
    seen = tally.registry_seen
    at_call = [row for row in seen if row[0] == "at the call"]
    after = [row for row in seen if row[0] == "after the body"]
    last_line = text.strip().splitlines()[-1] if text.strip() else ""
    ok = bool(at_call) and bool(after) and not after[-1][2]
    report(
        "16.12 registry",
        ok,
        "the serial test files collected in one process, then the one "
        f"test run ({counts(tally)}; pytest's last line: {last_line!r}); "
        f"the package's module was imported before the run: "
        f"{loaded_before}. `Process._registry['HumidityCarrier']"
        f".__module__` when the test was called: "
        f"{[row[1] for row in at_call]}, and after its body: "
        f"{[row[1] for row in after]}; a pws_phoenix class of that name "
        f"among the registry's values after the body: "
        f"{[row[2] for row in after]}",
    )


# ---- 16.14: text scans of the clock tests ------------------------------


def probe_16_14():
    lines = []
    for path in sorted(HARNESS_DIR.glob("*.py")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if "epiweek" in line:
                lines.append(f"{path.name}:{number}: {line.strip()[:70]}")
    clock_text = (HARNESS_DIR / "test_time.py").read_text()
    report(
        "16.14",
        not any("assert" in line or "==" in line for line in lines),
        f"lines of the test files that hold `epiweek`: {lines}; "
        f"`repr(` in the clock's test file: {clock_text.count('repr(')}; "
        f"`2000-09-30` or `09-30` there: {clock_text.count('09-30')}",
    )


# ---- 16.16: another valid order -----------------------------------------


def other_valid_order(to_index: np.ndarray, like: np.ndarray) -> np.ndarray:
    """A topological order of the same graph that takes the LARGEST
    ready index first; elements without any edge stay at the front,
    as pywatershed's construction puts them."""
    count = to_index.shape[0]
    n_upstream = np.zeros(count, dtype=int)
    for target in to_index:
        if target >= 0:
            n_upstream[target] += 1
    isolated = [
        ii for ii in range(count) if to_index[ii] < 0 and n_upstream[ii] == 0
    ]
    ready = sorted(
        ii for ii in range(count) if n_upstream[ii] == 0 and ii not in isolated
    )
    order = list(isolated)
    while ready:
        current = ready.pop()
        order.append(current)
        target = to_index[current]
        if target >= 0:
            n_upstream[target] -= 1
            if n_upstream[target] == 0:
                ready.append(target)
                ready.sort()
    return np.asarray(order, dtype=np.asarray(like).dtype)


def probe_16_16():
    original = Discretization.topological_order
    replaced: dict[int, np.ndarray] = {}
    pairs = []

    def another(self, to_index="tosegment", one_based=True):
        true_order = original(self, to_index, one_based)
        key = id(true_order)
        if key not in replaced:
            values = self.parameters[to_index].values.astype("int64")
            if one_based:
                values = values - 1
            replaced[key] = other_valid_order(values, true_order)
            pairs.append(
                (np.asarray(true_order).tolist(), replaced[key].tolist())
            )
        return replaced[key]

    Discretization.topological_order = another
    try:
        tally, _ = run(node("test_discretization.py"), "-k", "Topological")
    finally:
        Discretization.topological_order = original
    differ = [pair for pair in pairs if pair[0] != pair[1]]
    report(
        "16.16",
        bool(differ) and set(tally.outcomes) == {"passed"},
        f"`topological_order` replaced by another valid order "
        f"({len(differ)} of {len(pairs)} graphs get a different one; "
        f"the first: the package gives {pairs[0][0] if pairs else None}, "
        f"the replacement {pairs[0][1] if pairs else None}): the "
        f"TestTopologicalOrder tests: {counts(tally)}"
        + (f"; not passed: {tally.not_passed}" if tally.not_passed else ""),
    )


def main() -> None:
    wanted = sys.argv[1:]
    with tempfile.TemporaryDirectory(
        dir=HERE, prefix="tmp_confirm_16_"
    ) as tmp:
        probes = {
            "probe_16_4": probe_16_4,
            "probe_16_5": probe_16_5,
            "probe_16_6": probe_16_6,
            "probe_16_8": probe_16_8,
            "probe_16_10": lambda: probe_16_10(pl.Path(tmp)),
            "probe_16_11": probe_16_11,
            "probe_16_12_vocabulary": probe_16_12_vocabulary,
            "probe_16_14": probe_16_14,
            "probe_16_16": probe_16_16,
            # last: it imports every serial test file into this process
            "probe_16_12_registry": probe_16_12_registry,
        }
        for name, probe in probes.items():
            if wanted and not any(ww in name for ww in wanted):
                continue
            try:
                probe()
            except Exception as exc:
                report(name, None, f"the probe raised: {describe(exc)}")
    print("\nSummary")
    for finding, verdict in RESULTS:
        print(f"  {finding}: {verdict}")


if __name__ == "__main__":
    main()
