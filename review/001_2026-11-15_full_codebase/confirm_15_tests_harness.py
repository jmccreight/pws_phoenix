"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 15
(15_tests_harness.md). Each probe runs the case a finding describes
and prints what happened. Temporary files go in a directory beside
this file, removed at exit.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_15_tests_harness.py

A probe can be chosen by a part of its name, for example `15_15`. The
second half of probe 15.15 needs pytest-mpi, which pwpx2 lacks: run
it alone in the MPI environment (it starts no `mpirun`).

The probes of the kernel harness (15.2, 15.5, 15.6, 15.7, 15.18) pass
small functions written here as `func=`, with PRMSGroundwater's field
names as arguments (its `gwres_*` fields are declared `inches`).

Not probed here: 15.3, 15.12, 15.19 (run earlier in step 0b); 15.13
(a hang, for the MPI script); 15.14 (reading); items 2 to 5 of 15.20
(reading).
"""

import collections
import contextlib
import importlib
import importlib.util
import inspect
import io
import os
import pathlib as pl
import pkgutil
import platform
import re
import subprocess
import sys
import tempfile
import tomllib

import numpy as np
import xarray as xr
from numba.core.dispatcher import Dispatcher
from pws_phoenix import maps as maps_mod
from pws_phoenix.flow_graph import make_flow_graph
from pws_phoenix.hydrology.pass_through_flow_node import PassThroughFlowNode
from pws_phoenix.hydrology.prms_groundwater import PRMSGroundwater
from pws_phoenix.model import Model
from pws_phoenix.process import Process
from pws_phoenix.processes_concrete import Lower, Upper
from pytest import main as run_pytest

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HARNESS_DIR = ROOT / "tests"
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
sys.path.insert(0, str(HARNESS_DIR))

import conftest as cft  # noqa: E402
import kernel_units as ku  # noqa: E402

RESULTS: list[tuple[str, str]] = []
UNITS_FILE = HARNESS_DIR / "test_kernel_units.py"
PARAM_NAMES = ["param_up_0", "param_up_1", "param_low_0", "param_shared_name"]
SEEN: list = []
MESSAGES: dict[str, str] = {}


def report(finding: str, confirmed: bool | None, observed: str) -> None:
    verdict = {True: "CONFIRMED", False: "NOT CONFIRMED", None: "SEE OUTPUT"}
    RESULTS.append((finding, verdict[confirmed]))
    print(f"[{finding}] {verdict[confirmed]}: {observed}", flush=True)


def describe(exc: BaseException | None) -> str:
    if exc is None:
        return "no error"
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__module__}.{type(exc).__name__}: {first[:300]}"


def attempt(func):
    try:
        return func(), None
    except BaseException as exc:
        return None, exc


def gw_data(stor, sink=None) -> dict[str, np.ndarray]:
    stor = np.asarray(stor, dtype=np.float64)
    return {
        "gwres_flow": np.zeros_like(stor),
        "gwres_stor": stor,
        "gwres_sink": np.zeros_like(stor)
        if sink is None
        else np.asarray(sink),
    }


def check(func, data, **kw):
    """The harness's whole check of `func`; returns (arrays, error)."""
    return attempt(
        lambda: ku.assert_kernel_dimensionally_consistent(
            PRMSGroundwater, data, func=func, **kw
        )
    )


# ---- 15.1 and 15.4: the units tests themselves, watched ---------------


class Tally:
    def __init__(self) -> None:
        self.outcomes: collections.Counter = collections.Counter()

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.outcome != "passed":
            self.outcomes[report.outcome] += 1


def dispatcher_of(cls: type, func) -> str | None:
    """The name of the njit kernel of `cls` whose Python body is `func`."""
    for klass in cls.__mro__:
        for name, value in vars(klass).items():
            value = getattr(value, "__func__", value)
            if isinstance(value, Dispatcher) and value.py_func is func:
                return f"{klass.__name__}.{name}"
    return None


def probe_15_1_and_15_4():
    for info in pkgutil.iter_modules(
        [str(ROOT / "pws_phoenix" / "hydrology")], "pws_phoenix.hydrology."
    ):
        importlib.import_module(info.name)
    calls = []
    original = ku.run_compiled

    def watched(cls, data, func=None):
        target = func if func is not None else cls._calculate
        calls.append(
            (
                cls.__name__,
                getattr(target, "__name__", "?"),
                isinstance(target, Dispatcher),
                None if func is None else dispatcher_of(cls, func),
                func is not None,
            )
        )
        return original(cls, data, func)

    def raiser(self, *args, **kwargs):
        raise RuntimeError("calculate() was called")

    saved = {}
    for cls in set(Process._registry.values()):
        if "calculate" in vars(cls):
            saved[cls] = vars(cls)["calculate"]
            cls.calculate = raiser
    ku.run_compiled = watched
    tally = Tally()
    text = io.StringIO()
    try:
        with contextlib.redirect_stdout(text):
            code = run_pytest(
                [
                    str(UNITS_FILE),
                    "-q",
                    "--rootdir",
                    str(ROOT),
                    "-p",
                    "no:cacheprovider",
                ],
                plugins=[tally],
            )
    finally:
        ku.run_compiled = original
        for cls, method in saved.items():
            cls.calculate = method
    outcomes = dict(tally.outcomes)
    compiled = {(cc[0], cc[1]) for cc in calls if cc[2]}
    as_python = sorted({cc[3] for cc in calls if cc[3] is not None})
    plain = sorted({cc[1] for cc in calls if cc[4] and cc[3] is None})
    report(
        "15.1",
        len(as_python) == 8 and not any(cc[2] for cc in calls if cc[4]),
        f"`run_compiled` was called {len(calls)} times in a run of "
        f"`tests/test_kernel_units.py` (exit code {int(code)}, outcomes "
        f"{outcomes}). It ran a numba Dispatcher for {len(compiled)} "
        f"(class, kernel) pairs, all without `func=`. With `func=` it "
        f"never ran a Dispatcher: the function it ran is the Python body "
        f"of {len(as_python)} njit kernels ({', '.join(as_python)}) and "
        f"{len(plain)} plain function(s) ({', '.join(plain)}).",
    )
    report(
        "15.4",
        int(code) == 0 and set(outcomes) == {"passed"} and len(saved) > 0,
        f"with `calculate` of {len(saved)} registered Process classes "
        f"replaced by a function that raises, the same run has outcomes "
        f"{outcomes}: no units test calls a `calculate()`, so none reads "
        f"an argument list written there.",
    )


# ---- 15.2: return values ------------------------------------------------


def returns_differ(gwres_flow, gwres_stor):
    for ii in range(len(gwres_stor)):
        gwres_flow[ii] = gwres_stor[ii]
    SEEN.append((isinstance(gwres_stor, np.ndarray), gwres_stor[0] ** 2))
    return SEEN[-1]


def probe_15_2():
    SEEN.clear()
    out, exc = check(returns_differ, gw_data([2.0, 3.0]))
    first, second = SEEN
    report(
        "15.2",
        exc is None and first[0] != second[0] and isinstance(out, dict),
        f"a function whose return value is `{first!r}` in the plain run "
        f"and `({second[0]}, {second[1]!s})` in the Quantity run passes "
        f"the check ({describe(exc)}); the check returns "
        f"`{type(out).__name__}` with keys {sorted(out)}. The first "
        f"element of the return differs between the runs and the second "
        f"is inches squared with no declaration: neither is looked at.",
    )


# ---- 15.5: the marker ---------------------------------------------------


def marked_line_runs(gwres_flow, gwres_stor):
    for ii in range(len(gwres_stor)):
        gwres_flow[ii] = gwres_stor[ii]  # units-test: unreachable (runs)


def unmarked_line_never_runs(gwres_flow, gwres_stor):
    for ii in range(len(gwres_stor)):
        if gwres_stor[ii] < gwres_stor[ii]:
            gwres_flow[ii] = gwres_stor[ii]


def probe_15_5():
    fired: dict = {}
    _, exc_marked = check(marked_line_runs, gw_data([2.0, 3.0]), fired=fired)
    code = marked_line_runs.__code__
    source, first = inspect.getsourcelines(code)
    marked = [
        first + offset
        for offset, text in enumerate(source)
        if ku.UNREACHABLE_MARKER in text
    ]
    ran = [ln in fired.get(code, set()) for ln in marked]
    _, exc_plain = check(unmarked_line_never_runs, gw_data([2.0, 3.0]))
    MESSAGES["lines"] = str(exc_plain)
    in_code = []
    for path in sorted((ROOT / "pws_phoenix").rglob("*.py")):
        for text in path.read_text().splitlines():
            if ku.UNREACHABLE_MARKER in text:
                tail = text.split(ku.UNREACHABLE_MARKER, 1)[1].strip()
                in_code.append((path.name, tail.startswith("(")))
    with_reason = sum(1 for _, has in in_code if has)
    report(
        "15.5",
        exc_marked is None and ran == [True] and exc_plain is not None,
        f"a line that carries the marker and RAN in the Quantity run "
        f"(line recorded as executed: {ran}) passes the check "
        f"({describe(exc_marked)}). The control, a line that never runs "
        f"and has no marker: {describe(exc_plain)[:150]}. Marked lines in "
        f"`pws_phoenix/`: {len(in_code)}, in "
        f"{dict(collections.Counter(nn for nn, _ in in_code))}; "
        f"{with_reason} have a `(` after the marker on the same line.",
    )


# ---- 15.6: statements, not branches -------------------------------------


def skipped_body(gwres_flow, gwres_stor, gwres_sink):
    for ii in range(len(gwres_stor)):
        value = 0.0
        if gwres_stor[ii] > gwres_sink[ii]:
            value = gwres_stor[ii]
        gwres_flow[ii] = value


def probe_15_6():
    _, exc_all = check(skipped_body, gw_data([2.0, 3.0], [1.0, 1.0]))
    _, exc_skip = check(skipped_body, gw_data([2.0, 0.5], [1.0, 1.0]))
    report(
        "15.6",
        exc_all is None and exc_skip is not None,
        f"`value = 0.0`, replaced inside an `if`, then written to an "
        f"inches array. A fixture where every element enters the `if` "
        f"runs every statement and passes ({describe(exc_all)}). One "
        f"element that skips the `if`: {describe(exc_skip)[:200]}. The "
        f"all-lines requirement is met without that element.",
    )


# ---- 15.7: dimensionless declarations -----------------------------------


def bare_numbers(gwres_flow, gwres_stor):
    for ii in range(len(gwres_stor)):
        gwres_flow[ii] = 0.5
        if gwres_stor[ii] + 1.0 > 0.25:
            gwres_flow[ii] = gwres_stor[ii] + 1.0


def probe_15_7():
    data = gw_data([2.0, 3.0])
    cases = {
        "inches, inches": None,
        "fraction, fraction": {
            "gwres_flow": "fraction",
            "gwres_stor": "fraction",
        },
        "none, fraction": {"gwres_flow": "none", "gwres_stor": "fraction"},
        "radians, fraction": {
            "gwres_flow": "radians",
            "gwres_stor": "fraction",
        },
    }
    got = {}
    for label, declared in cases.items():
        _, exc = check(bare_numbers, data, declared=declared)
        got[label] = exc
    tested = (
        "prms_groundwater prms_canopy prms_channel prms_soilzone "
        "prms_soilzone_ag prms_runoff"
    ).split()
    counts: collections.Counter = collections.Counter()
    for name in tested:
        text = (ROOT / "pws_phoenix" / "hydrology" / f"{name}.py").read_text()
        for key in ("fraction", "none", "degF", "degC"):
            counts[key] += len(re.findall(rf'units="{key}"', text))
    lines = "; ".join(
        f"(`gwres_flow`, `gwres_stor`) declared ({label}): "
        f"{describe(exc)[:110]}"
        for label, exc in got.items()
    )
    report(
        "15.7",
        got["inches, inches"] is not None
        and all(
            exc is None for label, exc in got.items() if "fraction" in label
        )
        and counts["degF"] + counts["degC"] == 0,
        f"a function that assigns a bare `0.5`, adds a bare `1.0` and "
        f"compares with a bare `0.25`: {lines}. In the six tested "
        f'modules `units="fraction"` is written {counts["fraction"]} '
        f'times, `units="none"` {counts["none"]}, `units="degF"` '
        f'{counts["degF"]}, `units="degC"` {counts["degC"]}.',
    )


# ---- 15.8 and 15.9: kernels with no units test --------------------------


def probe_15_8():
    for package in ("hydrology", "atmosphere"):
        for info in pkgutil.iter_modules(
            [str(ROOT / "pws_phoenix" / package)], f"pws_phoenix.{package}."
        ):
            importlib.import_module(info.name)
    text = UNITS_FILE.read_text()
    without = sorted(
        name
        for name, cls in Process._registry.items()
        if isinstance(getattr(cls, "_calculate", None), Dispatcher)
        and not re.search(rf"\b{name}\b", text)
    )
    named = sorted(
        name
        for name, cls in Process._registry.items()
        if isinstance(getattr(cls, "_calculate", None), Dispatcher)
        and re.search(rf"\b{name}\b", text)
    )
    other = sorted(
        name
        for name, cls in Process._registry.items()
        if not isinstance(getattr(cls, "_calculate", None), Dispatcher)
        and not re.search(rf"\b{name}\b", text)
    )
    expected = {"PRMSSnow", "PRMSAtmosphere", "PRMSHydraulicGeometryFull"}
    report(
        "15.8",
        expected <= set(without),
        f"registered Process classes with an njit `_calculate`: "
        f"{len(without) + len(named)}. Named in "
        f"`tests/test_kernel_units.py`: {len(named)} "
        f"({', '.join(named)}). Not named: {len(without)} "
        f"({', '.join(without)}). Registered classes whose `_calculate` "
        f"is not a Dispatcher (their kernels have other names) and that "
        f"the file does not name either: {', '.join(other)}.",
    )


def probe_15_9():
    graph_class = make_flow_graph(
        (PassThroughFlowNode,), class_name="Confirm15Graph", n_substeps=4
    )
    Process._registry.pop("Confirm15Graph", None)
    dispatchers = [
        name
        for klass in graph_class.__mro__
        for name, value in vars(klass).items()
        if isinstance(getattr(value, "__func__", value), Dispatcher)
    ]
    _, exc = attempt(lambda: ku.kernel_arg_names(graph_class))
    cells = [
        type(cell.cell_contents).__name__
        for cell in (graph_class.calculate.__closure__ or ())
    ]
    report(
        "15.9",
        not dispatchers and exc is not None,
        f"a class composed by `make_flow_graph`: attributes that are "
        f"numba Dispatchers, on it or its bases: {dispatchers or 'none'}; "
        f"`hasattr(cls, '_calculate')` is "
        f"{hasattr(graph_class, '_calculate')}; "
        f"`kernel_arg_names(cls)`: {describe(exc)}. The types of the "
        f"closure cells of its `calculate`: {cells}.",
    )


# ---- 15.10 and 15.11: the pins ------------------------------------------


def probe_15_10(tmp: pl.Path):
    pins = tomllib.loads(cft.ORACLE_PINS.read_text())
    root = tmp / "unmarked"
    for dir_name in pins["outputs"]:
        (root / dir_name).mkdir(parents=True)
        (root / dir_name / "answers.nc").write_bytes(b"not the answers")
    unmarked = cft.check_oracle_pins(root)
    first_dir = next(iter(pins["outputs"]))
    first_domain = next(iter(pins["inputs"]))
    (root / first_dir / ".oracle_okey").write_text("0000\n")
    (root / first_domain / ".oracle_ikey").write_text("1111\n")
    wrong = cft.check_oracle_pins(root)
    callers = sorted(
        path.name
        for path in HARNESS_DIR.rglob("*.py")
        if path.name != "conftest.py"
        and re.search(
            r"check_oracle_pins|oracle_platform_tag", path.read_text()
        )
    )
    report(
        "15.10",
        unmarked == [] and len(wrong) >= 2 and not callers,
        f"a data root with every pinned directory ({len(pins['outputs'])}) "
        f"present, a file that is not the answers in each, and no marker "
        f"file: `check_oracle_pins` returns {unmarked}. The control, a "
        f"wrong `.oracle_okey` and a wrong `.oracle_ikey` written into "
        f"it: {len(wrong)} problems ({wrong[0]}; ...). Files under "
        f"`tests/` other than `conftest.py` that name either function: "
        f"{callers or 'none'}.",
    )


def probe_15_11():
    pins = tomllib.loads(cft.ORACLE_PINS.read_text())
    marked = [
        dd for dd in pins["outputs"] if (DATA / dd / ".oracle_okey").exists()
    ]
    here = cft.check_oracle_pins()
    real_machine = platform.machine
    real_platform = sys.platform
    try:
        platform.machine = lambda: "x86_64"
        tag = cft.oracle_platform_tag()
        other = cft.check_oracle_pins()
        sys.platform = "cygwin"
        _, exc = attempt(cft.oracle_platform_tag)
    finally:
        platform.machine = real_machine
        sys.platform = real_platform
    no_pin = [pp for pp in other if "no pin for platform" in pp]
    report(
        "15.11",
        len(no_pin) == len(marked) > 0 and isinstance(exc, KeyError),
        f"on this machine ({cft.oracle_platform_tag()}) the check of the "
        f"real data returns {len(here)} problems; {len(marked)} of "
        f"{len(pins['outputs'])} pinned directories carry `.oracle_okey`. "
        f"With `platform.machine()` answering `x86_64` the tag is `{tag}` "
        f"and the check returns {len(other)} problems, {len(no_pin)} of "
        f"them `no pin for platform {tag}`: `pytest_sessionstart` raises "
        f"`pytest.UsageError` on any problem. With `sys.platform` "
        f"`cygwin`: {describe(exc)}.",
    )


# ---- 15.15: run_tests.sh ------------------------------------------------


def sweep(args: list[str], extra_env: dict[str, str]):
    return subprocess.run(
        ["bash", str(HARNESS_DIR / "run_tests.sh"), *args],
        capture_output=True,
        text=True,
        env={**os.environ, **extra_env},
        timeout=1800,
        check=False,
    )


def probe_15_15():
    both = sweep(["--serial-only", "--parallel-only"], {})
    lines = [ll for ll in both.stdout.splitlines() if ll.startswith("====")]
    report(
        "15.15 (both flags)",
        both.returncode == 0
        and len(lines) == 1
        and "ALL SUITES PASSED" in lines[0],
        f"`tests/run_tests.sh --serial-only --parallel-only`: exit code "
        f"{both.returncode}; the lines that start `====`: {lines}. No "
        f"pytest was started.",
    )
    if importlib.util.find_spec("pytest_mpi") is None:
        report(
            "15.15 (a filter)",
            None,
            "not run in this environment: it has no pytest-mpi, so "
            "`--with-mpi` is not an option of its pytest.",
        )
        return
    name = "zz_no_such_name"
    filtered = sweep(
        ["--parallel-only", "-q", "-p", "no:cacheprovider", "-k", name],
        {"MPI_CMD": "env"},
    )
    out = filtered.stdout
    n_files = len(sorted(HARNESS_DIR.glob("test_*_mpi.py")))
    launches = out.count("==== MPI:")
    deselected = len(re.findall(r"\d+ deselected", out))
    # the option --error-for-skips is in every header line: not counted
    body = out.replace("--error-for-skips", "")
    failed = len(re.findall(r"(?i)\b(failed|error)", body)) - 1
    last = [ll for ll in out.splitlines() if ll.startswith("====")][-1]
    report(
        "15.15 (a filter)",
        filtered.returncode == n_files and deselected == n_files,
        f"`MPI_CMD=env tests/run_tests.sh --parallel-only -q -k {name}` "
        f"(`env` in place of `mpirun -n 4`: one process per file, and "
        f"the filter selects no case): {launches} launches for {n_files} "
        f"MPI files; {deselected} of them end with a count of deselected "
        f"cases and none run; apart from the option `--error-for-skips` "
        f"and the last line, the words `failed` or `error` appear "
        f"{failed} times in the output; exit code {filtered.returncode}; "
        f"last line `{last}`.",
    )


# ---- 15.16 and 15.17: the toy data --------------------------------------


def fixture_function(fixture):
    for getter in (
        lambda: fixture._get_wrapped_function(),
        lambda: fixture.__wrapped__,
        lambda: fixture.__pytest_wrapped__.obj,
    ):
        func, exc = attempt(getter)
        if exc is None and callable(func):
            return func
    raise RuntimeError("the function behind the pytest fixture was not found")


def toy_parts():
    dimensions = fixture_function(cft.dimensions)()
    make = fixture_function(cft.make_toy_input)()
    return dimensions, make


def probe_15_16():
    dimensions, make = toy_parts()
    time = dimensions["time"]
    full = np.arange(
        np.datetime64("2000-01-01"),
        np.datetime64("2001-01-01"),
        dtype="datetime64[D]",
    )
    longer = {**dimensions, "n_time": len(full), "time": full}
    _, exc = attempt(lambda: make(longer))
    wrong = [
        nn
        for nn in range(1, 5001)
        if len(np.arange(0, 2 * np.pi, 2 * np.pi / nn)) != nn
    ]
    report(
        "15.16",
        len(time) == 365 and str(time[-1]) == "2000-12-30",
        f"the `dimensions` fixture: `n_time` {dimensions['n_time']}, "
        f"first day {time[0]}, last day {time[-1]}; the year 2000 has "
        f"{len(full)} days. `make_toy_input` with the 366 days of the "
        f"year: {describe(exc)}. "
        f"`len(np.arange(0, 2 * np.pi, 2 * np.pi / n))` differs from `n` "
        f"for {len(wrong)} of the `n` from 1 to 5000"
        + (f" (the first: {wrong[:8]})." if wrong else "."),
    )


def toy_run(toy_ds: xr.Dataset, n_steps: int = 60) -> dict[str, np.ndarray]:
    process_dict = {
        "upper": {
            "class": Upper,
            "forcing_up": toy_ds["forcing_up"],
            "flow": toy_ds["flow_initial"],
            "parameters": toy_ds[PARAM_NAMES],
        },
        "lower": {
            "class": Lower,
            "forcing_low": toy_ds["forcing_low"],
            "storage": toy_ds["storage_initial"],
            "parameters": toy_ds[PARAM_NAMES],
        },
    }
    rows: dict[str, list] = {"flow": [], "storage": []}
    with Model(process_dict, {}) as model:
        for _ in range(n_steps):
            model.step(np.float64(1.0))
            rows["flow"].append(model.model_dict["upper"]._refs["flow"].copy())
            rows["storage"].append(
                model.model_dict["lower"]._refs["storage"].copy()
            )
    return {name: np.array(values) for name, values in rows.items()}


def probe_15_17():
    dimensions, make = toy_parts()
    base = toy_run(make(dimensions))
    changed = make(dimensions)
    for name in ("param_up_0", "param_low_0", "param_shared_name"):
        changed[name] = changed[name] * 7.0 + 3.0
    three = toy_run(changed)
    control = make(dimensions)
    control["param_up_1"] = control["param_up_1"] * 7.0 + 3.0
    one = toy_run(control)
    same_three = all(np.array_equal(base[nn], three[nn]) for nn in base)
    same_one = all(np.array_equal(base[nn], one[nn]) for nn in base)
    report(
        "15.17",
        same_three and not same_one,
        f"60 steps of the serial toy Model (Upper, Lower). With "
        f"`param_up_0`, `param_low_0` and `param_shared_name` each "
        f"replaced by `7 * x + 3`: `flow` and `storage` equal the "
        f"unchanged run bit for bit: {same_three}. The control, "
        f"`param_up_1` replaced the same way: equal: {same_one}.",
    )


# ---- 15.18: match="ts" --------------------------------------------------


def runs_disagree(gwres_flow, gwres_stor):
    factor = 2.0 if isinstance(gwres_stor, np.ndarray) else 1.0
    for ii in range(len(gwres_stor)):
        gwres_flow[ii] = gwres_stor[ii] * factor


def probe_15_18():
    _, exc = check(runs_disagree, gw_data([2.0, 3.0]))
    values = str(exc)
    if "lines" not in MESSAGES:
        _, exc_lines = check(unmarked_line_never_runs, gw_data([2.0, 3.0]))
        MESSAGES["lines"] = str(exc_lines)
    lines = MESSAGES["lines"]
    found = {
        "values, plain `ts`": re.search("ts", values),
        "lines, plain `ts`": re.search("ts", lines),
        "values, anchored `\\nts\\n`": re.search(r"\nts\n", values),
        "lines, anchored `\\nts\\n`": re.search(r"\nts\n", lines),
        "values, anchored `\\ngwres_flow\\n`": re.search(
            r"\ngwres_flow\n", values
        ),
    }
    shown = {label: bool(hit) for label, hit in found.items()}
    report(
        "15.18",
        shown["values, plain `ts`"]
        and shown["lines, plain `ts`"]
        and not shown["values, anchored `\\nts\\n`"]
        and not shown["lines, anchored `\\nts\\n`"]
        and shown["values, anchored `\\ngwres_flow\\n`"],
        f"two failures of the harness that have nothing to do with an "
        f"array named `ts`: a values mismatch in `gwres_flow` (message "
        f"starts `{values.strip().splitlines()[0]}` / "
        f"`{values.strip().splitlines()[1]}`) and a line that never ran "
        f"(message starts `{lines[:40]}`). `re.search` on them: {shown}.",
    )


# ---- 15.20, item 1: the dense product and the Map's sum ------------------


def probe_15_20():
    ddir = DATA / "drb_2yr"
    channel_params = xr.load_dataset(ddir / "parameters_PRMSChannel.nc")
    hru_segment = channel_params["hru_segment"].values
    n_seg = channel_params.sizes["nsegment"]
    weights = np.zeros((n_seg, hru_segment.shape[0]))
    for ihru in range(hru_segment.shape[0]):
        if hru_segment[ihru] > 0:
            weights[hru_segment[ihru] - 1, ihru] = 1.0
    per_row = (weights != 0).sum(axis=1)
    mapper = maps_mod.Map(
        weights=weights,
        grid={"nhru": "nsegment"},
        variable={"sroff_vol": "seg_sroff_vol"},
    )
    indptr, cols, vals = mapper.weights.by_row()
    found = {}
    for name in cft.PYWS_INPUT_VOL_NAMES:
        values = xr.load_dataarray(ddir / "output" / f"{name}.nc").values
        dense = values @ weights.T
        by_row = np.zeros_like(dense)
        target = np.zeros(n_seg)
        for tt in range(values.shape[0]):
            maps_mod._apply_sparse(target, indptr, cols, vals, values[tt])
            by_row[tt] = target
        differ = dense != by_row
        scale = np.where(by_row != 0, np.abs(by_row), 1.0)
        found[name] = (
            int(differ.sum()),
            differ.size,
            float((np.abs(dense - by_row) / scale).max()),
        )
    text = "; ".join(
        f"`{name}`: {nn} of {size} values differ, largest relative "
        f"difference {rel:.1e}"
        for name, (nn, size, rel) in found.items()
    )
    report(
        "15.20 (item 1)",
        any(nn > 0 for nn, _, _ in found.values()),
        f"drb_2yr, the fixture's `values @ weights.T` against "
        f"`_apply_sparse` with the Map's own index arrays, day by day: "
        f"{text}. {int((per_row >= 3).sum())} of {n_seg} segments have 3 "
        f"or more hrus.",
    )


def main() -> None:
    wanted = sys.argv[1:]
    with tempfile.TemporaryDirectory(
        dir=HERE, prefix="tmp_confirm_15_"
    ) as tmp:
        probes = (
            probe_15_1_and_15_4,
            probe_15_2,
            probe_15_5,
            probe_15_6,
            probe_15_7,
            probe_15_8,
            probe_15_9,
            lambda: probe_15_10(pl.Path(tmp)),
            probe_15_11,
            probe_15_15,
            probe_15_16,
            probe_15_17,
            probe_15_18,
            probe_15_20,
        )
        names = (
            "probe_15_1_and_15_4 probe_15_2 probe_15_5 probe_15_6 probe_15_7 "
            "probe_15_8 probe_15_9 probe_15_10 probe_15_11 probe_15_15 "
            "probe_15_16 probe_15_17 probe_15_18 probe_15_20"
        ).split()
        for name, probe in zip(names, probes, strict=True):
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
