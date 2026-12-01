"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 17
(17_tests_restart.md). A finding of this slice says that a
perfect-restart test passes for a reason other than the one it names.

The main probe replaces `perfect_restart` IN THIS PROCESS ONLY (no
file is edited) with a function that runs the same recipe and looks
at more: it steps the continuous run and the warm run side by side
and compares after EVERY step, with the budget variables; it notes
each restart variable's value in the warm model before and after the
restore; and it runs the warm half again once per restart variable
(and once per hook array) with that one NOT restored, to see whether
the test's comparison (the last step, no budget variables) would see
it. The stand-in closes each model's grid parameter file before it
builds the next model; `probe_open_hang` shows why (finding 2.10).

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_17_tests_restart.py

A probe can be chosen by a part of its name, for example `17_4`. The
word `quick` leaves out the runs with one variable not restored. A
part of a test's name after `only=` runs the recipe for those tests
alone, for example `only=groundwater`. `skip=` names runs to leave
out, as `<variable>` or `<part of a test's name>:<variable>`, with
commas between: a run that does not return in 120 s prints the stack
and ends the process, and is then named here.

Not probed here: 17.5, 17.7, the MPI halves of 17.6 and 17.8 (for the
MPI script); the serial raises of 17.8 (compared with the coverage
report earlier in step 0b); 17.6 serial, 17.10, 17.11 (reading and
text scans, recorded in the findings file).
"""

import collections
import contextlib
import faulthandler
import functools
import io
import json
import os
import pathlib as pl
import shutil
import subprocess
import sys
import time

import numpy as np
import xarray as xr
from pws_phoenix.model import Model
from pws_phoenix.process import DataArrayMeta, Process, _resolved_fields
from pytest import main as run_pytest

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HARNESS_DIR = ROOT / "tests"
sys.path.insert(0, str(HARNESS_DIR))

RECIPE_FILES = (
    "test_restart_processes.py",
    "test_restart_processes_ag.py",
    "test_restart_flow_graph.py",
)
ALL_FILES = ("test_restart.py", *RECIPE_FILES, "test_restart_mpi.py")

RESULTS: list[tuple[str, str]] = []
STUDIES: dict[str, dict] = {}
OPTIONS: dict = {"quick": False, "skip": []}
# a run with one variable not restored that takes longer than this is
# taken as a kernel that does not return: the stack is printed and the
# process exits (name the run in `skip=` and start again)
LIMIT_SECONDS = 120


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


def n_differ(first, second) -> int:
    """Elements that differ; nan in the same place counts as equal."""
    first = np.asarray(first)
    second = np.asarray(second)
    if first.shape != second.shape:
        return max(first.size, second.size)
    equal = first == second
    if first.dtype.kind == "f" and second.dtype.kind == "f":
        equal = equal | (np.isnan(first) & np.isnan(second))
    return int(equal.size - np.count_nonzero(equal))


@contextlib.contextmanager
def replaced(owner: type, name: str, new):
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


# ---- the recipe, with more looked at ------------------------------------

Key = tuple[str, str]  # (process_dict key, variable name or "__" + hook key)


def live(model: Model) -> dict[Key, np.ndarray]:
    """Every variable (budget variables too) and every hook array of
    every process: the arrays themselves, not copies."""
    out: dict[Key, np.ndarray] = {}
    for kk, proc in model.model_dict.items():
        for nn in type(proc).get_var_names(include_budget=True):
            out[(kk, nn)] = proc[nn].values
        for key, arr in proc.get_restart_state().items():
            out[(kk, f"__{key}")] = np.asarray(arr)
    return out


def copies(model: Model) -> dict[Key, np.ndarray]:
    # copies on purpose: the values are compared with later runs
    return {key: arr.copy() for key, arr in live(model).items()}


def resumed_run(
    make_model,
    dt,
    restart_dir: pl.Path,
    idx_b: int,
    kept: list[dict[Key, np.ndarray]],
    skip_name: str | None = None,
    skip_hooks: tuple[type, ...] = (),
    skip_hook_key: tuple[type, str] | None = None,
    note: dict | None = None,
) -> tuple[str, object]:
    """The warm half, stepped. Returns ("raised", text) or ("ran",
    {key: [resumed steps, from 1, after which it differs from the
    continuous run]}). `skip_name`: that restart variable is not
    restored. `skip_hooks`: those classes' set_restart_state does
    nothing. `skip_hook_key`: that class's set_restart_state restores
    every hook array but the one named. `note`: filled with the state
    before and after the restore."""
    original_restore = Model._restore_grid_var
    original_read = Model._read_restart
    skipped: list[str] = []

    def restore(self, grid, name, values, affine=None):
        if name == skip_name:
            skipped.append(name)
            return None
        return original_restore(self, grid, name, values, affine=affine)

    def read(self, directory):
        if note is not None:
            note["before"] = copies(self)
        return original_read(self, directory)

    differ: dict[Key, list[int]] = collections.defaultdict(list)
    with contextlib.ExitStack() as stack:
        stack.enter_context(replaced(Model, "_restore_grid_var", restore))
        stack.enter_context(replaced(Model, "_read_restart", read))
        for cls in skip_hooks:
            stack.enter_context(
                replaced(cls, "set_restart_state", lambda self, state: None)
            )
        if skip_hook_key is not None:
            hook_cls, hook_key = skip_hook_key
            original_set = hook_cls.set_restart_state

            def all_but_one(self, state):
                # the array as it is in the warm model stands in for
                # the file's (a copy: the method assigns into the same
                # array)
                state = dict(state)
                state[hook_key] = self.get_restart_state()[hook_key].copy()
                original_set(self, state)

            stack.enter_context(
                replaced(hook_cls, "set_restart_state", all_but_one)
            )
        try:
            with make_model({"restart_read": restart_dir}) as m_bc:
                if note is not None:
                    note["after"] = copies(m_bc)
                    note["start_index"] = m_bc._start_index
                for jj in range(1, len(kept)):
                    m_bc.step(dt)
                    now = live(m_bc)
                    for key, ref in kept[jj].items():
                        if n_differ(now[key], ref):
                            differ[key].append(jj)
        except Exception as exc:
            return "raised", describe(exc)
    if skip_name is not None and not skipped:
        return "raised", f"the probe never met a restore of {skip_name}"
    return "ran", dict(differ)


def sort_run(
    outcome: tuple[str, object],
    n_resumed: int,
    compared: set[Key],
) -> tuple[str, str]:
    """One of: raises / the test sees it / budget only / earlier steps
    only / never differs; and a short detail."""
    kind, value = outcome
    if kind == "raised":
        return "raises", str(value)
    differ: dict[Key, list[int]] = value  # type: ignore[assignment]
    if not differ:
        return "never differs", ""
    at_end = {key for key, steps in differ.items() if steps[-1] == n_resumed}
    seen = sorted(f"{kk}.{nn}" for kk, nn in at_end & compared)
    if seen:
        return "the test sees it", f"{len(seen)} compared at the end"
    if at_end:
        names = sorted(f"{kk}.{nn}" for kk, nn in at_end)
        return "budget only", ", ".join(names)
    last = max(steps[-1] for steps in differ.values())
    names = sorted({nn for _, nn in differ})
    return (
        "earlier steps only",
        f"steps 1 to {last} of {n_resumed}; in {names[:6]}"
        + (f" and {len(names) - 6} more" if len(names) > 6 else ""),
    )


def left_out(test_id: str, name: str) -> bool:
    """Is this run named in `skip=`? An entry is a variable's name, or
    `<part of the test's name>:<variable's name>`."""
    for entry in OPTIONS["skip"]:
        part, _, variable = entry.rpartition(":")
        if variable == name and part in test_id:
            return True
    return False


def study(test_id: str, make_model, dt, n_total, restart_dir, idx_b=None):
    """Stands in for `perfect_restart`. It records and never raises."""
    began = time.perf_counter()
    record: dict = {"test": test_id, "n_total": n_total}
    STUDIES[test_id] = record
    try:
        _study(record, make_model, dt, int(n_total), restart_dir, idx_b)
    except Exception as exc:
        record["error"] = describe(exc)
    record["seconds"] = time.perf_counter() - began
    progress(f"  {test_id}: {record['seconds']:.0f} s")


def _study(record, build_model, dt, n_total, restart_dir, idx_b):
    built: list[Model] = []

    def make_model(control):
        # Every model here is finalized before the next is built, but
        # the file a Discretization opens from a Path is closed by
        # nothing (finding 2.10), and with two such files still open a
        # later open of drb's parameters_dis_seg.nc does not return
        # (probe_open_hang below; found 2026-11-29 when this stand-in
        # hung in test_stream_temp). So: close them here.
        for model in built:
            for disc in model.discretizations.values():
                if disc.parameters is not None:
                    disc.parameters.close()
        built.clear()
        model = build_model(control)
        built.append(model)
        return model

    restart_dir = pl.Path(restart_dir)
    if idx_b is None:
        idx_b = n_total // 2
    n_resumed = n_total - idx_b
    record.update(idx_b=idx_b, n_resumed=n_resumed)

    # the continuous run; a copy of everything after step b - 1 (the
    # restart point, kept[0]) and after each later step
    kept: list[dict[Key, np.ndarray]] = []
    with make_model({}) as m_ac:
        compared: set[Key] = set()
        budget_keys: set[Key] = set()
        restart_names: dict[str, Key] = {}
        hook_classes: dict[str, type] = {}
        hook_keys: dict[str, list[str]] = {}
        for kk, proc in m_ac.model_dict.items():
            cls = type(proc)
            compared |= {(kk, nn) for nn in cls.get_var_names()}
            budget_keys |= {(kk, nn) for nn in cls.get_budget_var_names()}
            for nn in cls.get_restart_variables():
                restart_names.setdefault(nn, (kk, nn))
            hooks = proc.get_restart_state()
            compared |= {(kk, f"__{key}") for key in hooks}
            if hooks:
                hook_classes[kk] = cls
                hook_keys[kk] = list(hooks)
        m_ac.run(dt, np.int32(idx_b - 1))
        for _ in range(idx_b - 1, n_total):
            m_ac.step(dt)
            kept.append(copies(m_ac))

    # a -> b and the files, as the test does it
    with make_model({}) as m_ab:
        m_ab.run(dt, np.int32(idx_b))
        m_ab.write_restart(restart_dir)
        at_b = live(m_ab)
        record["stepping equals run() at b"] = not any(
            n_differ(at_b[key], ref) for key, ref in kept[0].items()
        )

    # the recipe unchanged, compared after every step
    note: dict = {}
    base = resumed_run(make_model, dt, restart_dir, idx_b, kept, note=note)
    record["start index is b"] = note.get("start_index") == idx_b
    record["unchanged"] = sort_run(base, n_resumed, compared)
    if base[0] == "ran":
        record["unchanged, by variable"] = {
            f"{kk}.{nn}": f"steps {steps[0]} to {steps[-1]}"
            for (kk, nn), steps in sorted(base[1].items())  # type: ignore
        }

    # at b: the warm model before the restore against after it
    equal_to_default = []
    sizes = {}
    for nn, key in restart_names.items():
        count = n_differ(note["before"][key], note["after"][key])
        sizes[nn] = (count, int(note["after"][key].size))
        if count == 0:
            equal_to_default.append(nn)
    record["restart variables"] = sizes
    record["equal to the default at b"] = sorted(equal_to_default)
    for kk in hook_classes:
        record.setdefault("hook arrays equal to the default at b", []).extend(
            f"{kk}.{nn[2:]}"
            for (pp, nn) in note["before"]
            if pp == kk
            and nn.startswith("__")
            and n_differ(note["before"][(pp, nn)], note["after"][(pp, nn)])
            == 0
        )

    # the atmosphere's state at b (17.2)
    for kk, nn in kept[0]:
        if nn == "transp_check":
            check = kept[0][(kk, "transp_check")]
            tmax_sum = kept[0][(kk, "tmax_sum")]
            transp_on = kept[0][(kk, "transp_on")]
            n_check = int(np.count_nonzero(check == 1))
            n_sum = int(np.count_nonzero((check == 1) & (tmax_sum > 0)))
            record["atmosphere at b"] = (
                f"of {check.size} HRUs: transp_check == 1 on {n_check}, "
                f"of them tmax_sum > 0 on {n_sum}; transp_on != 0 on "
                f"{int(np.count_nonzero(transp_on))}"
            )

    # one restart variable not restored, one run each
    if not OPTIONS["quick"]:
        by_kind: dict[str, list[str]] = collections.defaultdict(list)
        for nn in restart_names:
            if left_out(record["test"], nn):
                by_kind[f"no return in {LIMIT_SECONDS} s, left out"].append(nn)
                continue
            progress(f"    {record['test']}: without {nn}")
            faulthandler.dump_traceback_later(LIMIT_SECONDS, exit=True)
            try:
                outcome = resumed_run(
                    make_model, dt, restart_dir, idx_b, kept, skip_name=nn
                )
            finally:
                faulthandler.cancel_dump_traceback_later()
            kind, detail = sort_run(outcome, n_resumed, compared)
            by_kind[kind].append(f"{nn} ({detail})" if detail else nn)
        record["one variable not restored"] = dict(by_kind)

    # the hook arrays not restored (always: at most one run per test)
    if hook_classes:
        outcome = resumed_run(
            make_model,
            dt,
            restart_dir,
            idx_b,
            kept,
            skip_hooks=tuple(hook_classes.values()),
        )
        record["hook arrays not restored"] = sort_run(
            outcome, n_resumed, compared
        )
        one_by_one = {}
        for kk, cls in hook_classes.items():
            for key in hook_keys[kk]:
                outcome = resumed_run(
                    make_model,
                    dt,
                    restart_dir,
                    idx_b,
                    kept,
                    skip_hook_key=(cls, key),
                )
                one_by_one[f"{kk}.{key}"] = sort_run(
                    outcome, n_resumed, compared
                )
        record["one hook array not restored"] = one_by_one

    # 17.9: a restart written by a warm-started model, and resumed
    second = restart_dir / "confirm_17_second"
    n_middle = n_resumed // 2
    try:
        with make_model({"restart_read": restart_dir}) as m_bm:
            m_bm.run(dt, np.int32(n_middle))
            m_bm.write_restart(second)
        with make_model({"restart_read": second}) as m_mc:
            start = m_mc._start_index
            m_mc.run(dt, np.int32(n_total - start))
            now = live(m_mc)
            differ = sorted(
                f"{kk}.{nn}"
                for (kk, nn), ref in kept[-1].items()
                if n_differ(now[(kk, nn)], ref)
            )
        record["three segments"] = (
            f"second restart after step {idx_b + n_middle - 1}, resumed at "
            f"{start}; at the last step {len(differ)} variable(s) differ "
            f"from the continuous run (budget variables included)"
            + (f": {differ[:8]}" if differ else "")
        )
    except Exception as exc:
        record["three segments"] = f"raised: {describe(exc)}"

    # 17.8: the files of two write_restart calls in one directory
    both = restart_dir / "confirm_17_both"
    both.mkdir()
    for source in (restart_dir, second):
        for path in source.glob("*_restart_*.nc"):
            shutil.copy(path, both / path.name)
    names = sorted(pp.name for pp in both.glob("*.nc"))
    try:
        with make_model({"restart_read": both}) as m_two:
            result = f"no error; resumes at {m_two._start_index}"
    except Exception as exc:
        result = describe(exc)
    record["two writes, one directory"] = f"{names}: {result}"


class Recipe:
    """Puts `study` in place of `perfect_restart` in each test module
    that holds it, and counts outcomes."""

    def __init__(self, stand_in: bool = True) -> None:
        self.stand_in = stand_in
        self.outcomes: collections.Counter = collections.Counter()
        self.not_passed: list[str] = []

    def pytest_runtest_setup(self, item):
        if self.stand_in and hasattr(item.module, "perfect_restart"):
            item.module.perfect_restart = functools.partial(
                study, short_id(item.nodeid)
            )

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.outcome != "passed":
            self.outcomes[report.outcome] += 1
            if report.outcome != "passed":
                self.not_passed.append(short_id(report.nodeid))


def run(*args: str, plugin: Recipe | None = None) -> tuple[Recipe, str]:
    """pytest in this process, so a change made here is what it runs."""
    plugin = plugin or Recipe(stand_in=False)
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        run_pytest(
            [*args, "-q", "--rootdir", str(ROOT), "-p", "no:cacheprovider"],
            plugins=[plugin],
        )
    return plugin, text.getvalue()


def counts(tally: Recipe) -> str:
    return ", ".join(f"{vv} {kk}" for kk, vv in sorted(tally.outcomes.items()))


def probe_17_recipe(only: str | None):
    progress("the recipe, test by test:")
    args = [str(HARNESS_DIR / ff) for ff in RECIPE_FILES]
    if only:
        args += ["-k", only]
    # no capture: the progress lines and the watchdog's stack are seen
    tally, text = run(*args, "--capture=no", plugin=Recipe())
    print(
        f"pytest over {', '.join(RECIPE_FILES)} with `perfect_restart` "
        f"replaced: {counts(tally)}"
        + (f"; not passed: {tally.not_passed}" if tally.not_passed else "")
    )
    for test_id, record in STUDIES.items():
        print(f"\n== {test_id}")
        for key, value in record.items():
            if isinstance(value, dict):
                print(f"   {key}:")
                for kk, vv in value.items():
                    if isinstance(vv, list):
                        print(f"      {kk} ({len(vv)}):")
                        for row in vv:
                            print(f"         {row}")
                    else:
                        print(f"      {kk}: {vv}")
            else:
                print(f"   {key}: {value}")
    print()

    def tests_with(kind: str) -> dict[str, list[str]]:
        return {
            test_id: record["one variable not restored"][kind]
            for test_id, record in STUDIES.items()
            if kind in record.get("one variable not restored", {})
        }

    def total(found: dict[str, list[str]]) -> str:
        return (
            f"{sum(len(vv) for vv in found.values())} run(s) in "
            f"{len(found)} test(s)"
        )

    errors = {
        test_id: record["error"]
        for test_id, record in STUDIES.items()
        if "error" in record
    }
    if errors:
        report("17 recipe", None, f"the stand-in raised: {errors}")

    unchanged = {
        test_id: record["unchanged"]
        for test_id, record in STUDIES.items()
        if record.get("unchanged", ("never differs",))[0] != "never differs"
    }
    earlier = tests_with("earlier steps only")
    hooks = {
        test_id: record["hook arrays not restored"]
        for test_id, record in STUDIES.items()
        if "hook arrays not restored" in record
    }
    hooks_unseen = {
        test_id: value
        for test_id, value in hooks.items()
        if value[0] in ("earlier steps only", "never differs", "budget only")
    }
    report(
        "17.1",
        bool(earlier)
        or bool(hooks_unseen)
        or any(vv[0] == "earlier steps only" for vv in unchanged.values()),
        "a difference on resumed steps that is gone by the last step. "
        f"The recipe unchanged: {unchanged or 'no test differs at any step'}"
        f". One variable not restored: {total(earlier)}. The hook arrays "
        f"not restored: {hooks or 'no test has hook arrays'}",
    )

    never = tests_with("never differs")
    at_default = {
        test_id: record["equal to the default at b"]
        for test_id, record in STUDIES.items()
        if record.get("equal to the default at b")
    }
    report(
        "17.2",
        bool(never) if not OPTIONS["quick"] else bool(at_default),
        "a restart variable whose restore can be left out with no "
        f"difference on any resumed step: {total(never)}. Restart "
        "variables equal on every element to the warm model's value "
        "before the restore: "
        f"{ {kk: len(vv) for kk, vv in at_default.items()} }",
    )

    budget_only = tests_with("budget only")
    accum_runs = {
        test_id: [
            f"{kind}: {row}"
            for kind, rows in record["one variable not restored"].items()
            for row in rows
            if "_residual_accum" in row.split(" ")[0]
        ]
        for test_id, record in STUDIES.items()
        if "one variable not restored" in record
    }
    accum_runs = {kk: vv for kk, vv in accum_runs.items() if vv}
    report(
        "17.3",
        (
            bool(accum_runs)
            and all(
                not row.startswith(("the test sees it", "raises"))
                for rows in accum_runs.values()
                for row in rows
            )
        )
        if not OPTIONS["quick"]
        else None,
        "each `*_residual_accum` left unrestored, by test: "
        f"{accum_runs}. Runs where only a budget variable differs at the "
        f"last step: {total(budget_only)}",
    )

    segments = {
        test_id: record.get("three segments", "not run")
        for test_id, record in STUDIES.items()
    }
    report(
        "17.9 segments",
        None,
        f"a restart written by a warm-started model and resumed: {segments}",
    )
    two = {
        test_id: record.get("two writes, one directory", "not run")
        for test_id, record in STUDIES.items()
    }
    first = next(iter(two.values()), "no test ran")
    report(
        "17.8 two files",
        all("needs exactly one" in vv for vv in two.values()) and bool(two),
        f"the files of two write_restart calls in one directory, in "
        f"{len(two)} test(s); the first: {first}",
    )


# ---- 17.1, 17.11 item 2: the silo lengths of drb -------------------------


def probe_17_1_tau():
    root = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
    path = root / "drb_2yr" / "parameters_PRMSStreamTemp.nc"
    with xr.load_dataset(path) as ds:
        taus = {
            nn: ds[nn].values.astype(np.int64) for nn in ("gw_tau", "ss_tau")
        }
    notes = []
    for nn, tau in taus.items():
        values, number = np.unique(tau, return_counts=True)
        notes.append(
            f"{nn}: values {dict(zip(values.tolist(), number.tolist()))}"
            f" over {tau.size} segments; 60 is a multiple of tau on "
            f"{int(np.count_nonzero(60 % np.maximum(tau, 1) == 0))}, 30 on "
            f"{int(np.count_nonzero(30 % np.maximum(tau, 1) == 0))}; tau <= "
            f"60 (the silo has wrapped by step 60) on "
            f"{int(np.count_nonzero(tau <= 60))}, tau <= 30 on "
            f"{int(np.count_nonzero(tau <= 30))}"
        )
    report("17.1 tau", None, "; ".join(notes))


# ---- 17.4: the guard that cannot fail; the registry it walks -------------


def misplaced_flags(cls: type) -> list[str]:
    """A guard that can fail: restart=True on a field that is not a
    variable."""
    return [
        f"{nn} ({mm.kind})"
        for nn, mm in _resolved_fields(cls).items()
        if mm.restart and mm.kind not in ("variable", "budget_variable")
    ]


LONE_RUN = r"""
import json, sys
import pytest
from pws_phoenix.process import Process
class Seen:
    def __init__(self):
        self.after = {}
    def pytest_runtest_teardown(self, item):
        self.after[item.name] = sorted(Process._registry)
seen = Seen()
pytest.main(
    [sys.argv[1], "-q", "-p", "no:cacheprovider", "--rootdir", sys.argv[2]],
    plugins=[seen],
)
print("CONFIRM17 " + json.dumps(seen.after))
"""

WHOLE_PACKAGE = r"""
import importlib, json, pkgutil
import pws_phoenix
from pws_phoenix.process import Process, _resolved_fields
not_imported = []
for info in pkgutil.walk_packages(
    pws_phoenix.__path__, "pws_phoenix.", onerror=not_imported.append
):
    try:
        importlib.import_module(info.name)
    except Exception as exc:
        not_imported.append(f"{info.name}: {type(exc).__name__}")
rows = {}
dropped = []
for name, cls in Process._registry.items():
    restart = set(cls.get_restart_variables())
    rows[name] = [
        cls.__module__,
        bool(cls.state_groups),
        bool(cls.required_initial_state),
        len(restart),
        [
            f"{nn} ({mm.kind})"
            for nn, mm in _resolved_fields(cls).items()
            if mm.restart and mm.kind not in ("variable", "budget_variable")
        ],
    ]
    for base in cls.__mro__[1:]:
        if base is Process or not (
            isinstance(base, type) and issubclass(base, Process)
        ):
            continue
        lost = sorted(
            nn
            for nn in base.get_restart_variables()
            if nn not in base.get_budget_var_names()
            and nn in cls.get_var_names()
            and nn not in restart
        )
        if lost:
            dropped.append([name, base.__name__, lost])
print("CONFIRM17 " + json.dumps(
    {"rows": rows, "dropped": dropped, "not_imported": not_imported}
))
"""


def in_new_process(code: str, *args: str, limit: float | None = None):
    done = subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=limit,
    )
    for line in done.stdout.splitlines():
        if line.startswith("CONFIRM17 "):
            return json.loads(line[len("CONFIRM17 ") :])
    raise RuntimeError(
        f"no result line; exit code {done.returncode}; "
        f"{done.stderr.strip()[-300:]}"
    )


def probe_17_4_cannot_fail():
    name = "Confirm17FlagProbe"
    try:
        cls = type(
            name,
            (Process,),
            {
                "an_input": DataArrayMeta(
                    kind="input",
                    dims=("space",),
                    dtype=np.float64,
                    units="none",
                    restart=True,
                ),
                "a_parameter": DataArrayMeta(
                    kind="parameter",
                    dims=("space",),
                    dtype=np.float64,
                    units="none",
                    restart=True,
                ),
                "advance": lambda self: None,
                "calculate": lambda self, dt, time: None,
            },
        )
    except Exception as exc:
        report("17.4 cannot fail", False, f"the class: {describe(exc)}")
        return
    try:
        tally, _ = run(
            str(HARNESS_DIR / "test_restart.py")
            + "::test_flags_are_variables_only"
        )
        in_registry = Process._registry.get(name) is cls
        flagged = misplaced_flags(cls)
        restart_set = cls.get_restart_variables()
    finally:
        Process._registry.pop(name, None)
    report(
        "17.4 cannot fail",
        in_registry and bool(flagged) and set(tally.outcomes) == {"passed"},
        f"with a registered class (in the registry: {in_registry}) that "
        f"declares restart=True on {flagged}: its "
        f"get_restart_variables() is {restart_set}, and "
        f"test_flags_are_variables_only: {counts(tally)}"
        + (f"; not passed: {tally.not_passed}" if tally.not_passed else ""),
    )


def probe_17_4_registry():
    lone = in_new_process(
        LONE_RUN, str(HARNESS_DIR / "test_restart.py"), str(ROOT)
    )
    whole = in_new_process(WHOLE_PACKAGE)
    rows = whole["rows"]
    notes = []
    for test_name in (
        "test_state_groups_are_restart_variables",
        "test_flags_are_variables_only",
    ):
        seen = set(lone.get(test_name, []))
        absent = sorted(nn for nn in rows if nn not in seen)
        with_content = sorted(
            nn for nn in absent if rows[nn][1] or rows[nn][2] or rows[nn][3]
        )
        notes.append(
            f"after {test_name}: {len(seen)} classes in the registry, of "
            f"the package's {len(rows)} it lacks {len(absent)}; of those, "
            f"{len(with_content)} declare a state group, required state "
            f"or a restart variable: {with_content}"
        )
    flagged = {nn: row[4] for nn, row in rows.items() if row[4]}
    report(
        "17.4 registry",
        all("lacks 0;" not in note for note in notes),
        "`pytest tests/test_restart.py` alone, in a new process, against "
        "every module of the package imported in another: "
        + " | ".join(notes)
        + f". Modules that did not import: {whole['not_imported']}. "
        "restart=True on a field that is not a variable, over the "
        f"package's classes: {flagged or 'none'}",
    )
    report(
        "17.9 variants",
        None,
        "a restart flag of a base class that a subclass does not have on "
        f"the same variable (class, base, names): {whole['dropped']}",
    )
    names = (
        "PRMSRunoffNoDprst",
        "PRMSSoilzoneNoDprst",
        "PRMSGroundwaterNoDprst",
        "PRMSAtmosphereTranspFrost",
        "PRMSAtmosphereTranspFrostDyn",
        "PRMSStreamTempConstantShade",
        "PRMSStreamTempSegHumidity",
        "PRMSHydraulicGeometryFull",
        "PassThroughFlowNode",
        "ObsInFlowNode",
        "SourceSinkFlowNode",
        "StarfitSourceSinkFlowNode",
    )
    found = {}
    for nn in names:
        lines = []
        for ff in ALL_FILES:
            for number, line in enumerate(
                (HARNESS_DIR / ff).read_text().splitlines(), 1
            ):
                if nn in line and "import" not in line:
                    lines.append(f"{ff}:{number}")
        found[nn] = lines
    report(
        "17.9 classes",
        None,
        "lines of the five restart test files that name the class, "
        f"imports left out: {found}. Of the eight process classes, in "
        f"the package's registry: {[nn for nn in names if nn in rows]}",
    )


# ---- found on the way: an open that does not return ----------------------

OPEN_SEQUENCE = r"""
import json, sys
import netCDF4
path, sequence = sys.argv[1:3]
held = []
for letter in sequence:
    if letter == "o":
        held.append(netCDF4.Dataset(path))
    else:
        held.pop(0).close()
print("CONFIRM17 " + json.dumps("returned"))
"""


def probe_open_hang():
    """netCDF4 alone, no xarray and no pws_phoenix. `o` opens the file
    once more (read-only), `C` closes the oldest handle still open.
    Each sequence in its own process, 20 s."""
    import netCDF4

    root = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
    rows = []
    for name in ("parameters_dis_seg.nc", "parameters_dis_hru.nc"):
        for sequence in ("oCo", "ooCo", "oooCo", "oooo"):
            try:
                out = in_new_process(
                    OPEN_SEQUENCE,
                    str(root / "drb_2yr" / name),
                    sequence,
                    limit=20,
                )
            except subprocess.TimeoutExpired:
                out = "NO RETURN in 20 s"
            except Exception as exc:
                out = describe(exc)
            rows.append(f"{name} {sequence}: {out}")
    report(
        "2.10 open",
        any("NO RETURN" in row for row in rows),
        f"netCDF4 {netCDF4.__version__}, libnetcdf "
        f"{netCDF4.__netcdf4libversion__}, hdf5 "
        f"{netCDF4.__hdf5libversion__}: " + "; ".join(rows),
    )


def main() -> None:
    wanted = [ww for ww in sys.argv[1:] if ww != "quick" and "=" not in ww]
    OPTIONS["quick"] = "quick" in sys.argv[1:]
    for ww in sys.argv[1:]:
        if ww.startswith("skip="):
            OPTIONS["skip"] += ww.split("=", 1)[1].split(",")
    only = next(
        (ww.split("=", 1)[1] for ww in sys.argv[1:] if ww.startswith("only=")),
        None,
    )
    probes = {
        "probe_17_1_tau": probe_17_1_tau,
        "probe_17_4_cannot_fail": probe_17_4_cannot_fail,
        "probe_17_4_registry": probe_17_4_registry,
        "probe_open_hang": probe_open_hang,
        # last: the long one
        "probe_17_recipe": lambda: probe_17_recipe(only),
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
