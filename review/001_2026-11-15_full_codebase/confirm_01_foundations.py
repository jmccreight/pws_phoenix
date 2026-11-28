"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 1
(01_foundations.md). Each probe runs the case a finding describes and
prints what happened. It edits nothing and writes no file.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_01_foundations.py

Not probed here: 1.2 (withdrawn), 1.3 (run by JLM 2026-11-15), 1.7
(needs MPI; the message text is read), 1.14 (a docstring).
"""

import os

os.environ.setdefault("NUMBA_NRT_STATS", "1")

import traceback
import warnings

import numpy as np
import xarray as xr
from pws_phoenix import budget, units
from pws_phoenix.clock import Time
from pws_phoenix.model import Model
from pws_phoenix.process import DataArrayMeta, Process, _resolved_fields
from pws_phoenix.processes_concrete import Upper

N_SPACE = 4
N_TIME = 3
RESULTS: list[tuple[str, str]] = []


def report(finding: str, confirmed: bool | None, observed: str) -> None:
    verdict = {True: "CONFIRMED", False: "NOT CONFIRMED", None: "SEE OUTPUT"}
    RESULTS.append((finding, verdict[confirmed]))
    print(f"[{finding}] {verdict[confirmed]}: {observed}")


def describe(exc: BaseException) -> str:
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__module__}.{type(exc).__name__}: {first[:200]}"


def _meta(kind, units_key="inches", dtype=np.float64, **kw):
    return DataArrayMeta(
        kind=kind, dims=("space",), dtype=dtype, units=units_key, **kw
    )


def _times():
    return np.arange("2000-01-01", "2000-01-04", dtype="datetime64[D]")


def _inflow():
    return xr.DataArray(
        np.ones((N_TIME, N_SPACE)),
        dims=("time", "space"),
        coords={"time": _times(), "space": np.arange(N_SPACE)},
        attrs={"units": "inches"},
    )


def _bucket_class(name, budgets, extra=None):
    """A bucket process: storage += inflow - outflow."""

    def advance(self):
        self._refs["storage_prev"][:] = self._refs["storage"]

    def calculate(self, dt, time):
        rr = self._refs
        rr["outflow"][:] = rr["leak_coef"] * rr["storage_prev"]
        if "gain" in rr:
            rr["gain"][:] = 0.0
        rr["storage"][:] = rr["storage_prev"] + rr["inflow"] - rr["outflow"]
        rr["storage_change"][:] = rr["storage"] - rr["storage_prev"]

    body = {
        "leak_coef": _meta("parameter", "fraction"),
        "inflow": _meta("input"),
        "storage": _meta("variable", restart=True),
        "storage_prev": _meta("variable"),
        "outflow": _meta("variable"),
        "storage_change": _meta("variable"),
        "budgets": budgets,
        "advance": advance,
        "calculate": calculate,
    }
    body.update(extra or {})
    cls = type(Process)(name, (Process,), body)
    Process._registry.pop(name, None)
    return cls


def _bucket_model(cls, control, leak_attrs=None):
    params = xr.Dataset(
        {
            "leak_coef": (
                "space",
                np.full(N_SPACE, 0.5),
                leak_attrs or {"units": "fraction"},
            )
        }
    )
    entry = {
        "class": cls,
        "inflow": _inflow(),
        "parameters": params,
        "storage": xr.DataArray(
            np.ones(N_SPACE), dims=("space",), attrs={"units": "inches"}
        ),
    }
    return Model({"bucket": entry}, control), params


CLOSED = {
    "mass": {
        "inputs": ("inflow",),
        "outputs": ("outflow",),
        "storage_changes": ("storage_change",),
    }
}


def probe_1_1():
    """A second build from the same in-memory parameter and the same
    units_patch converts the parameter again."""
    cls = _bucket_class(
        "_Probe11", CLOSED, {"length": _meta("parameter", "inches")}
    )
    params = xr.Dataset(
        {
            "leak_coef": (
                "space",
                np.full(N_SPACE, 0.5),
                {"units": "fraction"},
            ),
            "length": ("space", np.ones(N_SPACE)),
        }
    )
    control = {"units": "convert", "units_patch": {"length": "feet"}}
    seen = []
    for _ in range(2):
        entry = {
            "class": cls,
            "inflow": _inflow(),
            "parameters": params,
            "storage": xr.DataArray(
                np.ones(N_SPACE), dims=("space",), attrs={"units": "inches"}
            ),
        }
        with Model({"bucket": entry}, dict(control)):
            pass
        seen.append(
            (float(params["length"].values[0]), params["length"].attrs)
        )
    report(
        "1.1",
        seen[0][0] == 12.0 and seen[1][0] == 144.0,
        f"1.0 feet; after build 1: {seen[0]}; after build 2: {seen[1]}",
    )


def probe_1_4():
    """An integer time axis reads as 1970; set_index(-1) selects the
    last time; an index past the end changes current_index first."""
    tt = Time(np.arange(5))
    tt.set_index(3)
    as_int = (tt.year, tt.month, tt.doy)
    report("1.4 integer axis", as_int == (1970, 1, 1), f"index 3 -> {as_int}")

    tt = Time(_times())
    tt.set_index(-1)
    report(
        "1.4 set_index(-1)",
        tt.current == _times()[-1],
        f"current = {tt.current}",
    )
    tt.set_index(0)
    try:
        tt.set_index(N_TIME)
        report("1.4 past the end", False, "no error")
    except Exception as exc:
        report(
            "1.4 past the end",
            isinstance(exc, IndexError) and tt.current_index == N_TIME,
            f"{describe(exc)}; current_index is now {tt.current_index}",
        )
    try:
        import cftime

        axis = np.array(
            [cftime.DatetimeNoLeap(2000, 1, dd) for dd in (1, 2, 3)]
        )
        Time(axis)
        report("1.4 cftime axis", False, "no error")
    except Exception as exc:
        report(
            "1.4 cftime axis",
            isinstance(exc, AttributeError),
            describe(exc),
        )


def probe_1_5():
    """inputs=() passes the declaration check; the first step raises
    KeyError 'inputs', with control['budget'] None too."""
    cls = _bucket_class(
        "_Probe15",
        {
            "mass": {
                "inputs": (),
                "outputs": ("outflow",),
                "storage_changes": ("storage_change",),
            }
        },
    )
    names = cls.get_budget_var_names()
    try:
        model, _ = _bucket_model(cls, {})
        with model:
            model.time.set_index(0)
            model.advance()
            model.calculate(np.float64(1.0))
        report("1.5", False, f"no error; generated {names}")
    except Exception as exc:
        report(
            "1.5",
            isinstance(exc, KeyError) and "inputs" in str(exc),
            f"declaration accepted ({names}); then {describe(exc)}",
        )


def probe_1_6():
    """A budget component that mixes a read-only array with a writable
    one (or float32, or 2-D) fails in numba at the first step."""
    out = np.zeros(N_SPACE)
    writable = np.ones(N_SPACE)
    read_only = np.ones(N_SPACE)
    read_only.flags.writeable = False
    cases = {
        "two writable (control case)": (writable, writable.copy()),
        "read-only + writable": (read_only, writable),
        "float32 + float64": (writable.astype(np.float32), writable),
        "2-D + 1-D": (np.ones((2, N_SPACE)), writable),
    }
    for label, terms in cases.items():
        try:
            budget._sum_terms(out, terms)
            observed, raised = f"no error, out = {out.tolist()}", False
        except Exception as exc:
            observed, raised = describe(exc), True
        expect = label != "two writable (control case)"
        report(f"1.6 kernel, {label}", raised == expect, observed)

    cls = _bucket_class(
        "_Probe16",
        {
            "mass": {
                "inputs": ("inflow", "gain"),
                "outputs": ("outflow",),
                "storage_changes": ("storage_change",),
            }
        },
        {"gain": _meta("variable")},
    )
    try:
        model, _ = _bucket_model(cls, {})
        with model:
            flags = {
                nn: bool(model.model_dict["bucket"]._refs[nn].flags.writeable)
                for nn in ("inflow", "gain")
            }
            model.time.set_index(0)
            model.advance()
            model.calculate(np.float64(1.0))
        report("1.6 Model, input + variable", False, f"no error; {flags}")
    except Exception as exc:
        report("1.6 Model, input + variable", None, describe(exc))
        traceback.print_exc(limit=3)

    # a parameter (frozen read-only at build) beside a variable
    cls = _bucket_class(
        "_Probe16b",
        {
            "mass": {
                "inputs": ("inflow",),
                "outputs": ("outflow", "loss"),
                "storage_changes": ("storage_change",),
            }
        },
        {"loss": _meta("parameter")},
    )
    params = xr.Dataset(
        {
            "leak_coef": ("space", np.full(N_SPACE, 0.5)),
            "loss": ("space", np.zeros(N_SPACE)),
        }
    )
    entry = {"class": cls, "inflow": _inflow(), "parameters": params}
    try:
        names = cls.get_budget_var_names()
        with Model({"bucket": entry}, {}) as model:
            flags = {
                nn: bool(model.model_dict["bucket"]._refs[nn].flags.writeable)
                for nn in ("outflow", "loss")
            }
            model.time.set_index(0)
            model.advance()
            model.calculate(np.float64(1.0))
        report("1.6 Model, variable + parameter", False, f"no error; {flags}")
    except Exception as exc:
        report(
            "1.6 Model, variable + parameter",
            type(exc).__name__ == "TypingError",
            f"declaration accepted ({len(names)} fields); writable: "
            f"{flags}; first step: {describe(exc)}",
        )


def probe_1_8():
    """A declaration with units outside the vocabulary, or a dtype
    outside _FILL_VALUE, is caught only late and by a bare KeyError."""
    try:
        units.same("mm", "inches")
        report("1.8 same('mm', 'inches')", False, "no error")
    except Exception as exc:
        report(
            "1.8 same('mm', 'inches')",
            isinstance(exc, KeyError),
            describe(exc),
        )
    try:
        units.conversion(
            "xx", {"units": "mm"}, "mm", "check", {}, context="probe"
        )
        report("1.8 declared mm, supplied mm", False, "no error")
    except Exception as exc:
        report(
            "1.8 declared mm, supplied mm",
            "supplied units" in str(exc),
            describe(exc),
        )
    cls = _bucket_class(
        "_Probe18", CLOSED, {"extra": _meta("variable", dtype=np.float32)}
    )
    try:
        model, _ = _bucket_model(cls, {})
        model.finalize()
        report("1.8 float32 variable", False, "the Model built")
    except Exception as exc:
        report(
            "1.8 float32 variable", isinstance(exc, KeyError), describe(exc)
        )
    cls = _bucket_class(
        "_Probe18b",
        CLOSED,
        {"inflow": _meta("mutable_input", restart=True)},
    )
    report(
        "1.8 restart=True on a mutable_input",
        "inflow" not in cls.get_restart_variables(),
        f"get_restart_variables() = {cls.get_restart_variables()}",
    )


def probe_1_9():
    """A second class of the same name replaces the first in the
    registry, with no message."""

    def make():
        class _Probe19(Process):
            def advance(self):
                pass

            def calculate(self, dt, time):
                pass

        return _Probe19

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = make()
        second = make()
    replaced = Process._registry["_Probe19"] is second and first is not second
    Process._registry.pop("_Probe19", None)
    report("1.9", replaced, "registry holds the second class; no warning")


def probe_1_10():
    """Upper._calculate allocates one array per call."""
    from numba.core.runtime import rtsys

    try:
        rtsys.memsys_enable_stats()
    except Exception as exc:
        print(f"    (memsys_enable_stats: {describe(exc)})")
    flow = np.zeros(N_SPACE)
    args = (flow, np.ones(N_SPACE), np.ones(N_SPACE), np.ones(N_SPACE))
    Upper._calculate(*args, np.float64(1.0))
    n_calls = 10
    before = rtsys.get_allocation_stats()
    for _ in range(n_calls):
        Upper._calculate(*args, np.float64(1.0))
    after = rtsys.get_allocation_stats()
    n_alloc = after.alloc - before.alloc

    # the same arguments through an element loop: what the call itself
    # costs (numba counts one allocation per array argument)
    import numba

    @numba.njit
    def _loop(flow, flow_previous, forcing_up, param_up_1, dt):
        for ii in range(flow.shape[0]):
            flow[ii] = (
                flow_previous[ii] * 0.95 + forcing_up[ii] * param_up_1[ii]
            )

    _loop(*args, np.float64(1.0))
    before = rtsys.get_allocation_stats()
    for _ in range(n_calls):
        _loop(*args, np.float64(1.0))
    after = rtsys.get_allocation_stats()
    n_loop = after.alloc - before.alloc
    report(
        "1.10",
        n_alloc - n_loop == n_calls,
        f"in {n_calls} calls: Upper._calculate {n_alloc} numba "
        f"allocations, an element loop on the same arguments {n_loop}",
    )


def probe_1_11():
    """_resolved_fields builds new objects on every call."""
    cls = _bucket_class("_Probe111", CLOSED)
    one, two = _resolved_fields(cls), _resolved_fields(cls)
    name = "_Probe111_mass_residual"
    report(
        "1.11",
        one is not two and one[name] is not two[name],
        f"two calls: same dict {one is two}; same generated "
        f"DataArrayMeta {one[name] is two[name]}",
    )


def probe_1_12():
    """The budget kernels have no on-disk cache; a process kernel has."""
    names = {
        "budget._sum_terms": type(budget._sum_terms._cache).__name__,
        "budget._balance": type(budget._balance._cache).__name__,
        "Upper._calculate": type(Upper._calculate._cache).__name__,
    }
    report(
        "1.12",
        names["budget._sum_terms"] == "NullCache"
        and names["budget._balance"] == "NullCache",
        f"{names}",
    )


def probe_1_13():
    """pint converts degF to degC without the option; the option
    changes a product with an absolute temperature from an error to a
    kelvin value."""
    import pint

    plain = pint.UnitRegistry()
    converted = plain.Quantity(50.0, "degF").to("degC").magnitude
    try:
        product = plain.Quantity(50.0, "degF") * 2.0
        plain_product = f"no error: {product}"
        plain_raises = False
    except Exception as exc:
        plain_product, plain_raises = describe(exc), True
    try:
        project = units.registry().Quantity(50.0, "degF") * 2.0
        project_product, project_raises = f"no error: {project}", False
    except Exception as exc:
        project_product, project_raises = describe(exc), True
    report(
        "1.13",
        abs(converted - 10.0) < 1e-9 and plain_raises and not project_raises,
        f"without the option: 50 degF -> {converted} degC; degF * 2: "
        f"{plain_product}. Project registry, degF * 2: {project_product}",
    )
    # a product of an absolute temperature with another quantity
    for label, reg in (("plain", plain), ("project", units.registry())):
        try:
            out = reg.Quantity(50.0, "degF") * reg.Quantity(2.0, "inch")
            observed = f"no error: {out}"
        except Exception as exc:
            observed = describe(exc)
        report(f"1.13 degF * inch, {label} registry", None, observed)


if __name__ == "__main__":
    for probe in (
        probe_1_1,
        probe_1_4,
        probe_1_5,
        probe_1_6,
        probe_1_8,
        probe_1_9,
        probe_1_10,
        probe_1_11,
        probe_1_12,
        probe_1_13,
    ):
        try:
            probe()
        except Exception as exc:
            report(f"{probe.__name__}", None, f"PROBE BROKE: {describe(exc)}")
            traceback.print_exc()
    print("\nSummary")
    for finding, verdict in RESULTS:
        print(f"  {finding}: {verdict}")
