"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 3
(03_model.md), the SERIAL cases. Each probe runs the case a finding
describes and prints what happened. Its files go in a temporary
directory beside this script, removed at the end.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_03_model_serial.py

Not probed here: everything that needs MPI (3.6, 3.7, 3.9, 3.10,
3.13, 3.14, 3.19, 3.20, the MPI halves of 3.1, 3.8, 3.11, 3.17), 3.15
(three grids; the check is absent by reading), the order of closes
in 3.21, 3.23 and 3.24 (reading).
"""

import pathlib as pl
import tempfile
import traceback
import warnings

import numpy as np
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.maps import Map
from pws_phoenix.model import Model
from pws_phoenix.process import DataArrayMeta, Process
from pws_phoenix.processes_concrete import Lower, Upper

N_SPACE = 4
N_TIME = 6
DT = np.float64(1.0)
RESULTS: list[tuple[str, str]] = []


def report(finding: str, confirmed: bool | None, observed: str) -> None:
    verdict = {True: "CONFIRMED", False: "NOT CONFIRMED", None: "SEE OUTPUT"}
    RESULTS.append((finding, verdict[confirmed]))
    print(f"[{finding}] {verdict[confirmed]}: {observed}")


def describe(exc: BaseException) -> str:
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__module__}.{type(exc).__name__}: {first[:320]}"


def attempt(func, strict=True):
    """(result, None) or (None, the exception). With `strict`, a
    warning is an error (not used where a netCDF file is written: the
    first import of netCDF4 warns about numpy's binary interface)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error" if strict else "default")
            return func(), None
    except Exception as exc:
        return None, exc


def _meta(kind, units_key="inches", dim="space", dtype=np.float64, **kw):
    return DataArrayMeta(
        kind=kind, dims=(dim,), dtype=dtype, units=units_key, **kw
    )


def _times(start="2000-01-01", n_time=N_TIME):
    first = np.datetime64(start)
    return first + np.arange(n_time).astype("timedelta64[D]")


def _series(value=None, dim="space", n_space=N_SPACE, **kw):
    """(time, dim) input; by default the value on day index tt is tt + 1."""
    times = _times(**kw)
    if value is None:
        values = np.repeat(
            np.arange(1.0, len(times) + 1)[:, None], n_space, axis=1
        )
    else:
        values = np.full((len(times), n_space), value)
    return xr.DataArray(
        values,
        dims=("time", dim),
        coords={"time": times},
        attrs={"units": "inches"},
    )


def _bucket_class(name, dim="space", extra=None):
    """storage += inflow - outflow; each `echo_<x>` copies field <x>."""

    def advance(self):
        self._refs["storage_prev"][:] = self._refs["storage"]

    def calculate(self, dt, time):
        rr = self._refs
        rr["outflow"][:] = rr["leak_coef"] * rr["storage_prev"]
        rr["storage"][:] = rr["storage_prev"] + rr["inflow"] - rr["outflow"]
        for nn in rr:
            if nn.startswith("echo_"):
                rr[nn][:] = rr[nn[5:]]

    body = {
        "leak_coef": _meta("parameter", "fraction", dim),
        "inflow": _meta("input", dim=dim),
        "storage": _meta("variable", dim=dim, restart=True),
        "storage_prev": _meta("variable", dim=dim),
        "outflow": _meta("variable", dim=dim),
        "echo_inflow": _meta("variable", dim=dim),
        "advance": advance,
        "calculate": calculate,
    }
    body.update(extra or {})
    cls = type(Process)(name, (Process,), body)
    Process._registry.pop(name, None)
    return cls


BUCKET = _bucket_class("_Probe3Bucket")


def _params(dim="space", n_space=N_SPACE):
    return xr.Dataset(
        {"leak_coef": (dim, np.full(n_space, 0.5), {"units": "fraction"})}
    )


def _entry(cls=BUCKET, **over):
    entry = {
        "class": cls,
        "inflow": _series(),
        "parameters": _params(),
        "storage": xr.DataArray(
            np.ones(N_SPACE), dims=("space",), attrs={"units": "inches"}
        ),
    }
    entry.update(over)
    return {kk: vv for kk, vv in entry.items() if vv is not None}


def probe_3_1():
    """A supplied parameter's dims are not compared with its
    declaration (serial)."""
    n_hru = 12
    # right[month, hru] = 100 * month + hru; supplied transposed and
    # labelled ("space", "month")
    right = 100.0 * np.arange(12)[:, None] + np.arange(n_hru)[None, :]
    params = xr.Dataset(
        {
            "param_up_0": ("space", np.ones(n_hru)),
            "param_up_1": (("space", "month"), right.T.copy()),
            "param_shared_name": ("space", np.zeros(n_hru)),
        }
    )
    entry = {
        "class": Upper,
        "parameters": params,
        "forcing_up": _series(1.0, n_space=n_hru),
        "flow": xr.DataArray(np.zeros(n_hru), dims=("space",)),
    }

    def run():
        with Model({"upper": entry}, {}) as model:
            model.step(DT)
            ds = model.discretizations["space"].dataset
            return ds["param_up_1"].dims, ds["flow"].values[:4].tolist()

    got, exc = attempt(run)
    report(
        "3.1 (space, month) for a field declared (month, space)",
        exc is None and got[1] == [0.0, 100.0, 200.0, 300.0],
        describe(exc)
        if exc
        else f"built and ran; dataset dims {got[0]}; January flow of hrus "
        f"0-3 = {got[1]} (the January row is [0.0, 1.0, 2.0, 3.0])",
    )

    params = _params()
    params["leak_coef"] = ("nhm_id", np.full(N_SPACE, 0.5))

    def run2():
        with Model({"bucket": _entry(parameters=params)}, {}) as model:
            ds = model.discretizations["space"].dataset
            return dict(ds.sizes), ds["leak_coef"].dims

    got, exc = attempt(run2)
    report(
        "3.1 a parameter on another dim of the same length",
        exc is None,
        describe(exc)
        if exc
        else f"built; the grid dataset's sizes {got[0]}, leak_coef on {got[1]}",
    )


def probe_3_2():
    """No input's time axis is compared with the clock's."""
    cls = _bucket_class(
        "_Probe32",
        extra={"tmax": _meta("input"), "echo_tmax": _meta("variable")},
    )

    def run(tmax, n_steps):
        with Model({"bucket": _entry(cls, tmax=tmax)}, {}) as model:
            model.run(DT, np.int32(n_steps))
            return str(model.times.values[0])[:10]

    got, exc = attempt(lambda: run(_series(start="2001-01-01"), N_TIME))
    report(
        "3.2 a second input that starts a year later",
        exc is None,
        describe(exc)
        if exc
        else f"built and ran {N_TIME} steps; the clock starts {got}, "
        "tmax starts 2001-01-01",
    )
    got, exc = attempt(lambda: run(_series(n_time=3), N_TIME))
    report(
        "3.2 a shorter second input",
        isinstance(exc, IndexError),
        describe(exc) if exc else "no error",
    )


def probe_3_3():
    """xarray aligns an assigned array by label: differing labels on
    the grid dim give a new array of nan."""
    params = _params().assign_coords(space=[101, 102, 103, 104])
    inflow = _series().assign_coords(space=np.arange(N_SPACE))

    def run():
        entry = _entry(parameters=params, inflow=inflow)
        with Model({"bucket": entry}, {}) as model:
            proc = model.model_dict["bucket"]
            held = proc._refs["inflow"]
            served = model.inputs_dict["inflow"]._current
            model.step(DT)
            return (
                held is served,
                held.tolist(),
                served.tolist(),
                proc._refs["storage"].tolist(),
            )

    got, exc = attempt(run)
    report(
        "3.3",
        exc is None and not got[0] and bool(np.isnan(got[1]).all()),
        describe(exc)
        if exc
        else f"no error; the process's buffer is the Input's buffer: "
        f"{got[0]}; after one step the process's inflow = {got[1]}, the "
        f"Input's = {got[2]}, storage = {got[3]}",
    )


def probe_3_4(tmp: pl.Path):
    """write_restart before the first step stamps times[0]; a warm
    start from it skips day 0."""
    restart_dir = tmp / "restart_3_4"

    def run():
        with Model({"bucket": _entry()}, {}) as model:
            model.write_restart(restart_dir)
        names = [ff.name for ff in sorted(restart_dir.glob("*.nc"))]
        control = {"restart_read": restart_dir}
        with Model({"bucket": _entry(storage=None)}, control) as model:
            return names, int(model._start_index)

    got, exc = attempt(run, strict=False)
    report(
        "3.4",
        exc is None and got[1] == 1,
        describe(exc)
        if exc
        else f"no step taken; file {got[0]}; a model warm-started from it "
        f"resumes at index {got[1]}",
    )


def probe_3_5(tmp: pl.Path):
    """Python-attribute restart state written under one process name
    is skipped, without a message, by a model that names the process
    otherwise."""

    def get_restart_state(self):
        return {"count": np.array([7.0])}

    def set_restart_state(self, state):
        self.restored = sorted(state)

    cls = _bucket_class(
        "_Probe35",
        extra={
            "get_restart_state": get_restart_state,
            "set_restart_state": set_restart_state,
        },
    )
    restart_dir = tmp / "restart_3_5"
    with Model({"written_as": _entry(cls)}, {}) as model:
        model.run(DT, np.int32(2))
        model.write_restart(restart_dir)
    with xr.open_dataset(next(restart_dir.glob("*.nc"))) as rst:
        in_file = sorted(rst.data_vars)

    def read(key):
        control = {"restart_read": restart_dir}
        with Model({key: _entry(cls, storage=None)}, control) as model:
            return getattr(model.model_dict[key], "restored", None)

    same, exc_same = attempt(lambda: read("written_as"))
    other, exc_other = attempt(lambda: read("read_as"))
    report(
        "3.5",
        exc_other is None and other is None and same == ["count"],
        f"the file holds {in_file}; read under the same name: "
        f"set_restart_state got {same if exc_same is None else describe(exc_same)}; "
        f"read under another name: "
        f"{'never called, no message' if exc_other is None and other is None else (other if exc_other is None else describe(exc_other))}",
    )


def probe_3_8():
    """Supplied initial state is not checked for its extent (serial)."""

    def run(state):
        with Model({"bucket": _entry(storage=state)}, {}) as model:
            return model.model_dict["bucket"]._refs["storage"].tolist()

    cases = {
        "length 1": xr.DataArray(np.array([5.0]), dims=("space",)),
        "a 0-d array": xr.DataArray(5.0),
        "length 3 for 4": xr.DataArray(np.ones(3), dims=("space",)),
    }
    for label, state in cases.items():
        got, exc = attempt(lambda state=state: run(state))
        expect_error = label == "length 3 for 4"
        report(
            f"3.8 supplied state, {label}",
            (exc is not None) == expect_error,
            describe(exc) if exc else f"built; storage = {got}",
        )


def probe_3_11():
    """An unused key in a process entry gives no message; a supplied
    input takes the place of a producer's variable when its consumer
    is listed first."""
    got, exc = attempt(
        lambda: Model({"bucket": _entry(storge=np.ones(N_SPACE))}, {})
    )
    report(
        "3.11 a misspelled key ('storge')",
        exc is None,
        describe(exc) if exc else "built, no message",
    )
    if got is not None:
        got.finalize()

    def run_nonrestart():
        entry = _entry(
            outflow=xr.DataArray(np.full(N_SPACE, 9.0), dims="space")
        )
        with Model({"bucket": entry}, {}) as model:
            return model.model_dict["bucket"]._refs["outflow"].tolist()

    got, exc = attempt(run_nonrestart)
    report(
        "3.11 a value for a variable without restart=True",
        exc is None and 9.0 not in got,
        describe(exc) if exc else f"built, no message; outflow = {got}",
    )

    def entries():
        params = xr.Dataset(
            {
                "param_up_0": ("space", np.ones(N_SPACE)),
                "param_up_1": (("month", "space"), np.ones((12, N_SPACE))),
                "param_low_0": ("space", np.ones(N_SPACE)),
                "param_shared_name": ("space", np.zeros(N_SPACE)),
            }
        )
        upper = {
            "class": Upper,
            "parameters": params,
            "forcing_up": _series(1.0),
            "flow": xr.DataArray(np.zeros(N_SPACE), dims=("space",)),
        }
        lower = {
            "class": Lower,
            "parameters": params,
            "forcing_low": _series(1.0),
            "storage": xr.DataArray(np.zeros(N_SPACE), dims=("space",)),
            "flow": _series(777.0),
        }
        return upper, lower

    def run_order(lower_first):
        upper, lower = entries()
        process_dict = (
            {"lower": lower, "upper": upper}
            if lower_first
            else {"upper": upper, "lower": lower}
        )
        seen = []
        with Model(process_dict, {}) as model:
            low = model.model_dict["lower"]
            real_calculate = low.calculate

            def spy(dt, time):
                seen.append(float(low._refs["flow"][0]))
                real_calculate(dt, time)

            low.calculate = spy
            model.run(DT, np.int32(2))
            return (
                "flow" in model.inputs_dict,
                seen,
                model.model_dict["upper"]._refs["flow"] is low._refs["flow"],
            )

    for lower_first in (True, False):
        got, exc = attempt(
            lambda lower_first=lower_first: run_order(lower_first)
        )
        label = (
            "consumer listed first" if lower_first else "producer listed first"
        )
        report(
            f"3.11 supplied 'flow' = 777, {label}",
            None,
            describe(exc)
            if exc
            else f"'flow' is an Input: {got[0]}; the flow Lower read at "
            f"steps 1, 2: {got[1]}; Upper writes the same array: {got[2]}",
        )


def probe_3_12():
    """A key of control the Model does not know is ignored."""
    control = {"restart_reed": "nowhere", "budgets": "error", "unit": "check"}
    got, exc = attempt(lambda: Model({"bucket": _entry()}, control))
    report(
        "3.12 unknown keys",
        exc is None,
        describe(exc) if exc else f"built, no message, with {sorted(control)}",
    )
    if got is not None:
        got.finalize()
    control = {"units": "check", "units_patch": {"no_such_array": "feet"}}
    got, exc = attempt(lambda: Model({"bucket": _entry()}, control))
    report(
        "3.12 a units_patch name that matches nothing",
        exc is None,
        describe(exc) if exc else "built, no message",
    )
    if got is not None:
        got.finalize()


def probe_3_16():
    """Under units 'check' a second declarer's units for a parameter
    are not read."""
    first = _bucket_class("_Probe316a")
    second = _bucket_class(
        "_Probe316b", extra={"leak_coef": _meta("parameter", "inches")}
    )
    process_dict = {"first": _entry(first), "second": _entry(second)}
    got, exc = attempt(lambda: Model(process_dict, {"units": "check"}))
    report(
        "3.16 leak_coef declared 'fraction' and 'inches' on one grid",
        exc is None,
        describe(exc) if exc else "built under units 'check', no message",
    )
    if got is not None:
        got.finalize()


def probe_3_17():
    """The serial Model accepts a parameter declared on model time."""
    cls = _bucket_class(
        "_Probe317",
        extra={
            "on_time": DataArrayMeta(
                kind="parameter",
                dims=("time", "space"),
                dtype=np.float64,
                units="inches",
            )
        },
    )
    params = _params()
    params["on_time"] = _series()

    def run():
        with Model({"bucket": _entry(cls, parameters=params)}, {}) as model:
            ds = model.discretizations["space"].dataset
            return ds["on_time"].shape

    got, exc = attempt(run)
    report(
        "3.17 a parameter on ('time', 'space'), serial",
        exc is None,
        describe(exc) if exc else f"built; resident with shape {got}",
    )


def probe_3_18():
    """An input of one name supplied on two grids: the error blames
    the second grid's array, which is correct."""
    on_hru = _bucket_class("_Probe318hru", dim="hru")
    on_seg = _bucket_class("_Probe318seg", dim="segment")

    def entry(cls, dim, n_space):
        return {
            "class": cls,
            "discretization": dim,
            "inflow": _series(dim=dim, n_space=n_space),
            "parameters": _params(dim, n_space),
            "storage": xr.DataArray(np.ones(n_space), dims=(dim,)),
        }

    process_dict = {
        "on_hru": entry(on_hru, "hru", 4),
        "on_seg": entry(on_seg, "segment", 2),
    }
    got, exc = attempt(lambda: Model(process_dict, {}))
    report(
        "3.18",
        exc is not None and "arrives on dims ('hru',)" in str(exc),
        describe(exc) if exc else "built",
    )
    if got is not None:
        got.finalize()


def probe_3_22(tmp: pl.Path):
    """Arguments that are not validated fail late."""
    path = tmp / "params.nc"
    params = _params()
    params["spare"] = ("space", np.zeros(N_SPACE))
    params.to_netcdf(path)
    got, exc = attempt(
        lambda: Model({"bucket": _entry(parameters=str(path))}, {})
    )
    report(
        "3.22 a file given as str",
        exc is not None,
        describe(exc) if exc else "built",
    )

    got, exc = attempt(lambda: Model({"bucket": _entry("_Probe3Bucket")}, {}))
    report(
        "3.22 a class given by its name",
        isinstance(exc, AttributeError),
        describe(exc) if exc else "built",
    )

    def two_grid():
        n_hru, n_seg = 4, 2
        up_params = xr.Dataset(
            {
                "param_up_0": ("hru", np.ones(n_hru)),
                "param_up_1": (("month", "hru"), np.ones((12, n_hru))),
                "param_shared_name": ("hru", np.zeros(n_hru)),
            }
        )
        low_params = xr.Dataset(
            {
                "param_low_0": ("nsegment", np.ones(n_seg)),
                "param_shared_name": ("nsegment", np.zeros(n_seg)),
            }
        )
        process_dict = {
            "upper": {
                "class": Upper,
                "discretization": "hru",
                "parameters": up_params,
                "forcing_up": _series(1.0, dim="hru", n_space=n_hru),
                "flow": xr.DataArray(np.ones(n_hru), dims=("hru",)),
            },
            "lower": {
                "class": Lower,
                "discretization": "segment",
                "parameters": low_params,
                "forcing_low": _series(1.0, dim="nsegment", n_space=n_seg),
                "storage": xr.DataArray(np.ones(n_seg), dims=("nsegment",)),
            },
        }
        maps = {
            "hru_to_seg": Map(
                weights=np.array([[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]]),
                grid={"hru": "segment"},
                variable={"flow": "flow"},
            )
        }
        return Model(
            process_dict,
            {},
            maps=maps,
            discretizations={"segment": Discretization(["nsegment"])},
        )

    got, exc = attempt(two_grid)
    report(
        "3.22 Discretization(['nsegment']) under the key 'segment'",
        exc is not None and "None" in str(exc),
        describe(exc)
        if exc
        else "built; the segment grid's dataset has sizes "
        f"{dict(got.discretizations['segment'].dataset.sizes)}, 'flow' on "
        f"{got.discretizations['segment'].dataset['flow'].dims}",
    )
    if got is not None:
        got.finalize()

    lone = type(Process)(
        "_Probe322lone",
        (Process,),
        {
            "level": _meta("variable"),
            "advance": lambda self: None,
            "calculate": lambda self, dt, time: None,
        },
    )
    Process._registry.pop("_Probe322lone", None)
    got, exc = attempt(lambda: Model({"lone": {"class": lone}}, {}))
    report(
        "3.22 a process with no parameter and no input",
        isinstance(exc, KeyError),
        describe(exc) if exc else "built",
    )

    restart_dir = tmp / "restart_3_22"
    with Model({"bucket": _entry()}, {}) as model:
        model.run(DT, np.int32(2))
        model.write_restart(restart_dir)
        model.run(DT, np.int32(1))
        model.write_restart(restart_dir)
    names = [ff.name for ff in sorted(restart_dir.glob("*.nc"))]
    got, exc = attempt(
        lambda: Model(
            {"bucket": _entry(storage=None)}, {"restart_read": restart_dir}
        )
    )
    report(
        "3.22 two writes of a restart to one directory",
        exc is not None,
        f"files {names}; the read: {describe(exc) if exc else 'built'}",
    )
    if got is not None:
        got.finalize()


if __name__ == "__main__":
    here = pl.Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(dir=here, prefix="confirm_03_") as dd:
        tmp = pl.Path(dd)
        for probe, needs_tmp in (
            (probe_3_1, False),
            (probe_3_2, False),
            (probe_3_3, False),
            (probe_3_4, True),
            (probe_3_5, True),
            (probe_3_8, False),
            (probe_3_11, False),
            (probe_3_12, False),
            (probe_3_16, False),
            (probe_3_17, False),
            (probe_3_18, False),
            (probe_3_22, True),
        ):
            try:
                probe(tmp) if needs_tmp else probe()
            except Exception as exc:
                report(probe.__name__, None, f"PROBE BROKE: {describe(exc)}")
                traceback.print_exc()
    print("\nSummary")
    for finding, verdict in RESULTS:
        print(f"  {finding}: {verdict}")
