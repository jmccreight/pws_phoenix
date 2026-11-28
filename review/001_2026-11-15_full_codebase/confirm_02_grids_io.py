"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 2
(02_grids_io.md). Each probe runs the case a finding describes and
prints what happened. Its files go in a temporary directory beside
this script, removed at the end; nothing else is written.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_02_grids_io.py

Not probed here: 2.4 and 2.8 (fixed), 2.5 and 2.12 (need MPI), 2.15
(docstrings).
"""

import gc
import pathlib as pl
import tempfile
import traceback
import warnings

import numpy as np
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.maps import Map, MapMPI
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
    return f"{type(exc).__module__}.{type(exc).__name__}: {first[:300]}"


def _meta(kind, units_key="inches", dtype=np.float64, **kw):
    return DataArrayMeta(
        kind=kind, dims=("space",), dtype=dtype, units=units_key, **kw
    )


def _times():
    return np.arange("2000-01-01", "2000-01-07", dtype="datetime64[D]")


def _inflow():
    """inflow on day index tt is tt + 1 at every location."""
    values = np.repeat(np.arange(1.0, N_TIME + 1)[:, None], N_SPACE, axis=1)
    return xr.DataArray(
        values,
        dims=("time", "space"),
        coords={"time": _times(), "space": np.arange(N_SPACE)},
        attrs={"units": "inches"},
    )


def _bucket_class(name, extra=None):
    """storage += inflow - outflow; echo = inflow."""

    def advance(self):
        self._refs["storage_prev"][:] = self._refs["storage"]

    def calculate(self, dt, time):
        rr = self._refs
        rr["outflow"][:] = rr["leak_coef"] * rr["storage_prev"]
        rr["storage"][:] = rr["storage_prev"] + rr["inflow"] - rr["outflow"]
        rr["echo"][:] = rr["inflow"]

    body = {
        "leak_coef": _meta("parameter", "fraction"),
        "inflow": _meta("input"),
        "storage": _meta("variable", restart=True),
        "storage_prev": _meta("variable"),
        "outflow": _meta("variable"),
        "echo": _meta("variable"),
        "advance": advance,
        "calculate": calculate,
    }
    body.update(extra or {})
    cls = type(Process)(name, (Process,), body)
    Process._registry.pop(name, None)
    return cls


BUCKET = _bucket_class("_Probe2Bucket")


def _params():
    return xr.Dataset({"leak_coef": ("space", np.full(N_SPACE, 0.5))})


def _entry(cls=BUCKET, **over):
    entry = {
        "class": cls,
        "inflow": _inflow(),
        "parameters": _params(),
        "storage": xr.DataArray(np.ones(N_SPACE), dims=("space",)),
    }
    entry.update(over)
    return entry


def _open_store(store):
    try:
        return xr.open_zarr(store, consolidated=False).load()
    except Exception:
        return xr.open_zarr(store).load()


def probe_2_1_and_2_13(tmp: pl.Path):
    """A warm-started serial run writes its output under the dates of
    the first days. Also 2.13: the zarr variables carry no attrs."""
    restart_dir = tmp / "restart_2_1"
    with Model({"bucket": _entry()}, {}) as model:
        model.run(DT, np.int32(3))
        model.write_restart(restart_dir)
    store = tmp / "warm.zarr"
    entry = _entry()
    del entry["storage"]
    control = {
        "restart_read": restart_dir,
        "output_var_names": ["echo"],
        "output_serial_zarr": store,
        "time_chunk_size": 2,
    }
    with Model({"bucket": entry}, control) as model:
        start = int(model.current_time_index[0])
        model.run(DT, np.int32(2))
        in_memory_attrs = dict(
            model.discretizations["space"].dataset["echo"].attrs
        )
    out = _open_store(store)
    labels = [str(tt)[:10] for tt in out["time"].values]
    echo = out["echo"].values[:, 0].tolist()
    report(
        "2.1",
        labels == ["2000-01-01", "2000-01-02"] and echo == [4.0, 5.0],
        f"resumed at index {start}, ran days 2000-01-04 and 2000-01-05 "
        f"(echo 4.0, 5.0); the store has time = {labels}, echo = {echo}",
    )
    report(
        "2.13",
        dict(out["echo"].attrs) == {} and "units" in in_memory_attrs,
        f"attrs in the grid dataset: {in_memory_attrs}; in the store: "
        f"{dict(out['echo'].attrs)}",
    )


def probe_2_2(tmp: pl.Path):
    """A run that stops on a chunk boundary and is never finalized
    leaves rows of 0.0 and gets no warning."""
    store = tmp / "stopped.zarr"
    control = {
        "output_var_names": ["echo"],
        "output_serial_zarr": store,
        "time_chunk_size": 2,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = Model({"bucket": _entry()}, control)
        for _ in range(4):
            model.step(DT)
        del model
        gc.collect()
    messages = [str(ww.message)[:80] for ww in caught]
    out = _open_store(store)
    echo = out["echo"].values[:, 0].tolist()
    report(
        "2.2",
        not messages and len(echo) == N_TIME and echo[4:] == [0.0, 0.0],
        f"4 of {N_TIME} steps, chunk size 2, no finalize: warnings "
        f"{messages}; the store has {out.sizes['time']} times, echo = {echo}",
    )


def probe_2_3():
    """The buffer a process holds for a kind='input' field is writable;
    the read-only flag is on the supplied array."""
    entry = _entry()
    with Model({"bucket": entry}, {}) as model:
        buffer = model.model_dict["bucket"]._refs["inflow"]
        model.step(DT)
        try:
            buffer[:] = 99.0
            wrote = "a write of 99.0 into it succeeded"
            ok = True
        except Exception as exc:
            wrote, ok = describe(exc), False
        flags = (
            bool(buffer.flags.writeable),
            bool(entry["inflow"].values.flags.writeable),
        )
    report(
        "2.3",
        ok and flags == (True, False),
        f"writable: the process's buffer {flags[0]}, the supplied array "
        f"{flags[1]}; {wrote}",
    )


def probe_2_6(tmp: pl.Path):
    """A parameter file with exactly one variable, given as a Path,
    raises 'declares parameter ... neither' for a parameter it holds."""
    path = tmp / "one_parameter.nc"
    _params().to_netcdf(path)
    try:
        with Model({"bucket": _entry(parameters=path)}, {}):
            pass
        report("2.6 one-variable parameter file", False, "the Model built")
    except Exception as exc:
        report(
            "2.6 one-variable parameter file",
            "leak_coef" in str(exc) and "neither" in str(exc),
            describe(exc),
        )
    # control case: the same file with a second variable
    path2 = tmp / "two_parameters.nc"
    params = _params()
    params["spare"] = ("space", np.zeros(N_SPACE))
    params.to_netcdf(path2)
    try:
        with Model({"bucket": _entry(parameters=path2)}, {}):
            pass
        report("2.6 control case, two variables", True, "the Model built")
    except Exception as exc:
        report("2.6 control case, two variables", False, describe(exc))


def probe_2_7():
    """topological_order checks nothing about the to-index values."""

    def order(values, **kw):
        ds = xr.Dataset({"tosegment": ("seg", np.asarray(values))})
        return Discretization(["seg"], parameters=ds, **kw)

    def run(label, expect, values, call=True, **kw):
        try:
            disc = order(values, **kw)
            got = disc.topological_order().tolist() if call else "built"
            observed, raised = f"no error, returns {got}", False
        except Exception as exc:
            observed, raised = describe(exc), True
        report(f"2.7 {label}", expect(observed, raised), observed)

    run(
        "control case [2, 3, 0]",
        lambda oo, rr: not rr,
        np.array([2, 3, 0]),
    )
    run(
        "a value larger than the grid, direct call",
        lambda oo, rr: not rr and "8" in oo,
        np.array([2, 3, 9, 0]),
    )
    run(
        "a value larger than the grid, through topo_order=",
        lambda oo, rr: rr,
        np.array([2, 3, 9, 0]),
        call=False,
        topo_order={"order": "tosegment"},
    )
    run(
        "unsigned with outlet 0",
        lambda oo, rr: None,
        np.array([2, 3, 0], dtype=np.uint32),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # [3.0, nan, 0.0]: element 0 flows to 2, element 2 is the
        # outlet. What element 1 does depends on the cast of nan:
        # 0 on arm64 (it then flows to element 0), the most negative
        # integer on x86-64 (it then is an outlet).
        run(
            "float with nan",
            lambda oo, rr: not rr,
            np.array([3.0, np.nan, 0.0]),
        )
    run(
        "a cycle",
        lambda oo, rr: rr and "tosegment" not in oo,
        np.array([2, 1]),
    )


def probe_2_9(tmp: pl.Path):
    """The one-step input buffer carries the first day's `time` as a
    scalar coordinate, has no attrs, and is float64 for an int field."""
    cls = _bucket_class(
        "_Probe29",
        {
            "count": DataArrayMeta(
                kind="input", dims=("space",), dtype=np.int64
            )
        },
    )
    count = xr.DataArray(
        np.ones((N_TIME, N_SPACE), dtype=np.int64),
        dims=("time", "space"),
        coords={"time": _times(), "space": np.arange(N_SPACE)},
    )
    restart_dir = tmp / "restart_2_9"
    with Model({"bucket": _entry(cls, count=count)}, {}) as model:
        model.run(DT, np.int32(3))
        ds = model.discretizations["space"].dataset
        coord = str(ds["inflow"].coords.get("time", "absent"))
        scalar_time = (
            str(ds["inflow"]["time"].values)[:10]
            if "time" in ds["inflow"].coords
            else "absent"
        )
        attrs = dict(ds["inflow"].attrs)
        count_dtype = str(ds["count"].dtype)
        model.write_restart(restart_dir)
    del coord
    report(
        "2.9 scalar time coordinate",
        scalar_time == "2000-01-01",
        f"after 3 steps, dataset['inflow'].time = {scalar_time}",
    )
    report(
        "2.9 attrs",
        "units" not in attrs,
        f"supplied attrs {{'units': 'inches'}}; in the grid dataset: {attrs}",
    )
    report(
        "2.9 integer input",
        count_dtype == "float64",
        f"declared and supplied int64; the buffer is {count_dtype}",
    )
    files = sorted(restart_dir.glob("*.nc"))
    with xr.open_dataset(files[0]) as rst:
        in_file = (
            str(rst["time"].values)[:10] if "time" in rst.coords else "absent"
        )
        state_time = str(rst.attrs.get("state_time"))[:10]
    report(
        "2.9 restart file",
        None,
        f"{files[0].name}: time coordinate = {in_file}, "
        f"attrs['state_time'] = {state_time}",
    )


def probe_2_10(tmp: pl.Path):
    """A Discretization built from a Path opens a file that
    Model.finalize does not close; topo_order writes into the caller's
    dataset."""
    path = tmp / "grid_parameters.nc"
    params = _params()
    params["spare"] = ("space", np.arange(float(N_SPACE)))
    params.to_netcdf(path)
    disc = Discretization(["space"], parameters=path)
    entry = _entry()
    del entry["parameters"]
    with Model({"bucket": entry}, {}, discretizations={"space": disc}):
        pass
    try:
        spare = disc.parameters["spare"].values.tolist()
        after, still_open = f"a first read of 'spare' gives {spare}", True
    except Exception as exc:
        after, still_open = describe(exc), False
    report(
        "2.10 file left open",
        still_open and not hasattr(disc, "close"),
        f"Discretization has close(): {hasattr(disc, 'close')}; after "
        f"Model.finalize(), {after}",
    )
    disc.parameters.close()

    ds = xr.Dataset(
        {
            "tosegment": ("seg", np.array([2, 3, 0])),
            "order": ("seg", np.array([9, 9, 9])),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Discretization(
            ["seg"], parameters=ds, topo_order={"order": "tosegment"}
        )
    report(
        "2.10 the caller's dataset is written",
        ds["order"].values.tolist() != [9, 9, 9],
        f"the caller's 'order' was [9, 9, 9], is now "
        f"{ds['order'].values.tolist()}; no warning",
    )


def _two_grid(maps, control=None):
    n_hru, n_seg = 4, 2
    times = _times()
    up_params = xr.Dataset(
        {
            "param_up_0": ("hru", np.ones(n_hru)),
            "param_up_1": (("month", "hru"), np.ones((12, n_hru))),
            "param_shared_name": ("hru", np.zeros(n_hru)),
        }
    )
    low_params = xr.Dataset(
        {
            "param_low_0": ("segment", np.ones(n_seg)),
            "param_shared_name": ("segment", np.zeros(n_seg)),
        }
    )
    process_dict = {
        "upper": {
            "class": Upper,
            "discretization": "hru",
            "parameters": up_params,
            "forcing_up": xr.DataArray(
                np.ones((N_TIME, n_hru)),
                dims=("time", "hru"),
                coords={"time": times},
            ),
            "flow": xr.DataArray(np.ones(n_hru), dims=("hru",)),
        },
        "lower": {
            "class": Lower,
            "discretization": "segment",
            "parameters": low_params,
            "forcing_low": xr.DataArray(
                np.ones((N_TIME, n_seg)),
                dims=("time", "segment"),
                coords={"time": times},
            ),
            "storage": xr.DataArray(np.ones(n_seg), dims=("segment",)),
        },
    }
    return Model(process_dict, control or {}, maps=maps)


WEIGHTS = np.array([[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]])


def probe_2_11():
    """A MapMPI given to the serial Model raises an AttributeError
    that names neither the Map nor the fix."""
    maps = {
        "hru_to_seg": MapMPI(
            weights=WEIGHTS, grid={"hru": "segment"}, variable={"flow": "flow"}
        )
    }
    try:
        with _two_grid(maps):
            pass
        report("2.11", False, "the Model built")
    except Exception as exc:
        report(
            "2.11",
            isinstance(exc, AttributeError) and "_local" in str(exc),
            describe(exc),
        )


def probe_2_14(tmp: pl.Path):
    """time_chunk_size=0 fails at the first step; a Map source
    variable that is not 1-D fails at the first apply."""
    store = tmp / "chunk0.zarr"
    control = {
        "output_var_names": ["echo"],
        "output_serial_zarr": store,
        "time_chunk_size": 0,
    }
    stage = "build"
    try:
        model = Model({"bucket": _entry()}, control)
        stage = "first step"
        model.step(DT)
        report("2.14 time_chunk_size=0", False, "no error")
    except Exception as exc:
        report(
            "2.14 time_chunk_size=0",
            isinstance(exc, ZeroDivisionError) and stage == "first step",
            f"at the {stage}: {describe(exc)}; the store exists: "
            f"{store.exists()}",
        )

    maps = {
        "hru_to_seg": Map(
            weights=WEIGHTS,
            grid={"hru": "segment"},
            variable={"param_up_1": "flow"},
        )
    }
    stage = "build"
    try:
        with _two_grid(maps) as model:
            stage = "first step"
            model.step(DT)
        report("2.14 Map source on (month, hru)", False, "no error")
    except Exception as exc:
        report(
            "2.14 Map source on (month, hru)",
            stage == "first step" and type(exc).__name__ == "TypingError",
            f"at the {stage}: {describe(exc)}",
        )


if __name__ == "__main__":
    here = pl.Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(dir=here, prefix="confirm_02_") as dd:
        tmp = pl.Path(dd)
        for probe, needs_tmp in (
            (probe_2_1_and_2_13, True),
            (probe_2_2, True),
            (probe_2_3, False),
            (probe_2_6, True),
            (probe_2_7, False),
            (probe_2_9, True),
            (probe_2_10, True),
            (probe_2_11, False),
            (probe_2_14, True),
        ):
            try:
                probe(tmp) if needs_tmp else probe()
            except Exception as exc:
                report(probe.__name__, None, f"PROBE BROKE: {describe(exc)}")
                traceback.print_exc()
        gc.collect()
    print("\nSummary")
    for finding, verdict in RESULTS:
        print(f"  {finding}: {verdict}")
