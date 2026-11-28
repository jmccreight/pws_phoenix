"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 6
(06_starfit.md). Each probe runs the case a finding describes and
prints what happened.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_06_starfit.py

The cases use three reservoirs of the STARFIT test data (the first
three of the tests' subset) as isolated outlets, 10 days. 6.1 writes
restart files to a temporary directory beside this script, removed at
the end. pywatershed is imported from the clone beside this
repository for 6.2, 6.3 and 6.4.

Not probed here: 6.7 and 6.10 (reading).
"""

import os
import pathlib as pl
import sys
import tempfile
import warnings

import numba
import numpy as np
import pandas as pd
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.flow_graph import make_flow_graph
from pws_phoenix.hydrology.pass_through_flow_node import PassThroughFlowNode
from pws_phoenix.hydrology.starfit_daily_flow_node import StarfitDailyFlowNode
from pws_phoenix.hydrology.starfit_flow_node import (
    StarfitFlowNode,
    nor_midpoint_initial_storage,
)
from pws_phoenix.hydrology.starfit_source_sink_flow_node import (
    StarfitSourceSinkFlowNode,
)
from pws_phoenix.model import Model
from pws_phoenix.process import Process, _resolved_fields

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
PARAM_FILE = DATA / "starfit" / "starfit_original_parameters.nc"
INFLOW_FILE = DATA / "starfit" / "lake_inflow.nc"

DT = np.float64(86400.0)
INDS = [0, 1, 2]
N_RES = 3
N_DAYS = 10
CMS_TO_CFS = 35.314666721489
RESULTS: list[tuple[str, str]] = []
_COUNT = [0]

with xr.load_dataset(PARAM_FILE) as _ds:
    SUB = _ds.isel(nreservoirs=INDS).load()
# the tests' data preparation: a nan mean flow takes inflow_mean
_obs = SUB["Obs_MEANFLOW_CUMECS"].values
_obs[np.isnan(_obs)] = SUB["inflow_mean"].values[np.isnan(_obs)]
with xr.load_dataset(INFLOW_FILE) as _ds:
    _inflow_da = _ds["lake_inflow"].isel(grand_id=INDS, time=slice(0, N_DAYS))
    INFLOW = _inflow_da.values.astype(np.float64)  # (time, reservoir) m3/s
    TIMES = _inflow_da["time"].values
PARAM_NAMES = [
    nn for nn, mm in StarfitFlowNode.fields.items() if mm.kind == "parameter"
]


def report(finding: str, confirmed: bool | None, observed: str) -> None:
    verdict = {True: "CONFIRMED", False: "NOT CONFIRMED", None: "SEE OUTPUT"}
    RESULTS.append((finding, verdict[confirmed]))
    print(f"[{finding}] {verdict[confirmed]}: {observed}", flush=True)


def describe(exc: BaseException | None) -> str:
    if exc is None:
        return "no error"
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__module__}.{type(exc).__name__}: {first[:320]}"


def attempt(func):
    try:
        return func(), None
    except Exception as exc:
        return None, exc


def fmt(values) -> str:
    return np.array2string(np.asarray(values), precision=6, separator=", ")


def new_name() -> str:
    _COUNT[0] += 1
    return f"Probe6Graph{_COUNT[0]}"


def on_time(values) -> xr.DataArray:
    return xr.DataArray(
        np.asarray(values, dtype=np.float64),
        dims=("time", "nnodes"),
        coords={"time": TIMES},
    )


def starfit_params(edits=None, extra=None, n_nodes=N_RES) -> xr.Dataset:
    """The reservoirs' parameters on nnodes (copies). `edits` is
    {name: (row, value)}; rows past the reservoirs hold nan."""
    variables = {}
    for nn in PARAM_NAMES:
        values = np.full(n_nodes, np.nan)
        values[:N_RES] = SUB[nn].values
        variables[nn] = ("nnodes", values)
    for nn, (row, value) in (edits or {}).items():
        variables[nn][1][row] = value
    for nn, values in (extra or {}).items():
        variables[nn] = ("nnodes", np.asarray(values, dtype=np.float64))
    return xr.Dataset(variables)


def build(
    node_types,
    rows,
    params,
    n_substeps=24,
    io_in_cfs=False,
    extra_inputs=None,
    control=None,
    supply_state=True,
    inflow_factor=1.0,
    graph_class=None,
):
    """A Model of one graph: `rows` is the type name of each node,
    every node an outlet. The reservoirs' inflow is the test data's."""
    n_nodes = len(rows)
    if graph_class is None:
        graph_class = make_flow_graph(
            tuple(node_types),
            class_name=new_name(),
            n_substeps=n_substeps,
            io_in_cfs=io_in_cfs,
        )
        Process._registry.pop(graph_class.__name__, None)
    codes = np.array(
        [graph_class.node_type_code(rr) for rr in rows], dtype=np.int64
    )
    discretization = Discretization(
        ["nnodes"],
        parameters=xr.Dataset(
            {
                "to_graph_index": (
                    "nnodes",
                    np.full(n_nodes, -1, dtype=np.int64),
                ),
                "node_type": ("nnodes", codes),
            }
        ),
        topo_order={"node_order": "to_graph_index"},
        topo_one_based=False,
    )
    inflow = np.zeros((N_DAYS, n_nodes))
    inflow[:, :N_RES] = INFLOW * inflow_factor
    entries = {
        "class": graph_class,
        "discretization": "nnodes",
        "parameters": params,
        "node_sroff_vol": on_time(inflow * float(DT)),
        "node_ssres_flow_vol": on_time(np.zeros_like(inflow)),
        "node_gwres_flow_vol": on_time(np.zeros_like(inflow)),
        **(extra_inputs or {}),
    }
    if supply_state:
        storage = np.full(n_nodes, np.nan)
        storage[:N_RES] = SUB["initial_storage"].values
        entries["lake_storage_sub"] = xr.DataArray(storage, dims="nnodes")
    model = Model(
        {"flow_graph": entries},
        dict(control or {}),
        discretizations={"nnodes": discretization},
    )
    return model, graph_class


def step_record(model, n_steps, names) -> dict[str, np.ndarray]:
    refs = model.model_dict["flow_graph"]._refs
    rows: dict[str, list] = {nn: [] for nn in names}
    for _ in range(n_steps):
        model.step(DT)
        for nn in names:
            rows[nn].append(refs[nn].copy())
    return {nn: np.array(vv) for nn, vv in rows.items()}


def port_series(node_class, names, edits=None, extra=None, **kw):
    params = starfit_params(edits, extra)
    model, _ = build(
        (node_class,), [node_class.type_name] * N_RES, params, **kw
    )
    return step_record(model, N_DAYS, names)


# ----------------------------------------------------------------------
# pywatershed's own nodes, driven as its autotest drives them
# ----------------------------------------------------------------------
_PYWS: dict = {}
NODE_ARGS = (
    "grand_id initial_storage start_time end_time inflow_mean NORhi_min "
    "NORhi_max NORhi_alpha NORhi_beta NORhi_mu NORlo_min NORlo_max "
    "NORlo_alpha NORlo_beta NORlo_mu Release_min Release_max "
    "Release_alpha1 Release_alpha2 Release_beta1 Release_beta2 Release_p1 "
    "Release_p2 Release_c GRanD_CAP_MCM Obs_MEANFLOW_CUMECS"
).split()


def import_pywatershed() -> bool:
    if _PYWS:
        return True
    sys.path.insert(0, str(ROOT.parent / "pywatershed"))
    try:
        from pywatershed.base.control import Control
        from pywatershed.hydrology.starfit import StarfitFlowNodeMaker
        from pywatershed.hydrology.starfit_source_sink_flow_node import (
            StarfitSourceSinkFlowNode as PywsSourceSink,
        )
        from pywatershed.parameters import Parameters, StarfitParameters
    except Exception as exc:
        report("pywatershed", None, f"not imported: {describe(exc)}")
        return False
    _PYWS.update(
        Control=Control,
        Maker=StarfitFlowNodeMaker,
        SourceSink=PywsSourceSink,
        Parameters=Parameters,
        StarfitParameters=StarfitParameters,
    )
    return True


def pyws_series(names, edits=None, source_sink=None):
    """pywatershed's hourly node (1-hour substeps, cms) on the same
    reservoirs and inflow. `source_sink` = (minimum storage per
    reservoir, request per day and reservoir) selects its
    StarfitSourceSinkFlowNode. Returns (series, number of warnings)."""
    parameters_ds = _PYWS["Parameters"].from_netcdf(PARAM_FILE).to_xr_ds()
    ds = xr.concat(
        [parameters_ds.isel(nreservoirs=slice(ii, ii + 1)) for ii in INDS],
        dim="nreservoirs",
    ).copy(deep=True)
    for nn, (row, value) in (edits or {}).items():
        ds[nn].values[row] = value
    parameters = _PYWS["StarfitParameters"].from_ds(ds)
    control = _PYWS["Control"](
        TIMES[0].astype("datetime64[s]"),
        TIMES[-1].astype("datetime64[s]"),
        np.timedelta64(24, "h"),
    )
    maker = _PYWS["Maker"](
        discretization=None,
        parameters=parameters,
        io_in_cfs=False,
        compute_daily=False,
        imbalance_behavior=None,
    )
    if source_sink is None:
        nodes = [maker.get_node(control, ii) for ii in range(N_RES)]
    else:
        minimum, request = source_sink
        index = [str(tt)[:10] for tt in TIMES]
        nodes = [
            _PYWS["SourceSink"](
                control=control,
                source_sink_storage_min=np.float64(minimum[ii]),
                source_sink_data=pd.Series(request[:, ii], index=index),
                io_in_cfs=False,
                imbalance_behavior=None,
                **{aa: getattr(maker, aa)[ii] for aa in NODE_ARGS},
            )
            for ii in range(N_RES)
        ]
    series = {nn: np.full((N_DAYS, N_RES), np.nan) for nn in names}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for istep in range(N_DAYS):
            control.advance()
            for inode, node in enumerate(nodes):
                node.advance()
                node.prepare_timestep()
                for ss in range(24):
                    node.calculate_subtimestep(ss, INFLOW[istep, inode], 0.0)
                node.finalize_timestep()
                for nn in names:
                    series[nn][istep, inode] = node[f"_{nn}"][0]
    return series, len(caught)


BASE = ["lake_release", "lake_storage", "lake_spill"]


def probe_baseline():
    """Unedited parameters: the port's hourly type and pywatershed's
    node agree, so a difference below comes from the edit."""
    port, exc = attempt(lambda: port_series(StarfitFlowNode, BASE))
    if port is None:
        report("baseline port", None, describe(exc))
        return
    if not import_pywatershed():
        return
    pyws, exc = attempt(lambda: pyws_series(BASE))
    if pyws is None:
        report("baseline pywatershed", None, describe(exc))
        return
    worst = max(
        float(np.nanmax(np.abs(port[nn] - pyws[0][nn]) / np.abs(pyws[0][nn])))
        for nn in ("lake_release", "lake_storage")
    )
    report(
        "baseline, port vs pywatershed (hourly, cms, 10 days)",
        None,
        f"largest relative difference of lake_release and lake_storage "
        f"{worst:.2e}; nan count port "
        f"{int(sum(np.isnan(port[nn]).sum() for nn in BASE))}, pywatershed "
        f"{int(sum(np.isnan(pyws[0][nn]).sum() for nn in BASE))}",
    )


def probe_6_1():
    """A warm-started daily graph: lake_release on the first resumed
    day."""
    names = ["lake_release", "lake_spill", "node_outflows", "lake_storage_sub"]
    whole, exc = attempt(lambda: port_series(StarfitDailyFlowNode, names))
    if whole is None:
        report("6.1", None, f"the 10-day run: {describe(exc)}")
        return

    def split_run():
        params = starfit_params()
        rows = [StarfitDailyFlowNode.type_name] * N_RES
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            first, graph_class = build((StarfitDailyFlowNode,), rows, params)
            step_record(first, 5, names)
            first.write_restart(tmp)
            second, _ = build(
                (StarfitDailyFlowNode,),
                rows,
                params,
                control={"restart_read": pl.Path(tmp)},
                supply_state=False,
                graph_class=graph_class,
            )
            start = second._start_index
            return start, step_record(second, 5, names)

    got, exc = attempt(split_run)
    if got is None:
        report("6.1", None, f"the restarted run: {describe(exc)}")
        return
    start, resumed = got
    print(f"    6.1 the warm start resumes at index {start}")
    for nn in ("lake_release", "lake_spill", "node_outflows"):
        print(f"    6.1 {nn}, days 5 to 7 (0-based), reservoir by column")
        print(
            f"        one run:   {fmt(whole[nn][5:8]).replace(chr(10), ' ')}"
        )
        print(
            f"        restarted: {fmt(resumed[nn][0:3]).replace(chr(10), ' ')}"
        )
    first_day_nan = bool(
        np.isnan(resumed["lake_release"][0]).all()
        and np.isnan(resumed["lake_spill"][0]).all()
        and np.isfinite(whole["lake_release"][5]).all()
    )
    later_same = bool(
        np.array_equal(resumed["lake_release"][1:], whole["lake_release"][6:])
        and np.array_equal(resumed["lake_spill"][1:], whole["lake_spill"][6:])
    )
    outflow_same = bool(
        np.array_equal(resumed["node_outflows"], whole["node_outflows"][5:])
    )
    report(
        "6.1 nan lake_release and lake_spill on the first resumed day",
        first_day_nan and later_same and outflow_same,
        f"first resumed day all nan: {first_day_nan}; the later days equal "
        f"the one run bit for bit: {later_same}; node_outflows equal on all "
        f"5 days: {outflow_same}",
    )
    storage = whole["lake_storage_sub"]
    report(
        "6.1 (smaller) the daily type's lake_storage_sub never changes",
        bool((storage == storage[0]).all()),
        f"day 1 {fmt(storage[0])}, day 10 {fmt(storage[-1])}, supplied "
        f"{fmt(SUB['initial_storage'].values)}",
    )


def probe_6_2_and_6_9():
    """numba's max / min with nan, then a nan NOR parameter in the
    port and in pywatershed."""
    njit_max = numba.njit(lambda aa, bb: max(aa, bb))
    njit_min = numba.njit(lambda aa, bb: min(aa, bb))
    nan = np.nan
    got = {
        "max(nan, 0.0)": njit_max(nan, 0.0),
        "max(0.0, nan)": njit_max(0.0, nan),
        "min(nan, 0.0)": njit_min(nan, 0.0),
        "min(0.0, nan)": njit_min(0.0, nan),
        "max(nan, nan * 0.0)": njit_max(nan, nan * 0.0),
    }
    text = "; ".join(f"{kk} = {vv}" for kk, vv in got.items())
    first_kept = bool(
        np.isnan(got["max(nan, 0.0)"])
        and got["max(0.0, nan)"] == 0.0
        and np.isnan(got["min(nan, 0.0)"])
        and got["min(0.0, nan)"] == 0.0
    )
    report(
        "6.2 / 6.9 numba njit max and min keep the first argument against nan",
        first_kept,
        text,
    )
    report(
        "6.9 the comment is the wrong one: max(nan, 0.0) is nan, as "
        "max(x, x * 0.0)",
        bool(
            np.isnan(got["max(nan, 0.0)"])
            and np.isnan(got["max(nan, nan * 0.0)"])
        ),
        f"max(nan, 0.0) = {got['max(nan, 0.0)']}, max(nan, nan * 0.0) = "
        f"{got['max(nan, nan * 0.0)']}",
    )

    have_pyws = import_pywatershed()
    print(
        "    6.2 the file's NORhi_min of the three reservoirs: "
        f"{fmt(SUB['NORhi_min'].values)}, NORhi_max "
        f"{fmt(SUB['NORhi_max'].values)}"
    )
    unedited = port_series(StarfitFlowNode, BASE)
    # reservoir 0 has NORhi_min = -inf in the file; reservoir 1 is
    # the first with a finite one
    for name, row in (
        ("NORhi_alpha", 0),
        ("NORhi_min", 0),
        ("NORhi_alpha", 1),
        ("NORhi_min", 1),
    ):
        edits = {name: (row, np.nan)}
        port, exc = attempt(
            lambda edits=edits: port_series(StarfitFlowNode, BASE, edits)
        )
        if port is None:
            report(f"6.2 nan {name}, port", None, describe(exc))
            continue
        line = (
            f"port reservoir {row}: lake_release day 1 "
            f"{port['lake_release'][0, row]:.6g}, day 10 "
            f"{port['lake_release'][-1, row]:.6g}, lake_storage day 10 "
            f"{port['lake_storage'][-1, row]:.6g}"
        )
        line += (
            f" (the unedited parameters give "
            f"{unedited['lake_release'][0, row]:.6g}, "
            f"{unedited['lake_release'][-1, row]:.6g}, "
            f"{unedited['lake_storage'][-1, row]:.6g})"
        )
        port_finite = bool(
            np.isfinite(port["lake_release"][:, row]).all()
            and np.isfinite(port["lake_storage"][:, row]).all()
        )
        pyws_nan = None
        if have_pyws:
            pyws, exc = attempt(lambda edits=edits: pyws_series(BASE, edits))
            if pyws is None:
                line += f"; pywatershed: {describe(exc)}"
            else:
                series, n_warn = pyws
                pyws_nan = bool(
                    np.isnan(series["lake_release"][:, row]).all()
                    and np.isnan(series["lake_storage"][:, row]).all()
                )
                line += (
                    f"; pywatershed reservoir {row}: lake_release day 1 "
                    f"{series['lake_release'][0, row]:.6g}, day 10 "
                    f"{series['lake_release'][-1, row]:.6g}, lake_storage "
                    f"day 10 {series['lake_storage'][-1, row]:.6g} "
                    f"({n_warn} warnings)"
                )
        report(
            f"6.2 nan {name} on reservoir {row}: the port finite, pywatershed nan",
            (port_finite and pyws_nan) if pyws_nan is not None else None,
            line,
        )

    params = {nn: float(SUB[nn].values[1]) for nn in PARAM_NAMES}
    import datetime

    date = datetime.date(1995, 1, 1)
    right = nor_midpoint_initial_storage(params, date)
    params["NORhi_mu"] = np.nan
    wrong = nor_midpoint_initial_storage(params, date)
    report(
        "6.2 nor_midpoint_initial_storage with nan NORhi_mu is not nan "
        "(it is the midpoint with NORhi_min as the upper bound)",
        bool(not np.isnan(wrong)),
        f"reservoir 1: {wrong:.6g} MCM (with the file's NORhi_mu: {right:.6g}); "
        f"NORhi_min {params['NORhi_min']}, NORhi_max {params['NORhi_max']}",
    )


def probe_6_3():
    """A zero divisor in the port and in pywatershed."""
    cases = {
        "Obs_MEANFLOW_CUMECS = 0.0": {"Obs_MEANFLOW_CUMECS": (0, 0.0)},
        "GRanD_CAP_MCM = 0.0": {"GRanD_CAP_MCM": (0, 0.0)},
        "NOR bounds all 50 (max_normal == min_normal)": {
            nn: (0, 50.0)
            for nn in ("NORhi_min", "NORhi_max", "NORlo_min", "NORlo_max")
        },
    }
    have_pyws = import_pywatershed()
    for label, edits in cases.items():

        def run_port(edits=edits):
            params = starfit_params(edits)
            model, _ = build(
                (StarfitFlowNode,), [StarfitFlowNode.type_name] * N_RES, params
            )
            return model

        model, exc = attempt(run_port)
        if model is None:
            report(f"6.3 {label}", False, f"the build raised: {describe(exc)}")
            continue
        _, exc = attempt(lambda model=model: step_record(model, 1, BASE))
        line = f"port: built; first step: {describe(exc)}"
        port_raised = isinstance(exc, ZeroDivisionError)
        pyws_ran = None
        if have_pyws:
            pyws, exc = attempt(lambda edits=edits: pyws_series(BASE, edits))
            pyws_ran = pyws is not None
            if pyws is None:
                line += f"; pywatershed: {describe(exc)}"
            else:
                series, n_warn = pyws
                line += (
                    f"; pywatershed ran 10 days ({n_warn} warnings), "
                    f"reservoir 0 day 10: lake_release "
                    f"{series['lake_release'][-1, 0]:.6g}, lake_storage "
                    f"{series['lake_storage'][-1, 0]:.6g}"
                )
        report(
            f"6.3 {label}: ZeroDivisionError in the port, pywatershed runs",
            (port_raised and pyws_ran) if pyws_ran is not None else None,
            line,
        )


def probe_6_4():
    """nan in the source/sink minimum storage, then in the request."""
    names = [
        "lake_storage_after_source_sink",
        "lake_sink_source",
        "lake_storage",
        "lake_release",
    ]
    have_pyws = import_pywatershed()
    storage_0 = float(SUB["initial_storage"].values[0])
    sink = -0.5  # m3/s, a sink
    cases = {
        "nan source_sink_storage_min, a sink of 0.5 m3/s": (
            np.array([np.nan, 0.0, 0.0]),
            np.full((N_DAYS, N_RES), sink),
        ),
        "nan request, storage below the minimum": (
            np.array([storage_0 * 10.0, 0.0, 0.0]),
            np.column_stack(
                [
                    np.full(N_DAYS, np.nan),
                    np.full(N_DAYS, sink),
                    np.full(N_DAYS, sink),
                ]
            ),
        ),
    }
    for label, (minimum, request) in cases.items():
        port, exc = attempt(
            lambda minimum=minimum, request=request: port_series(
                StarfitSourceSinkFlowNode,
                names,
                extra={"source_sink_storage_min": minimum},
                extra_inputs={"node_source_sink": on_time(request)},
            )
        )
        if port is None:
            report(f"6.4 {label}, port", None, describe(exc))
            continue
        line = "reservoir 0, day 1: port " + ", ".join(
            f"{nn} {port[nn][0, 0]:.8g}" for nn in names
        )
        differ = None
        if have_pyws:
            pyws, exc = attempt(
                lambda minimum=minimum, request=request: pyws_series(
                    [
                        nn.replace("lake_sink_source", "sink_source")
                        for nn in names
                    ],
                    source_sink=(minimum, request),
                )
            )
            if pyws is None:
                line += f"; pywatershed: {describe(exc)}"
            else:
                series = {
                    kk.replace("sink_source", "lake_sink_source")
                    if kk == "sink_source"
                    else kk: vv
                    for kk, vv in pyws[0].items()
                }
                line += "; pywatershed " + ", ".join(
                    f"{nn} {series[nn][0, 0]:.8g}" for nn in names
                )
                differ = not np.array_equal(
                    np.array([port[nn][0, 0] for nn in names]),
                    np.array([series[nn][0, 0] for nn in names]),
                    equal_nan=True,
                )
                others = max(
                    float(
                        np.nanmax(
                            np.abs(port[nn][:, 1:] - series[nn][:, 1:])
                            / np.maximum(np.abs(series[nn][:, 1:]), 1e-30)
                        )
                    )
                    for nn in ("lake_storage", "lake_release")
                )
                line += (
                    f"; reservoirs 1 and 2 (finite values), largest "
                    f"relative difference {others:.2e}"
                )
        line += f"; supplied storage of reservoir 0: {storage_0:.8g} MCM"
        report(f"6.4 {label}: the two codes differ", differ, line)


def probe_6_5():
    """An hourly cfs graph: lake_storage_old against the day before's
    lake_storage."""
    names = ["lake_storage", "lake_storage_old"]
    for node_class, extra, extra_inputs in (
        (StarfitFlowNode, None, None),
        (
            StarfitSourceSinkFlowNode,
            {"source_sink_storage_min": np.zeros(N_RES)},
            {"node_source_sink": on_time(np.zeros((N_DAYS, N_RES)))},
        ),
    ):
        got, exc = attempt(
            lambda node_class=node_class, extra=extra, extra_inputs=extra_inputs: (
                port_series(
                    node_class,
                    names,
                    extra=extra,
                    extra_inputs=extra_inputs,
                    n_substeps=1,
                    io_in_cfs=True,
                    inflow_factor=CMS_TO_CFS,
                    control={"budget": "error"},
                )
            )
        )
        if got is None:
            report(f"6.5 {node_class.type_name}", None, describe(exc))
            continue
        ratio = got["lake_storage_old"][1:] / got["lake_storage"][:-1]
        report(
            f"6.5 {node_class.type_name}, cfs graph: lake_storage_old is "
            f"35.31 times the day before's lake_storage",
            bool(np.allclose(ratio, CMS_TO_CFS, rtol=1e-12)),
            f"ratio on days 2 to 10, smallest {ratio.min():.10g}, largest "
            f"{ratio.max():.10g}; day 2: lake_storage_old "
            f"{fmt(got['lake_storage_old'][1])}, day 1 lake_storage "
            f"{fmt(got['lake_storage'][0])}",
        )
    cms, exc = attempt(
        lambda: port_series(StarfitFlowNode, names, n_substeps=1)
    )
    if cms is not None:
        ratio = cms["lake_storage_old"][1:] / cms["lake_storage"][:-1]
        report(
            "6.5 the same in a cms graph (for contrast)",
            None,
            f"ratio smallest {ratio.min():.10g}, largest {ratio.max():.10g}",
        )


def probe_6_6():
    """The declared units, and what the values are."""
    graph_class = make_flow_graph(
        (StarfitFlowNode, StarfitDailyFlowNode),
        class_name=new_name(),
        n_substeps=24,
        io_in_cfs=True,
    )
    Process._registry.pop(graph_class.__name__, None)
    fields = _resolved_fields(graph_class)
    names = [
        "NORhi_mu",
        "NORhi_alpha",
        "NORhi_beta",
        "NORlo_mu",
        "NORlo_alpha",
        "NORlo_beta",
        "io_to_cms",
        "cms_to_io",
        "lake_release_sub",
        "lake_spill_sub",
    ]
    units = {nn: fields[nn].units for nn in names}
    report(
        "6.6 the declarations (a composed cfs graph)",
        bool(
            units["NORhi_mu"] == "percent"
            and all(units[nn] == "fraction" for nn in names[1:3] + names[4:8])
            and units["lake_release_sub"] == "cms"
            and units["lake_spill_sub"] == "cms"
        ),
        str(units),
    )

    sub_names = [
        "lake_release_sub",
        "lake_spill_sub",
        "io_to_cms",
        "cms_to_io",
    ]
    cms, exc_1 = attempt(lambda: port_series(StarfitDailyFlowNode, sub_names))
    cfs, exc_2 = attempt(
        lambda: port_series(
            StarfitDailyFlowNode,
            sub_names,
            io_in_cfs=True,
            inflow_factor=CMS_TO_CFS,
        )
    )
    if cms is None or cfs is None:
        report("6.6 daily type", None, describe(exc_1 or exc_2))
    else:
        ratio = cfs["lake_release_sub"] / cms["lake_release_sub"]
        report(
            "6.6 daily type, cfs graph: lake_release_sub (declared cms) is "
            "left in cfs after each step",
            bool(np.allclose(ratio, CMS_TO_CFS, rtol=1e-9)),
            f"cfs graph / cms graph, same reservoirs and inflow: smallest "
            f"{ratio.min():.10g}, largest {ratio.max():.10g}; io_to_cms "
            f"{cfs['io_to_cms'][0, 0]:.10g}, cms_to_io "
            f"{cfs['cms_to_io'][0, 0]:.10g} (declared 'fraction')",
        )

    # units mode "convert" against a file that says percent
    def convert_run():
        params = starfit_params()
        probe_fields = _resolved_fields(
            make_flow_graph(
                (StarfitFlowNode,), class_name=new_name(), n_substeps=24
            )
        )
        for nn in params.data_vars:
            params[nn].attrs["units"] = probe_fields[nn].units
        params["NORhi_alpha"].attrs["units"] = "percent"
        supplied = params["NORhi_alpha"].values.copy()
        model, _ = build(
            (StarfitFlowNode,),
            [StarfitFlowNode.type_name] * N_RES,
            params,
            control={
                "units": "convert",
                "units_patch": {
                    "node_sroff_vol": probe_fields["node_sroff_vol"].units,
                    "node_ssres_flow_vol": probe_fields[
                        "node_ssres_flow_vol"
                    ].units,
                    "node_gwres_flow_vol": probe_fields[
                        "node_gwres_flow_vol"
                    ].units,
                    "lake_storage_sub": probe_fields["lake_storage_sub"].units,
                },
            },
        )
        refs = model.model_dict["flow_graph"]._refs
        return supplied, refs["NORhi_alpha"].copy()

    got, exc = attempt(convert_run)
    if got is None:
        report(
            "6.6 units 'convert' with NORhi_alpha in percent",
            None,
            describe(exc),
        )
    else:
        supplied, in_model = got
        report(
            "6.6 units 'convert' rescales a NORhi_alpha given in percent",
            bool(not np.allclose(supplied, in_model)),
            f"supplied {fmt(supplied)}, in the model {fmt(in_model)}",
        )


def probe_6_8():
    """starfit_advance_type on a graph with two STARFIT types and a
    pass-through row."""
    rows = [
        StarfitFlowNode.type_name,
        StarfitFlowNode.type_name,
        StarfitSourceSinkFlowNode.type_name,
        PassThroughFlowNode.type_name,
    ]
    minimum = np.array([np.nan, np.nan, 0.0, np.nan])

    def run(node_types, rows, extra, extra_inputs):
        params = starfit_params(extra=extra, n_nodes=len(rows))
        model, _ = build(node_types, rows, params, extra_inputs=extra_inputs)
        step_record(model, 3, ["lake_storage"])
        proc = model.model_dict["flow_graph"]
        refs = proc._refs
        refs["lake_storage"][-1] = 7.0  # the pass-through row, by hand
        before = refs["lake_storage"] - refs["lake_storage_old"]
        proc.advance()
        return (
            before,
            refs["lake_storage_change"].copy(),
            refs["lake_storage_old"].copy(),
        )

    two, exc = attempt(
        lambda: run(
            (StarfitFlowNode, StarfitSourceSinkFlowNode, PassThroughFlowNode),
            rows,
            {"source_sink_storage_min": minimum},
            {"node_source_sink": on_time(np.zeros((N_DAYS, 4)))},
        )
    )
    if two is None:
        report("6.8 two STARFIT types", None, describe(exc))
    else:
        before, change, old = two
        report(
            "6.8 two STARFIT types: lake_storage_change after advance is "
            "0.0, not storage - storage_old",
            bool((change[:3] == 0.0).all() and (before[:3] != 0.0).all()),
            f"storage - storage_old before advance {fmt(before)}; "
            f"lake_storage_change after {fmt(change)}",
        )
        report(
            "6.8 the pass-through row is written (lake_storage_old takes "
            "the 7.0 put in its lake_storage)",
            bool(old[3] == 7.0),
            f"lake_storage_old after advance {fmt(old)}",
        )
    one, exc = attempt(
        lambda: run(
            (StarfitFlowNode, PassThroughFlowNode),
            [StarfitFlowNode.type_name] * 3 + [PassThroughFlowNode.type_name],
            None,
            None,
        )
    )
    if one is None:
        report("6.8 one STARFIT type", None, describe(exc))
    else:
        before, change, old = one
        report(
            "6.8 one STARFIT type (for contrast): lake_storage_change is "
            "storage - storage_old",
            bool(np.array_equal(change[:3], before[:3])),
            f"before {fmt(before)}; after {fmt(change)}",
        )


def main() -> None:
    for probe in (
        probe_baseline,
        probe_6_1,
        probe_6_2_and_6_9,
        probe_6_3,
        probe_6_4,
        probe_6_5,
        probe_6_6,
        probe_6_8,
    ):
        print(
            f"--- {probe.__name__}: {(probe.__doc__ or '').split(chr(10))[0]}"
        )
        _, exc = attempt(probe)
        if exc is not None:
            report(probe.__name__, None, f"the probe raised: {describe(exc)}")
    print("--- summary")
    for finding, verdict in RESULTS:
        print(f"{verdict:14s} {finding}")


if __name__ == "__main__":
    main()
