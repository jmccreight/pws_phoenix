"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 5
(05_flow_graph.md). Each probe runs the case a finding describes and
prints what happened. Nothing is written to disk.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_05_flow_graph.py

The channel cases use a 5-segment network made here (10 -> 30,
20 -> 30, 30 -> 50, 40 -> 50, 50 is the outlet), not drb: the cases
need no real domain. pywatershed is imported from the clone beside
this repository for 5.3 only.

Not probed here: 5.6 (needs ModelMPI; on the list of the MPI script),
5.8 and 5.15 (reading), the pywatershed side of 5.7 (an `assert`,
read).
"""

import dataclasses
import pathlib as pl
import sys
import time as wall
import warnings

import numpy as np
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.flow_graph import make_flow_graph
from pws_phoenix.flow_graph_build import NewNode, splice_flow_graph
from pws_phoenix.hydrology.obsin_flow_node import ObsInFlowNode
from pws_phoenix.hydrology.pass_through_flow_node import PassThroughFlowNode
from pws_phoenix.hydrology.source_sink_flow_node import SourceSinkFlowNode
from pws_phoenix.model import Model
from pws_phoenix.process import DataArrayMeta, Process, _resolved_fields

DT = np.float64(86400.0)
RESULTS: list[tuple[str, str]] = []
# node_outflows of every day of the last run_model call, (time, nnodes)
HISTORY: dict[str, np.ndarray] = {}
NHM_SEG = np.array([10, 20, 30, 40, 50], dtype=np.int64)
TOSEGMENT = np.array([3, 3, 5, 5, 0], dtype=np.int64)  # 1-based, 0 outlet
N_SEG = 5
_COUNT = [0]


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
    return np.array2string(np.asarray(values), precision=4, separator=", ")


def new_name() -> str:
    """A class name no other composition of this script has."""
    _COUNT[0] += 1
    return f"Probe5Graph{_COUNT[0]}"


def drop_from_registry(cls) -> None:
    Process._registry.pop(cls.__name__, None)


def dis_seg(**extra):
    variables = {
        "nhm_seg": ("nsegment", NHM_SEG),
        "tosegment": ("nsegment", TOSEGMENT),
        # long segments, so that some have a travel time over an hour
        "seg_length": ("nsegment", np.array([2e4, 4e4, 8e4, 1.2e5, 2e5])),
        "seg_slope": ("nsegment", np.full(N_SEG, 0.01)),
        "seg_depth": ("nsegment", np.full(N_SEG, 2.0)),
        "segment_type": ("nsegment", np.zeros(N_SEG, dtype=np.int64)),
    }
    variables.update(extra)
    return xr.Dataset(variables)


def channel_params(leave_out=()):
    variables = {
        "mann_n": ("nsegment", np.full(N_SEG, 0.04)),
        "x_coef": ("nsegment", np.full(N_SEG, 0.2)),
    }
    return xr.Dataset(
        {kk: vv for kk, vv in variables.items() if kk not in leave_out}
    )


def on_time(values, n_time):
    """A (time, nnodes) input that holds `values` on every day."""
    times = np.datetime64("2000-01-01") + np.arange(n_time).astype(
        "timedelta64[D]"
    )
    return xr.DataArray(
        np.tile(np.asarray(values, dtype=np.float64), (n_time, 1)),
        dims=("time", "nnodes"),
        coords={"time": times},
    )


def lateral(inflow_cfs, n_time):
    """The graph's three volume inputs: all of the inflow as sroff."""
    inflow = np.asarray(inflow_cfs, dtype=np.float64)
    return {
        "node_sroff_vol": on_time(inflow * float(DT), n_time),
        "node_ssres_flow_vol": on_time(np.zeros_like(inflow), n_time),
        "node_gwres_flow_vol": on_time(np.zeros_like(inflow), n_time),
    }


def run_model(graph_class, discretization, entries, n_time, budget="error"):
    """Build and run; returns (model, the last day's node_outflows)."""
    drop_from_registry(graph_class)
    process_dict = {
        "flow_graph": {
            "class": graph_class,
            "discretization": "nnodes",
            **entries,
        }
    }
    control = {} if budget is None else {"budget": budget}
    model = Model(
        process_dict, control, discretizations={"nnodes": discretization}
    )
    refs = model.model_dict["flow_graph"]._refs
    rows = []
    for _ in range(n_time):
        model.step(DT)
        rows.append(refs["node_outflows"].copy())
    HISTORY["last"] = np.array(rows)
    return model, rows[-1]


def run_kit(kit, inflow_cfs, n_time=30, budget="error"):
    entries = {
        "parameters": kit.parameters,
        **lateral(inflow_cfs, n_time),
        **kit.initial_state,
    }
    return run_model(
        kit.graph_class, kit.discretization, entries, n_time, budget
    )


def hand_graph(node_types, to_graph_index, node_type, n_substeps=4):
    """A graph composed without the splice, as the tests do it."""
    graph_class = make_flow_graph(
        tuple(node_types), class_name=new_name(), n_substeps=n_substeps
    )
    discretization = Discretization(
        ["nnodes"],
        parameters=xr.Dataset(
            {
                "to_graph_index": (
                    "nnodes",
                    np.asarray(to_graph_index, dtype=np.int64),
                ),
                "node_type": node_type,
            }
        ),
        topo_order={"node_order": "to_graph_index"},
        topo_one_based=False,
    )
    return graph_class, discretization


def splice(new_nodes=(), leave_out=(), dis=None, **kw):
    return splice_flow_graph(
        dis_seg() if dis is None else dis,
        channel_params(leave_out),
        list(new_nodes),
        class_name=new_name(),
        **kw,
    )


RIGHT: dict[str, np.ndarray] = {}


def probe_5_1():
    """Channel rows with a substep count other than 24."""
    inflow = np.full(N_SEG, 10.0)
    for n_sub in (24, 1, 12):
        kit, exc = attempt(lambda n_sub=n_sub: splice(n_substeps=n_sub))
        if kit is None:
            report(f"5.1 n_substeps={n_sub}", None, describe(exc))
            continue
        ran, exc = attempt(lambda kit=kit: run_kit(kit, inflow))
        if ran is None:
            report(f"5.1 n_substeps={n_sub}", None, describe(exc))
            continue
        model, outflows = ran
        refs = model.model_dict["flow_graph"]._refs
        day_1 = HISTORY["last"][0]
        if n_sub == 24:
            RIGHT["outflows"] = outflows
            RIGHT["day_1"] = day_1
            report(
                "5.1 n_substeps=24 (the reference)",
                None,
                f"tsi = {fmt(refs['tsi'])}; node_outflows on day 1 = "
                f"{fmt(day_1)}, on day 30 = {fmt(outflows)} (the inflow "
                "is 10 cfs per segment, so 50 at the outlet when steady)",
            )
        else:
            report(
                f"5.1 n_substeps={n_sub}",
                not np.allclose(day_1, RIGHT["day_1"], rtol=1e-6),
                f"no error with budget='error'; node_outflows on day 1 = "
                f"{fmt(day_1)}, on day 30 = {fmt(outflows)}",
            )


def probe_5_2():
    """A channel parameter the splice cannot find."""
    inflow = np.full(N_SEG, 10.0)
    for name in ("mann_n", "x_coef"):
        kit, exc = attempt(lambda name=name: splice(leave_out=(name,)))
        if kit is None:
            report(f"5.2 without {name}", False, describe(exc))
            continue
        filled = kit.parameters[name].values
        ran, exc = attempt(lambda kit=kit: run_kit(kit, inflow, budget=None))
        if ran is None:
            report(
                f"5.2 without {name}",
                None,
                f"the splice fills {fmt(filled)}; the Model: {describe(exc)}",
            )
            continue
        _, outflows = ran
        report(
            f"5.2 without {name}",
            bool(np.isnan(filled).all()),
            f"the splice fills {fmt(filled)}; the Model builds and runs; "
            f"node_outflows on day 1 = {fmt(HISTORY['last'][0])} (with "
            f"it: {fmt(RIGHT.get('day_1', np.nan))}), on day 30 = "
            f"{fmt(outflows)}",
        )


def probe_5_3():
    """A nan `flow_min` and a nan request."""
    kit = splice([NewNode(SourceSinkFlowNode, flows_to=30, node_id=999)])
    report(
        "5.3 the splice leaves flow_min nan",
        bool(np.isnan(kit.parameters["flow_min"].values[N_SEG])),
        f"flow_min = {fmt(kit.parameters['flow_min'].values)}",
    )
    # node 0: no floor, a sink of 25 on an inflow of 10
    # node 1: a nan request, inflow 10 under the floor of 20
    # node 2: a nan request, inflow 10 over the floor of 5
    flow_min = np.array([np.nan, 20.0, 5.0])
    request = np.array([-25.0, np.nan, np.nan])
    for label, rows, budget in (
        ("nodes 0 and 1, budget='error'", [0, 1], "error"),
        ("all three nodes, no budget", [0, 1, 2], None),
    ):
        n_nodes = len(rows)
        graph_class, discretization = hand_graph(
            (SourceSinkFlowNode,),
            np.full(n_nodes, -1),
            ("nnodes", np.zeros(n_nodes, dtype=np.int64)),
        )
        entries = {
            "parameters": xr.Dataset({"flow_min": ("nnodes", flow_min[rows])}),
            "node_source_sink": on_time(request[rows], 3),
            **lateral(np.full(n_nodes, 10.0), 3),
        }
        ran, exc = attempt(
            lambda: run_model(graph_class, discretization, entries, 3, budget)
        )
        if ran is None:
            report(f"5.3 {label}", False, describe(exc))
            continue
        model, outflows = ran
        applied = model.model_dict["flow_graph"]._refs["node_sink_source"]
        report(
            f"5.3 {label}",
            bool(outflows[0] < 0.0),
            f"no error; node_outflows = {fmt(outflows)}, "
            f"node_sink_source = {fmt(applied)}",
        )

    root = pl.Path(__file__).resolve().parents[3] / "pywatershed"
    sys.path.insert(0, str(root))
    try:
        import pandas as pd
        from pywatershed.hydrology.source_sink_flow_node import (
            SourceSinkFlowNode as PywsNode,
        )
    except Exception as exc:
        report("5.3 pywatershed", None, f"not imported: {describe(exc)}")
        return
    series = pd.Series([0.0], index=pd.to_datetime(["2000-01-01"]))
    for label, floor, asked in (
        ("flow_min nan, sink 25, inflow 10", np.nan, -25.0),
        ("request nan, inflow 10 < flow_min 20", 20.0, np.nan),
        ("request nan, inflow 10 >= flow_min 5", 5.0, np.nan),
    ):
        node = PywsNode(None, floor, series)
        node._source_sink_requested = asked
        node._sink_source_sum = 0.0
        _, exc = attempt(
            lambda node=node: node.calculate_subtimestep(0, 10.0, 0.0)
        )
        report(
            f"5.3 pywatershed: {label}",
            isinstance(exc, UnboundLocalError),
            describe(exc),
        )


def probe_5_4_and_5_11():
    """Declared units and descriptions in a cms graph."""
    kit = splice(
        [NewNode(PassThroughFlowNode, flows_to=30, node_id=999)],
        io_in_cfs=False,
    )
    drop_from_registry(kit.graph_class)
    fields = _resolved_fields(kit.graph_class)
    names = (
        "node_outflows",
        "seg_inflow",
        "seg_outflow",
        "inflow_ts",
        "outflow_ts",
        "inflow_ts_prev",
        "accum_inflow",
    )
    units = {nn: fields[nn].units for nn in names}
    report(
        "5.4",
        units["node_outflows"] == "cms"
        and all(units[nn] == "cfs" for nn in names[1:]),
        f"declared units in a graph composed with io_in_cfs=False: {units}",
    )
    left = sorted(
        nn
        for nn, meta in fields.items()
        if "io flow units" in (meta.description or "")
        or "io storage units" in (meta.description or "")
    )
    example = left[0] if left else None
    report(
        "5.11",
        bool(left),
        f"{len(left)} fields keep a placeholder in `description`: {left}; "
        + (
            ""
            if example is None
            else f"{example}: units = {fields[example].units!r}, "
            f"description = {fields[example].description!r}"
        ),
    )


def probe_5_5():
    """Codes in a supplied `node_type` are not compared with the types."""
    inflow = np.full(3, 10.0)
    outs = {}
    for label, codes, budget in (
        ("right", [0, 0, 0], "error"),
        ("code 7 on row 1", [0, 7, 0], None),
        ("code 7 on row 1, budget='error'", [0, 7, 0], "error"),
    ):
        graph_class, discretization = hand_graph(
            (PassThroughFlowNode,),
            [1, 2, -1],
            (
                "nnodes",
                np.array(codes, dtype=np.int64),
                {"node_type_names": ["written_for_another_graph"]},
            ),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ran, exc = attempt(
                lambda: run_model(
                    graph_class, discretization, lateral(inflow, 3), 3, budget
                )
            )
        if budget == "error" and label != "right":
            report(f"5.5 {label}", None, describe(exc))
            continue
        if ran is None:
            report(f"5.5 {label}", False, describe(exc))
            return
        model, outs[label] = ran
        attr = model.discretizations["nnodes"].dataset["node_type"].attrs
    report(
        "5.5 a code that no type has, no budget",
        not np.array_equal(
            outs["right"], outs["code 7 on row 1"], equal_nan=True
        ),
        f"no error; node_outflows = {fmt(outs['code 7 on row 1'])} (with "
        f"the right codes: {fmt(outs['right'])})",
    )
    report(
        "5.5 the attr is written over",
        attr.get("node_type_names") != ["written_for_another_graph"],
        f"node_type_names after the build: {attr.get('node_type_names')}",
    )


def probe_5_7():
    """Two new nodes that flow to the same NewNode."""
    orders = {}
    for label, swap in (("B then C", False), ("C then B", True)):
        node_a = NewNode(PassThroughFlowNode, flows_to=30, node_id=901)
        node_b = NewNode(PassThroughFlowNode, flows_to=node_a, node_id=902)
        node_c = NewNode(PassThroughFlowNode, flows_to=node_a, node_id=903)
        nodes = [node_a, node_c, node_b] if swap else [node_a, node_b, node_c]
        kit, exc = attempt(lambda nodes=nodes: splice(nodes))
        if kit is None:
            report(f"5.7 {label}", False, describe(exc))
            return
        drop_from_registry(kit.graph_class)
        dis = kit.discretization.parameters
        ids = dis["nnodes"].values
        orders[label] = {
            int(ids[ii]): (int(ids[to]) if to >= 0 else None)
            for ii, to in enumerate(dis["to_graph_index"].values)
        }
    chain = {
        label: {
            kk: vv for kk, vv in flows.items() if kk > 900 or (vv or 0) > 900
        }
        for label, flows in orders.items()
    }
    report(
        "5.7",
        chain["B then C"] != chain["C then B"],
        f"no error; id -> flows to. A=901, B=902, C=903. new_nodes "
        f"[A, B, C]: {chain['B then C']}; new_nodes [A, C, B]: "
        f"{chain['C then B']}",
    )


def probe_5_9():
    """Rows of another type hold 0.0 or default coefficients, not nan."""
    kit = splice([NewNode(PassThroughFlowNode, flows_to=30, node_id=999)])
    inflow = np.append(np.full(N_SEG, 10.0), 0.0)
    ran, exc = attempt(lambda: run_kit(kit, inflow))
    if ran is None:
        report("5.9", None, describe(exc))
        return
    model, outflows = ran
    refs = model.model_dict["flow_graph"]._refs
    row = N_SEG
    seen = {
        nn: float(refs[nn][row])
        for nn in ("node_outflows", "seg_outflow", "seg_inflow", "ts", "tsi")
    }
    seen["accum_inflow on a channel row"] = float(refs["accum_inflow"][0])
    report(
        "5.9",
        seen["seg_outflow"] == 0.0 and seen["node_outflows"] != 0.0,
        f"on the pass-through node's row after 30 days: {seen}",
    )


def probe_5_10():
    """A `time_context` name the graph does not serve."""
    for name in ("epi_week", "doy"):
        node_type = type(
            f"Probe5Context_{name}",
            (PassThroughFlowNode,),
            {"time_context": (name,)},
        )
        graph_class, exc = attempt(
            lambda node_type=node_type: make_flow_graph(
                (node_type,), class_name=new_name()
            )
        )
        if graph_class is not None:
            drop_from_registry(graph_class)
        report(
            f"5.10 time_context = ({name!r},)",
            exc is None,
            f"make_flow_graph: {describe(exc)}",
        )


def probe_5_12():
    """Every composition compiles its own kernel."""
    seconds = []
    for _ in range(2):
        graph_class, discretization = hand_graph(
            (PassThroughFlowNode, ObsInFlowNode),
            [1, 2, -1],
            ("nnodes", np.zeros(3, dtype=np.int64)),
        )
        drop_from_registry(graph_class)
        entries = {
            "node_obs_flow": on_time(np.full(3, -1.0), 3),
            **lateral(np.full(3, 10.0), 3),
        }
        model = Model(
            {
                "flow_graph": {
                    "class": graph_class,
                    "discretization": "nnodes",
                    **entries,
                }
            },
            {},
            discretizations={"nnodes": discretization},
        )
        for _ in range(2):
            start = wall.perf_counter()
            model.step(DT)
            seconds.append(wall.perf_counter() - start)
    report(
        "5.12",
        seconds[2] > 100.0 * seconds[1],
        "two compositions of the same two types; seconds for step 1 and "
        f"step 2 of the first: {seconds[0]:.3f}, {seconds[1]:.5f}; of the "
        f"second: {seconds[2]:.3f}, {seconds[3]:.5f}",
    )


def probe_5_13():
    """The splice's smaller cases."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kit = splice(
            [NewNode(PassThroughFlowNode, flows_to=30, node_id=999)],
            dis=dis_seg(
                seg_two_dims=(("nsegment", "two"), np.ones((N_SEG, 2)))
            ),
        )
    drop_from_registry(kit.graph_class)
    report(
        "5.13 a dis_seg variable on two dims",
        "seg_two_dims" not in kit.discretization.parameters and not caught,
        "on the graph grid: "
        f"{'seg_two_dims' in kit.discretization.parameters}; warnings: "
        f"{len(caught)}",
    )

    def with_fields(name, **added):
        fields = dict(PassThroughFlowNode.fields)
        fields.update(added)
        return type(
            name,
            (PassThroughFlowNode,),
            {"fields": fields, "type_name": name.lower()},
        )

    int_param = DataArrayMeta(
        kind="parameter", dims=("space",), dtype=np.int64
    )
    counted = with_fields("Probe5IntParam", n_things=int_param)
    kit, exc = attempt(
        lambda: splice(
            [
                NewNode(counted, flows_to=30, node_id=901),
                NewNode(
                    counted,
                    flows_to=50,
                    node_id=902,
                    parameters={"n_things": 2.7},
                ),
            ]
        )
    )
    if kit is None:
        report("5.13 an integer parameter", None, describe(exc))
    else:
        drop_from_registry(kit.graph_class)
        values = kit.parameters["n_things"].values
        report(
            "5.13 an integer parameter",
            values[N_SEG] == 0 and values[N_SEG + 1] == 2,
            f"not given, then given as 2.7: n_things = {fmt(values)}",
        )

    area = dataclasses.replace(int_param, dtype=np.float64, units="acres")
    kit, exc = attempt(
        lambda: splice(
            [
                NewNode(
                    with_fields("Probe5SharedName", seg_cum_area=area),
                    flows_to=30,
                    node_id=901,
                    parameters={"seg_cum_area": 3.0},
                )
            ],
            dis=dis_seg(seg_cum_area=("nsegment", np.arange(10.0, 15.0))),
        )
    )
    report(
        "5.13 a new type's parameter that is also a dis_seg variable",
        isinstance(exc, KeyError),
        describe(exc),
    )

    int_state = DataArrayMeta(
        kind="variable", dims=("space",), dtype=np.int64, restart=True
    )
    kit, exc = attempt(
        lambda: splice(
            [
                NewNode(
                    with_fields("Probe5IntState", n_seen=int_state),
                    flows_to=30,
                    node_id=901,
                    initial_state={"n_seen": 3},
                )
            ]
        )
    )
    if kit is None:
        report(
            "5.13 initial state of an integer variable", None, describe(exc)
        )
    else:
        drop_from_registry(kit.graph_class)
        state = kit.initial_state["n_seen"]
        report(
            "5.13 initial state of an integer variable",
            state.dtype == np.float64,
            f"declared int64; the kit's array is {state.dtype}: "
            f"{fmt(state.values)}",
        )

    kit = splice([NewNode(PassThroughFlowNode, flows_to=30, node_id=999)])
    drop_from_registry(kit.graph_class)
    _, exc = attempt(lambda: kit.pad_weights(np.ones(N_SEG)))
    report("5.13 pad_weights of a 1-D array", exc is not None, describe(exc))


def probe_5_14():
    """A nan observation at an obsin node."""
    graph_class, discretization = hand_graph(
        (ObsInFlowNode,),
        [-1, -1],
        ("nnodes", np.zeros(2, dtype=np.int64)),
    )
    entries = {
        "node_obs_flow": on_time([np.nan, 25.0], 3),
        **lateral(np.full(2, 10.0), 3),
    }
    ran, exc = attempt(
        lambda: run_model(graph_class, discretization, entries, 3)
    )
    if ran is None:
        report("5.14", False, describe(exc))
        return
    _, outflows = ran
    report(
        "5.14",
        outflows[0] == 10.0,
        "observations [nan, 25], inflow 10 at both: node_outflows = "
        f"{fmt(outflows)}, no error with budget='error'",
    )


def main():
    probes = [
        probe_5_1,
        probe_5_2,
        probe_5_3,
        probe_5_4_and_5_11,
        probe_5_5,
        probe_5_7,
        probe_5_9,
        probe_5_10,
        probe_5_12,
        probe_5_13,
        probe_5_14,
    ]
    for probe in probes:
        _, exc = attempt(probe)
        if exc is not None:
            report(f"probe broke ({probe.__name__})", None, describe(exc))
    print()
    for finding, verdict in RESULTS:
        print(f"{verdict:14s} {finding}")


if __name__ == "__main__":
    main()
