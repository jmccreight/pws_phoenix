"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 4
(04_config_contract.md). Each probe runs the case a finding describes
and prints what happened. Its files go in a temporary directory beside
this script, removed at the end.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_04_config_contract.py

Not probed here: 4.4 (needs ModelMPI; it is on the list of the MPI
script). Mermaid text is printed, not parsed: no mermaid parser is
installed. Dot text is parsed by the `dot` program of the environment.
"""

import os
import pathlib as pl
import shutil
import subprocess
import sys
import tempfile
import textwrap

import numpy as np
import xarray as xr
from pws_phoenix.config import load_model_yaml
from pws_phoenix.discretization import Discretization
from pws_phoenix.hydrology.prms_channel import PRMSChannel
from pws_phoenix.hydrology.prms_groundwater import PRMSGroundwater
from pws_phoenix.hydrology.prms_soilzone import PRMSSoilzone
from pws_phoenix.maps import Map
from pws_phoenix.model import Model
from pws_phoenix.model_contract_graph import ModelContractGraph
from pws_phoenix.process import DataArrayMeta, Process
from pws_phoenix.processes_concrete import Lower, Upper

RESULTS: list[tuple[str, str]] = []
DOT = shutil.which("dot") or str(pl.Path(sys.executable).parent / "dot")


def report(finding: str, confirmed: bool | None, observed: str) -> None:
    verdict = {True: "CONFIRMED", False: "NOT CONFIRMED", None: "SEE OUTPUT"}
    RESULTS.append((finding, verdict[confirmed]))
    print(f"[{finding}] {verdict[confirmed]}: {observed}")


def describe(exc: BaseException | None) -> str:
    if exc is None:
        return "no error"
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__module__}.{type(exc).__name__}: {first[:320]}"


def attempt(func):
    """(result, None) or (None, the exception)."""
    try:
        return func(), None
    except Exception as exc:
        return None, exc


def write_yaml(tmp: pl.Path, name: str, text: str) -> pl.Path:
    path = tmp / name
    path.write_text(textwrap.dedent(text))
    return path


def run_dot(text: str) -> tuple[int, str, str]:
    """(return code, first line of stderr, the svg) of `dot -Tsvg`."""
    done = subprocess.run(
        [DOT, "-Tsvg"], input=text, capture_output=True, text=True
    )
    err = done.stderr.strip().splitlines()
    return done.returncode, (err[0][:200] if err else ""), done.stdout


def _meta(kind, units_key="inches", **kw):
    return DataArrayMeta(
        kind=kind, dims=("space",), dtype=np.float64, units=units_key, **kw
    )


def _proc_class(name, fields):
    """A Process with the given fields; `outflow = leak_coef * inflow`
    when it has those three."""

    def advance(self):
        pass

    def calculate(self, dt, time):
        rr = self._refs
        if "outflow" in rr:
            rr["outflow"][:] = rr["leak_coef"] * rr["inflow"]

    body = dict(fields)
    body.update({"advance": advance, "calculate": calculate})
    cls = type(Process)(name, (Process,), body)
    Process._registry.pop(name, None)
    return cls


BUCKET = _proc_class(
    "_Probe4Bucket",
    {
        "leak_coef": _meta("parameter", "fraction"),
        "inflow": _meta("input"),
        "outflow": _meta("variable"),
    },
)
BUCKET_B = _proc_class(
    "_Probe4BucketB",
    {
        "leak_coef": _meta("parameter", "fraction"),
        "inflow": _meta("input"),
        "outflow_b": _meta("variable"),
    },
)


def probe_4_1(tmp):
    """`restart_read` is not resolved relative to the yaml file."""
    path = write_yaml(
        tmp,
        "c41.yaml",
        """
        control:
          restart_read: restart_dir
          output_serial_zarr: out.zarr
        processes: {}
        """,
    )
    _, control, _, _ = load_model_yaml(path)
    rr = control["restart_read"]
    oo = control["output_serial_zarr"]
    report(
        "4.1",
        rr == "restart_dir" and oo == tmp / "out.zarr",
        f"restart_read = {rr!r} ({type(rr).__name__}, as written); "
        f"output_serial_zarr is under the yaml's directory: "
        f"{oo == tmp / 'out.zarr'}",
    )


def probe_4_2(tmp):
    """Unknown keys are dropped without a message."""
    # 0-based connectivity: 2 -> 0 -> 3, 1 -> 3, 3 is the outlet. (The
    # first choice, [2, 2, 3, -1], read as 1-based sends segment 1 to
    # itself, and the load raised networkx's NetworkXUnfeasible.)
    tosegment = np.array([3, 3, 0, -1])
    xr.Dataset({"tosegment": ("segment", tosegment)}).to_netcdf(
        tmp / "dis42.nc"
    )
    path = write_yaml(
        tmp,
        "c42.yaml",
        """
        discretizations:
          segment:
            dims: [segment]
            parameters: dis42.nc
            topo_order: {segment_order: tosegment}
            topo_one_base: false
        control: {}
        processes: {}
        """,
    )
    path_rest = write_yaml(
        tmp,
        "c42a.yaml",
        """
        control:
          not_a_control_key: 7
        processes: {}
        maps:
          mm:
            class: Map
            weights: [[1.0, 0.0], [0.0, 1.0]]
            grid: {space: segment}
            variable: {flow: flow}
            derivation: by hand
        """,
    )
    loaded, exc = attempt(lambda: load_model_yaml(path))
    in_code, exc_code = attempt(
        lambda: Discretization(
            ["segment"],
            parameters=tmp / "dis42.nc",
            topo_order={"segment_order": "tosegment"},
            topo_one_based=False,
        )
    )
    code_order = (
        None
        if in_code is None
        else in_code.parameters["segment_order"].values.tolist()
    )
    if loaded is None:
        report(
            "4.2 misspelled topo_one_base",
            None,
            f"the load raised {describe(exc)}; in code with "
            f"topo_one_based=False: {code_order} ({describe(exc_code)})",
        )
    else:
        yaml_order = loaded[3]["segment"].parameters["segment_order"].values
        report(
            "4.2 misspelled topo_one_base",
            yaml_order.tolist() != code_order,
            f"no message; order from the yaml {yaml_order.tolist()}, "
            f"in code with topo_one_based=False {code_order}",
        )
    loaded, exc = attempt(lambda: load_model_yaml(path_rest))
    if loaded is None:
        report("4.2 map derivation, control key", False, describe(exc))
    else:
        _, control, maps, _ = loaded
        report(
            "4.2 map derivation",
            maps["mm"].derivation is None,
            f"yaml `derivation: by hand` gives Map.derivation = "
            f"{maps['mm'].derivation!r}",
        )
        report(
            "4.2 unknown control key",
            control.get("not_a_control_key") == 7,
            f"control = {control}",
        )
    path = write_yaml(
        tmp,
        "c42b.yaml",
        """
        control: {}
        processes: {}
        map:
          mm:
            class: Map
            weights: [[1.0]]
            grid: {space: segment}
            variable: {flow: flow}
        discretisations:
          segment: {dims: [segment]}
        """,
    )
    loaded, exc = attempt(lambda: load_model_yaml(path))
    report(
        "4.2 misspelled top-level sections",
        loaded is not None and loaded[2] == {} and loaded[3] == {},
        f"`map:` and `discretisations:` load as maps = "
        f"{None if loaded is None else loaded[2]}, discretizations = "
        f"{None if loaded is None else loaded[3]} ({describe(exc)})",
    )


def probe_4_3(tmp):
    """A key written twice is accepted; the last value wins."""
    path = write_yaml(
        tmp,
        "c43.yaml",
        """
        control:
          time_chunk_size: 5
          time_chunk_size: 9
        processes:
          upper:
            class: Upper
            flow: first.nc
          lower:
            class: Lower
          upper:
            class: Upper
            flow: second.nc
        """,
    )
    loaded, exc = attempt(lambda: load_model_yaml(path))
    if loaded is None:
        report("4.3", False, f"the load raised {describe(exc)}")
        return
    process_dict, control, _, _ = loaded
    report(
        "4.3",
        list(process_dict) == ["upper", "lower"]
        and process_dict["upper"]["flow"].name == "second.nc"
        and control["time_chunk_size"] == 9,
        f"no error; processes = {list(process_dict)}, upper's flow = "
        f"{process_dict['upper']['flow'].name}, time_chunk_size = "
        f"{control['time_chunk_size']}",
    )


def probe_4_5(tmp):
    """`dims: hru` without brackets is split into letters."""
    path = write_yaml(
        tmp,
        "c45.yaml",
        """
        discretizations:
          hru:
            dims: hru
          two:
            dims: [two, extra]
        control: {}
        processes: {}
        """,
    )
    loaded, exc = attempt(lambda: load_model_yaml(path))
    if loaded is None:
        report("4.5", False, f"the load raised {describe(exc)}")
        return
    discs = loaded[3]
    times = np.datetime64("2000-01-01") + np.arange(3).astype("timedelta64[D]")
    entry = {
        "class": BUCKET,
        "discretization": "hru",
        "inflow": xr.DataArray(
            np.ones((3, 4)),
            dims=("time", "hru"),
            coords={"time": times},
            attrs={"units": "inches"},
        ),
        "parameters": xr.Dataset(
            {"leak_coef": ("hru", np.full(4, 0.5), {"units": "fraction"})}
        ),
    }
    _, exc = attempt(
        lambda: Model(
            {"bucket": entry}, {}, discretizations={"hru": discs["hru"]}
        )
    )
    report(
        "4.5 dims: hru",
        discs["hru"].dims == ["h", "r", "u"] and exc is not None,
        f"loads with dims = {discs['hru'].dims}; a Model on it: "
        f"{describe(exc)}",
    )
    report(
        "4.5 two dims",
        discs["two"].dims == ["two", "extra"],
        f"`dims: [two, extra]` loads with dims = {discs['two'].dims}",
    )


def probe_4_6(tmp):
    """One read of the weights file per map entry; dim names discarded."""
    stored = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 0.0], [4.0, 0.0, 5.0]])
    # the file says (source, target); the loader wants (target, source)
    xr.Dataset({"ww": (("n_source", "n_target"), stored)}).to_netcdf(
        tmp / "w46.nc"
    )
    path = write_yaml(
        tmp,
        "c46.yaml",
        """
        control: {}
        processes: {}
        maps:
          aa: {class: Map, weights: w46.nc, grid: {space: segment},
               variable: {flow: flow_a}}
          bb: {class: Map, weights: w46.nc, grid: {space: segment},
               variable: {flow: flow_b}}
          cc: {class: Map, weights: w46.nc, grid: {space: segment},
               variable: {flow: flow_c}}
        """,
    )
    calls = []
    real = xr.load_dataset

    def counting(*args, **kwargs):
        calls.append(args[0])
        return real(*args, **kwargs)

    xr.load_dataset = counting
    try:
        loaded, exc = attempt(lambda: load_model_yaml(path))
    finally:
        xr.load_dataset = real
    if loaded is None:
        report("4.6", False, f"the load raised {describe(exc)}")
        return
    maps = loaded[2]
    shared = maps["aa"].weights is maps["bb"].weights
    report(
        "4.6 reads per map",
        len(calls) == 3 and not shared,
        f"{len(calls)} calls of xr.load_dataset for 3 maps of one file; "
        f"maps aa and bb hold the same weights object: {shared}",
    )
    dense = maps["aa"].weights.dense()
    report(
        "4.6 dim names",
        np.array_equal(dense, stored),
        "a file on (n_source, n_target) loads as stored, not "
        f"transposed: {np.array_equal(dense, stored)}",
    )


def _sub_model():
    process_dict = {
        "prms_soilzone": {"class": PRMSSoilzone, "discretization": "nhru"},
        "prms_groundwater": {
            "class": PRMSGroundwater,
            "discretization": "nhru",
        },
        "prms_channel": {"class": PRMSChannel, "discretization": "nsegment"},
    }
    maps = {
        target: Map(
            weights=np.ones((2, 3)),
            grid={"nhru": "nsegment"},
            variable={source: target},
        )
        for target, source in {
            "seg_sroff_vol": "sroff_vol",
            "seg_ssres_flow_vol": "ssres_flow_vol",
            "seg_gwres_flow_vol": "gwres_flow_vol",
        }.items()
    }
    return process_dict, maps


def probe_4_7():
    """The graph's rule for a Map's producer."""
    process_dict, maps = _sub_model()
    graph = ModelContractGraph(process_dict, maps=maps)
    text = graph.to_dot(rankdir="TB")
    bad = [ll.strip() for ll in text.splitlines() if "(nhru)" in ll]
    code, err, _ = run_dot(text)
    report(
        "4.7 the example's sub-model",
        bool(bad) and code != 0,
        f"to_dot() line: {bad[:1]}; dot returns {code}: {err!r}",
    )
    mermaid = [
        ll.strip() for ll in graph.to_mermaid().splitlines() if "(nhru)" in ll
    ]
    report(
        "4.7 the same in mermaid", None, f"to_mermaid() line: {mermaid[:1]}"
    )

    reader = _proc_class(
        "_Probe4Reader",
        {"flow": _meta("input"), "seen": _meta("variable")},
    )
    toy = {
        "reader": {"class": reader},
        "upper": {"class": Upper},
        "lower": {"class": Lower, "discretization": "segment"},
    }
    toy_maps = {
        "mm": Map(
            weights=np.ones((2, 3)),
            grid={"space": "segment"},
            variable={"flow": "flow"},
        )
    }
    graph = ModelContractGraph(toy, maps=toy_maps)
    sources = [src for src, dst, _ in graph.map_edges if dst == "lower"]
    report(
        "4.7 a reader ahead of the owner",
        sources == ["reader"],
        f"the Map edge into `lower` starts at {sources}; `flow` is "
        "Upper's variable",
    )


def probe_4_8():
    """Names go into dot and mermaid without quoting."""
    for key in ("prms-snow", "2nd_channel", "my proc", "a<b", "node", "graph"):
        graph, exc = attempt(
            lambda: ModelContractGraph({key: {"class": BUCKET}})
        )
        if graph is None:
            report(
                f"4.8 key {key!r}", None, f"the graph raised {describe(exc)}"
            )
            continue
        code, err, svg = run_dot(graph.to_dot())
        drawn = f"<title>{key}</title>" in svg
        report(
            f"4.8 key {key!r}",
            code != 0 or not drawn,
            f"dot returns {code}: {err!r}; a node titled {key!r} is "
            f"drawn: {drawn}",
        )
    graph = ModelContractGraph({"space": {"class": BUCKET}})
    lines = [
        ll.strip()
        for ll in graph.to_mermaid().splitlines()
        if ll.strip().startswith(("subgraph space", "space["))
    ]
    report(
        "4.8 key equal to the grid's name",
        len(lines) == 2,
        f"mermaid has both under the id `space`: {lines}",
    )
    graph = ModelContractGraph(
        {
            "one": {"class": BUCKET},
            "two": {"class": BUCKET_B, "discretization": "segment"},
        }
    )
    ext = {gg: list(names) for gg, names in graph.externals.items()}
    text = graph.to_mermaid().splitlines()
    nodes = [
        ll.strip() for ll in text if ll.strip().startswith("ext_inflow([")
    ]
    edges = [
        ll.strip() for ll in text if ll.strip().startswith("ext_inflow -")
    ]
    report(
        "4.8 one input name on two grids",
        len(set(nodes)) == 1 and len(edges) == 2,
        f"external inputs by grid = {ext}; mermaid node lines = {nodes}, "
        f"edges = {edges}",
    )


def probe_4_9():
    """A Map whose target grid hosts no process."""
    maps = {
        "mm": Map(
            weights=np.ones((2, 3)),
            grid={"space": "segment"},
            variable={"flow": "flow"},
        )
    }
    graph, exc = attempt(
        lambda: ModelContractGraph({"upper": {"class": Upper}}, maps=maps)
    )
    if graph is None:
        report("4.9", False, f"the graph raised {describe(exc)}")
        return
    _, exc = attempt(graph.to_dot)
    edge = [
        ll.strip() for ll in graph.to_mermaid().splitlines() if "-.- " in ll
    ]
    report(
        "4.9",
        isinstance(exc, KeyError),
        f"the graph constructs; to_dot(): {describe(exc)}; to_mermaid() "
        f"writes {edge}",
    )


def probe_4_10():
    """`param_up_1` on (month, space) is counted as static."""
    graph = ModelContractGraph({"upper": {"class": Upper}})
    pp = graph.parameters["upper"]
    report(
        "4.10",
        "param_up_1" in pp["static"] and not pp["cyclic"],
        f"Upper's parameters in the graph: {pp}",
    )


def probe_4_11():
    """The graph's own classification against `input_spec`."""
    with_deriv = _proc_class(
        "_Probe4WithDerivation",
        {
            "kk": _meta("parameter", "fraction", derivation="from area"),
            "v_a": _meta("variable"),
        },
    )
    without = _proc_class(
        "_Probe4Without",
        {"kk": _meta("parameter", "fraction"), "v_b": _meta("variable")},
    )
    process_dict = {"aa": {"class": with_deriv}, "bb": {"class": without}}
    graph = ModelContractGraph(process_dict)
    spec = Model.input_spec(process_dict)["required"]["space"]
    in_spec = {key: val["kk"] for key, val in spec.items() if "kk" in val}
    report(
        "4.11 derivable in one node, static in the other",
        graph.parameters["aa"]["derivable"] == ["kk"]
        and graph.parameters["bb"]["static"] == ["kk"],
        f"graph: aa = {graph.parameters['aa']}, bb = "
        f"{graph.parameters['bb']}; input_spec: {in_spec}",
    )
    process_dict = {"upper": {"class": Upper}, "lower": {"class": Lower}}
    graph = ModelContractGraph(process_dict)
    spec = Model.input_spec(process_dict)["required"]["space"]
    in_nodes = sum(
        len(names) for pp in graph.parameters.values() for names in pp.values()
    )
    report(
        "4.11 a shared parameter is counted in every node",
        in_nodes > len(spec["parameters"]),
        f"the nodes' counts add up to {in_nodes}; input_spec lists "
        f"{len(spec['parameters'])} parameters: {sorted(spec['parameters'])}",
    )


def probe_4_12(tmp):
    """Yaml content that is not validated."""
    cases = {
        "a process value that is a number": """
            control: {}
            processes:
              upper: {class: Upper, flow: 3}
            """,
        "an empty `maps:` section": """
            control: {}
            processes: {}
            maps:
            """,
        "an empty file": "",
        "a map entry without `class:`": """
            control: {}
            processes: {}
            maps:
              mm: {weights: [[1.0]], grid: {space: segment},
                   variable: {flow: flow}}
            """,
    }
    for num, (label, text) in enumerate(cases.items()):
        path = write_yaml(tmp, f"c412_{num}.yaml", text)
        _, exc = attempt(lambda path=path: load_model_yaml(path))
        report(f"4.12 {label}", exc is not None, describe(exc))

    path = write_yaml(
        tmp,
        "c412_noclass.yaml",
        """
        control: {}
        processes:
          upper: {discretization: space}
        """,
    )
    loaded, exc = attempt(lambda: load_model_yaml(path))
    if loaded is None:
        report("4.12 a process entry without `class:`", False, describe(exc))
    else:
        _, exc = attempt(lambda: Model(loaded[0], loaded[1]))
        report(
            "4.12 a process entry without `class:`",
            isinstance(exc, KeyError),
            f"loads; the Model: {describe(exc)}",
        )

    path = write_yaml(
        tmp,
        "c412_paths.yaml",
        """
        control:
          output_serial_zarr: out.zarr
        processes:
          aa: {class: Upper, parameters: params.nc}
          bb: {class: Lower, parameters: ./params.nc}
          cc: {class: Lower, parameters: sub/../params.nc}
        maps:
          mm: {class: Map, weights: [[1, 0], [0, 1]],
               grid: {space: segment}, variable: {flow: flow}}
        """,
    )
    process_dict, _, maps, _ = load_model_yaml(path)
    p_a, p_b, p_c = (
        process_dict[kk]["parameters"] for kk in ("aa", "bb", "cc")
    )
    report(
        "4.12 paths are not normalized",
        None,
        f"`params.nc` == `./params.nc`: {p_a == p_b}; `params.nc` == "
        f"`sub/../params.nc`: {p_a == p_c} ({p_c.relative_to(tmp)})",
    )
    report(
        "4.12 inline integer weights",
        None,
        f"the Map's weights have dtype {maps['mm'].weights.dense().dtype}",
    )
    relative = pl.Path(os.path.relpath(path, pl.Path.cwd()))
    _, control, _, _ = load_model_yaml(relative)
    out = control["output_serial_zarr"]
    report(
        "4.12 a relative yaml path",
        not out.is_absolute(),
        f"output_serial_zarr is absolute: {out.is_absolute()}",
    )


def main():
    here = pl.Path(__file__).resolve().parent
    print(f"dot program: {pl.Path(DOT).name}, found: {pl.Path(DOT).exists()}")
    with tempfile.TemporaryDirectory(dir=here) as tmp_name:
        tmp = pl.Path(tmp_name)
        probes = [
            lambda: probe_4_1(tmp),
            lambda: probe_4_2(tmp),
            lambda: probe_4_3(tmp),
            lambda: probe_4_5(tmp),
            lambda: probe_4_6(tmp),
            probe_4_7,
            probe_4_8,
            probe_4_9,
            probe_4_10,
            probe_4_11,
            lambda: probe_4_12(tmp),
        ]
        for probe in probes:
            _, exc = attempt(probe)
            if exc is not None:
                report("probe broke", None, describe(exc))
    print()
    for finding, verdict in RESULTS:
        print(f"{verdict:14s} {finding}")


if __name__ == "__main__":
    main()
