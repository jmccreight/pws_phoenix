"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 14
(14_prms_translate.md). Each probe runs the case a finding describes
and prints what happened.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_14_prms_translate.py

Data: drb_2yr (765 HRUs, 456 segments, 1979-01-01 to 1980-12-31) and,
for the tiled `ag_frac` of 14.10, fgr_ag_2yr. The edited control,
parameter, forcing and artifact files are written to a temporary
directory beside this script and removed at exit; nothing else is
written.

Not probed here: 14.9 and the MPI half of 14.12 (`assemble_mpi.py`
needs mpi4py; the MPI script). 14.13 is run with the download
replaced by a counter (no network). 14.10 is measured on drb; figures
for a larger domain are multiplied out, not run. Every statement of
the findings about what PRMS itself does stays unread.
"""

import contextlib
import hashlib
import io
import os
import pathlib as pl
import tempfile
import time as time_mod
import tracemalloc
import zipfile

import numpy as np
import pws_phoenix.prms_translate.readers as readers
import pws_phoenix.utils.addtl_domain_files as addtl
import xarray as xr
from pws_phoenix.process import Process, _dict_of_kind
from pws_phoenix.prms_translate import prms_units
from pws_phoenix.prms_translate.assemble import (
    assemble_from_control,
    model_from_control,
    prms_parameter_defaults,
)
from pws_phoenix.prms_translate.cbh import load_cbh
from pws_phoenix.prms_translate.control import (
    CBH_ENTRY_TO_INPUT,
    DYNAMIC_PARAM_ENTRIES,
    from_control,
    resolve_classes,
)
from pws_phoenix.prms_translate.dyn_param import (
    forward_fill,
    load_dynamic_parameter,
)
from pws_phoenix.prms_translate.parameters import package_parameters
from pws_phoenix.prms_translate.preprocess import (
    derive_preprocessed,
    verify_preprocessed,
)

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
DRB = DATA / "drb_2yr"
FGR = DATA / "fgr_ag_2yr"
CONTROL = DRB / "nhm.control"
PARAM = DRB / "myparam.param"
RESULTS: list[tuple[str, str]] = []
DT = np.float64(86400.0)
TMP: list[pl.Path] = []
PLACEHOLDERS = ("temp_units", "precip_units", "elev_units", "dday/temp_units")


def report(finding: str, confirmed: bool | None, observed: str) -> None:
    verdict = {True: "CONFIRMED", False: "NOT CONFIRMED", None: "SEE OUTPUT"}
    RESULTS.append((finding, verdict[confirmed]))
    print(f"[{finding}] {verdict[confirmed]}: {observed}", flush=True)


def describe(exc: BaseException | None) -> str:
    if exc is None:
        return "no error"
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    text = f"{type(exc).__module__}.{type(exc).__name__}: {first[:300]}"
    inner = exc.__cause__ or exc.__context__
    if inner is not None:
        text += f" (from {type(inner).__name__}: {str(inner)[:120]})"
    return text


def attempt(func):
    """Run `func` with pyPRMS's printed notices captured; returns
    (result, exception, printed text)."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            result = func()
        return result, None, out.getvalue()
    except Exception as exc:
        return None, exc, out.getvalue()


def quiet(func):
    result, exc, _ = attempt(func)
    if exc is not None:
        raise exc
    return result


def class_names(classes: dict) -> dict[str, str]:
    return {slot: cls.__name__ for slot, cls in classes.items()}


# -- edited text files -------------------------------------------------


def blocks_of(path: pl.Path) -> tuple[list[str], list[list[str]]]:
    """A PRMS control or parameter file as its lines before the first
    `####` and the list of its `####` blocks (delimiter not kept)."""
    lines = path.read_text().splitlines()
    first = next(ii for ii, ll in enumerate(lines) if ll.strip() == "####")
    blocks: list[list[str]] = []
    for line in lines[first:]:
        if line.strip() == "####":
            blocks.append([])
        else:
            blocks[-1].append(line)
    return lines[:first], blocks


def write_blocks(
    fname: str, header: list[str], blocks: list[list[str]]
) -> pl.Path:
    lines = list(header)
    for block in blocks:
        lines.append("####")
        lines.extend(block)
    path = TMP[0] / fname
    path.write_text("\n".join(lines) + "\n")
    return path


def write_control(
    fname: str,
    edits: dict[str, list[str]] | None = None,
    rename: dict[str, str] | None = None,
) -> pl.Path:
    """A copy of drb's nhm.control with its file entries made absolute.
    `edits`: name -> the whole replacement block (name line, count,
    type, values), appended when the control has no such entry.
    `rename`: name -> the name line to write in its place."""
    header, blocks = blocks_of(CONTROL)
    edits = dict(edits or {})
    rename = rename or {}
    paths = set(CBH_ENTRY_TO_INPUT) | {"param_file"}
    out = []
    for block in blocks:
        if not block:
            continue
        name = block[0]
        if name in edits:
            block = edits.pop(name)
        elif name in paths and block[2].strip() == "4":
            block = block[:3] + [str(DRB / vv) for vv in block[3:]]
        if name in rename:
            block = [rename[name]] + block[1:]
        out.append(block)
    out.extend(edits.values())
    return write_blocks(fname, header, out)


def write_params(
    fname: str,
    set_scalar: dict[str, int] | None = None,
    drop: tuple[str, ...] = (),
) -> pl.Path:
    """A copy of drb's myparam.param with scalar parameters set and
    whole parameter blocks removed."""
    header, blocks = blocks_of(PARAM)
    set_scalar = set_scalar or {}
    out = []
    in_parameters = False
    for block in blocks:
        name = block[0].split()[0] if block and block[0].split() else ""
        if in_parameters and name in drop:
            continue
        if in_parameters and name in set_scalar:
            block = list(block)
            last = max(ii for ii, ll in enumerate(block) if ll.strip())
            block[last] = str(set_scalar[name])
        if any(ll.strip("* ") == "Parameters" for ll in block):
            in_parameters = True
        out.append(block)
    return write_blocks(fname, header, out)


_CACHE: dict = {}


def base_config():
    if "cfg" not in _CACHE:
        _CACHE["cfg"] = quiet(
            lambda: from_control(readers.load_control(CONTROL), CONTROL)
        )
    return _CACHE["cfg"]


def base_params() -> xr.Dataset:
    if "params" not in _CACHE:
        _CACHE["params"] = quiet(
            lambda: readers.load_parameters(base_config().param_files)
        )
    return _CACHE["params"]


def raw_units() -> dict[str, str]:
    """drb's parameters -> PRMS's own units string, before translation."""
    if "raw" not in _CACHE:
        readers._ensure_f64_parse()
        ds = quiet(lambda: readers._parse_one(PARAM, {}))
        _CACHE["raw"] = {
            str(nn): str(ds[nn].attrs.get("units", "")).strip()
            for nn in ds.data_vars
        }
    return _CACHE["raw"]


def artifacts() -> xr.Dataset:
    if "artifacts" not in _CACHE:
        params = prms_parameter_defaults(base_params())
        _CACHE["artifacts"] = derive_preprocessed(params, stream_temp=False)
    return _CACHE["artifacts"]


def declared_parameters(classes) -> dict[str, list[str]]:
    """parameter name -> the classes that declare it."""
    out: dict[str, list[str]] = {}
    for cls in classes:
        for name in _dict_of_kind(cls, "parameter"):
            out.setdefault(name, []).append(cls.__name__)
    return out


# -- probes ------------------------------------------------------------


def probe_14_1():
    md = readers.prms_metadata()["parameters"]
    in_md = {
        ph: sorted(
            str(nn)
            for nn, meta in md.items()
            if str(meta.get("units", "")).strip() == ph
        )
        for ph in PLACEHOLDERS
    }
    raw = raw_units()
    in_file = {
        ph: sorted(nn for nn, uu in raw.items() if uu == ph)
        for ph in PLACEHOLDERS
    }
    cfg = base_config()
    declared = declared_parameters(cfg.classes.values())
    for ph in PLACEHOLDERS:
        used = [nn for nn in in_file[ph] if nn in declared]
        print(
            f"  metadata units {ph!r}: {len(in_md[ph])} parameters in "
            f"pyPRMS's metadata {in_md[ph]}; {len(in_file[ph])} in drb's "
            f"file {in_file[ph]}; declared by a selected class: {used}"
        )

    prcp = quiet(lambda: load_cbh(DRB / "prcp.cbh"))
    print(
        "  load_cbh(prcp.cbh): attrs['units'] = "
        f"{prcp.attrs.get('units')!r}; its signature takes no flags"
    )

    # precip_units = 1 in the file as it is
    as_is = write_params("precip1.param", {"precip_units": 1})
    _, exc_as_is, _ = attempt(lambda: readers.load_parameters(as_is))
    print(
        "  precip_units = 1, drb's file otherwise as it is: "
        f"load_parameters gives {describe(exc_as_is)}"
    )
    # the same file without the parameters that carry the placeholder
    carriers = tuple(in_file["precip_units"])
    bare = write_params(
        "precip1_bare.param", {"precip_units": 1}, drop=carriers
    )
    ctl = write_control(
        "precip1_bare.control",
        {"param_file": ["param_file", "1", "4", str(bare)]},
    )
    model, exc_bare, _ = attempt(
        lambda: model_from_control(ctl, {"units": "check"})
    )
    built = model is not None
    print(
        f"  precip_units = 1 and the {len(carriers)} carrier(s) "
        f"{list(carriers)} removed from the file: model_from_control "
        f"with control['units'] = 'check' gives {describe(exc_bare)}"
    )
    if built:
        prcp_in = [kk for kk in model.inputs_dict if str(kk) == "prcp"]
        units = (
            model.inputs_dict[prcp_in[0]].data.attrs.get("units")
            if prcp_in
            else "not found"
        )
        print(f"    the model's prcp input is stamped {units!r}")

    # temp_units = 1
    degc = write_params("temp1.param", {"temp_units": 1})
    ctl_c = write_control(
        "temp1.control", {"param_file": ["param_file", "1", "4", str(degc)]}
    )
    _, exc_params_c, _ = attempt(lambda: readers.load_parameters(degc))
    _, exc_c, _ = attempt(lambda: assemble_from_control(ctl_c))
    print(
        f"  temp_units = 1: load_parameters gives {describe(exc_params_c)};"
        f" assemble_from_control gives {describe(exc_c)}"
    )
    # a flag parameter left out
    noflag = write_params("noflag.param", drop=("temp_units",))
    _, exc_noflag, _ = attempt(lambda: readers.load_parameters(noflag))
    print(
        "  the temp_units parameter removed from the file: "
        f"load_parameters gives {describe(exc_noflag)}"
    )
    confirmed = (
        prcp.attrs.get("units") == "inches"
        and isinstance(exc_as_is, NotImplementedError) == bool(carriers)
        and built
        and exc_params_c is None
        and isinstance(exc_c, ValueError)
        and isinstance(exc_noflag, ValueError)
    )
    report(
        "14.1",
        confirmed,
        "metric precipitation stops the translation only through the "
        f"{len(carriers)} parameter(s) of the file whose metadata units "
        "are 'precip_units'; without them the model is built with the "
        "precipitation stamped inches. temp_units = 1 stops in "
        "package_parameters; a missing flag parameter raises ValueError.",
    )


def cut_cbh(name: str, year: str) -> pl.Path:
    lines = (DRB / f"{name}.cbh").read_text().splitlines()
    mark = next(ii for ii, ll in enumerate(lines) if ll.startswith("####"))
    kept = lines[: mark + 1] + [
        ll for ll in lines[mark + 1 :] if ll.split() and ll.split()[0] == year
    ]
    path = TMP[0] / f"{name}_{year}.cbh"
    path.write_text("\n".join(kept) + "\n")
    return path


def run_until_error(model, n_days: int):
    for tt in range(n_days):
        try:
            model.step(DT)
        except Exception as exc:
            return tt, exc
    return n_days, None


def probe_14_2():
    cfg = base_config()
    input_to_file = {
        vv: pl.Path(cfg.cbh_paths[vv]).stem
        for vv in ("prcp", "tmax", "tmin")
        if vv in cfg.cbh_paths
    }
    base = quiet(lambda: model_from_control(CONTROL))
    keys = [str(kk) for kk in base.inputs_dict]
    first = keys[0]
    print(
        f"  unedited: model.ntime = {base.ntime}; inputs_dict keys "
        f"{keys}; the clock is set from {first!r}"
    )
    full_tmin = quiet(lambda: load_cbh(DRB / "tmin.cbh"))
    row_1979 = full_tmin.sel(time="1979-01-01").values
    row_1980 = full_tmin.sel(time="1980-01-01").values

    other = "tmin" if first != "tmin" else "tmax"
    short = cut_cbh(input_to_file[other], "1980")
    kit, exc_kit, _ = attempt(
        lambda: assemble_from_control(CONTROL, cbh_paths={other: short})
    )
    if exc_kit is not None:
        report("14.2", False, f"the assembly raised: {describe(exc_kit)}")
        return
    entry = next(ee[other] for ee in kit.process_dict.values() if other in ee)
    model, exc_build, _ = attempt(kit.model)
    print(
        f"  {other} file cut to 1980: the kit's {other} has "
        f"{entry.sizes['time']} rows from "
        f"{str(entry['time'].values[0])[:10]}; Model build: "
        f"{describe(exc_build)}"
    )
    shifted = False
    stopped = None
    if model is not None:
        print(
            f"    model.ntime = {model.ntime}, model day 0 = "
            f"{str(model.times.values[0])[:10]}"
        )
        model.advance()
        current = model.inputs_dict[other]._current
        if other == "tmin":
            shifted = bool(np.array_equal(current, row_1980))
            print(
                "    after the first advance() the tmin buffer equals "
                f"the file's row of 1980-01-01: {shifted}; of "
                f"1979-01-01: {bool(np.array_equal(current, row_1979))}"
            )
        rerun = quiet(
            lambda: model_from_control(CONTROL, cbh_paths={other: short})
        )
        stopped, exc_run = run_until_error(rerun, base.ntime)
        print(
            f"    run of {base.ntime} steps: {stopped} completed, then "
            f"{describe(exc_run)}"
        )

    # the short file as the FIRST input
    ended = None
    if first in input_to_file:
        short_first = cut_cbh(input_to_file[first], "1980")
        model_first, exc_first, _ = attempt(
            lambda: model_from_control(CONTROL, cbh_paths={first: short_first})
        )
        if model_first is None:
            print(
                f"  {first} (the first input) cut to 1980: "
                f"{describe(exc_first)}"
            )
        else:
            ended, exc_end = run_until_error(model_first, base.ntime)
            print(
                f"  {first} (the first input) cut to 1980: model.ntime = "
                f"{model_first.ntime}, model day 0 = "
                f"{str(model_first.times.values[0])[:10]}; run of "
                f"{base.ntime} steps: {ended} completed, then "
                f"{describe(exc_end)}"
            )
    report(
        "14.2",
        model is not None and (shifted or other != "tmin"),
        f"a {other} file that starts 1980-01-01 under a window that "
        "starts 1979-01-01 gives no error at assembly or at the Model "
        f"build; its first row is served on model day 0 and the run "
        f"stops after {stopped} steps. With the short file as the first "
        f"input the run has {ended} completed steps.",
    )


def probe_14_3():
    base = class_names(base_config().classes)
    md = readers.prms_metadata()["control"]

    # a trailing blank on a name line
    path = write_control("blank.control", rename={"dprst_flag": "dprst_flag "})
    ctl, exc, printed = attempt(lambda: readers.load_control(path))
    cfg, exc_cfg, _ = attempt(lambda: from_control(ctl, path))
    got = class_names(cfg.classes) if cfg else {}
    changed = {
        kk: (base[kk], got.get(kk)) for kk in base if base[kk] != got.get(kk)
    }
    print(
        f"  name line 'dprst_flag ' (trailing blank): load_control "
        f"{describe(exc)}; printed: {printed.strip()[:200]!r}; from_control "
        f"{describe(exc_cfg)}; classes that changed: {changed}"
    )

    # a dyn_*_flag pyPRMS does not know, set to 1
    path_dyn = write_control(
        "dyn_unknown.control",
        {"dyn_foo_flag": ["dyn_foo_flag", "1", "1", "1"]},
    )
    ctl_dyn, exc_dyn, printed_dyn = attempt(
        lambda: readers.load_control(path_dyn)
    )
    cfg_dyn, exc_cfg_dyn, _ = attempt(lambda: from_control(ctl_dyn, path_dyn))
    same_dyn = cfg_dyn is not None and class_names(cfg_dyn.classes) == base
    print(
        "  dyn_foo_flag = 1 (not in the metadata): load_control "
        f"{describe(exc_dyn)}; printed: {printed_dyn.strip()[:200]!r}; "
        f"from_control {describe(exc_cfg_dyn)}; same classes as the "
        f"unedited control: {same_dyn}"
    )

    # the guard at work: a dyn_*_flag the metadata knows, not translated
    known_dyn = sorted(
        str(nn)
        for nn in md
        if str(nn).startswith("dyn_")
        and str(nn).endswith("_flag")
        and str(nn) not in DYNAMIC_PARAM_ENTRIES
    )
    guard_exc = None
    if known_dyn:
        name = known_dyn[0]
        path_known = write_control(
            "dyn_known.control", {name: [name, "1", "1", "1"]}
        )
        ctl_known, _, _ = attempt(lambda: readers.load_control(path_known))
        _, guard_exc, _ = attempt(lambda: from_control(ctl_known, path_known))
        print(
            f"  {name} = 1 (in the metadata, one of {len(known_dyn)} not "
            f"translated): from_control {describe(guard_exc)}"
        )
    report(
        "14.3",
        bool(changed) and same_dyn and exc_cfg_dyn is None,
        "a name line with a trailing blank loses the entry and the "
        f"classes change ({changed}); an unknown dyn_*_flag set to 1 is "
        "removed with a printed list and the model is the unedited one; "
        "a dyn_*_flag the metadata knows raises "
        f"{type(guard_exc).__name__ if guard_exc else 'nothing'}.",
    )


def probe_14_4():
    base = class_names(base_config().classes)
    md = readers.prms_metadata()["control"]
    named = [
        "cascade_flag",
        "cascadegw_flag",
        "frozen_flag",
        "glacier_flag",
        "snarea_curve_flag",
        "gwr_swale_flag",
        "orad_flag",
        "snow_cbh_flag",
    ] + sorted(str(nn) for nn in md if str(nn).endswith("_transferON_OFF"))
    known = [nn for nn in named if nn in md]
    unknown = [nn for nn in named if nn not in md]
    print(
        f"  in pyPRMS's control metadata: {known}; not in it (such an "
        f"entry is removed, 14.3): {unknown}"
    )
    edits = {nn: [nn, "1", "1", "1"] for nn in known}
    edits["model_mode"] = ["model_mode", "1", "4", "GSFLOW"]
    path = write_control("flags.control", edits)
    ctl, exc, _ = attempt(lambda: readers.load_control(path))
    cfg, exc_cfg, _ = attempt(lambda: from_control(ctl, path))
    same = cfg is not None and class_names(cfg.classes) == base
    print(
        f"  {len(known)} flags set to 1 and model_mode = GSFLOW: "
        f"load_control {describe(exc)}; from_control {describe(exc_cfg)};"
        f" same classes as the unedited control: {same}"
    )
    # one flag at a time, where the whole set raised
    if not same:
        for nn, block in edits.items():
            one = write_control("one_flag.control", {nn: block})
            ctl_one, exc_one, _ = attempt(lambda: readers.load_control(one))
            cfg_one, exc_cfg_one, _ = attempt(
                lambda: from_control(ctl_one, one)
            )
            ok = cfg_one is not None and class_names(cfg_one.classes) == base
            print(
                f"    {nn} alone: {describe(exc_one or exc_cfg_one)}; "
                f"same classes: {ok}"
            )

    # a flag with a third value
    path_humid = write_control(
        "humid2.control",
        {
            "stream_temp_flag": ["stream_temp_flag", "1", "1", "1"],
            "strmtemp_humidity_flag": [
                "strmtemp_humidity_flag",
                "1",
                "1",
                "2",
            ],
        },
    )
    ctl_h, exc_h, _ = attempt(lambda: readers.load_control(path_humid))
    cfg_h, exc_cfg_h, _ = attempt(lambda: from_control(ctl_h, path_humid))
    leaf = (
        cfg_h.classes.get("prms_stream_temp").__name__
        if cfg_h is not None and "prms_stream_temp" in cfg_h.classes
        else describe(exc_h or exc_cfg_h)
    )
    print(
        "  stream_temp_flag = 1, strmtemp_humidity_flag = 2: the "
        f"stream-temperature class is {leaf}"
    )
    # text scan for the constant nothing reads
    uses = text_uses("_IGNORED_SLOTS")
    print(f"  '_IGNORED_SLOTS' in the package's .py files: {uses}")
    report(
        "14.4",
        same and leaf == "PRMSStreamTempSegHumidity",
        f"a control that sets {len(known)} physics flags and model_mode "
        "= GSFLOW builds the same classes with no message; "
        "strmtemp_humidity_flag = 2 selects PRMSStreamTempSegHumidity; "
        f"_IGNORED_SLOTS appears on {sum(uses.values())} line(s).",
    )


def text_uses(word: str) -> dict[str, int]:
    out = {}
    for path in sorted((ROOT / "pws_phoenix").rglob("*.py")):
        count = sum(1 for ll in path.read_text().splitlines() if word in ll)
        if count:
            out[str(path.relative_to(ROOT))] = count
    return out


def probe_14_5():
    params = base_params()
    kit = quiet(lambda: assemble_from_control(CONTROL))
    reached: set[str] = set()
    for entry in kit.process_dict.values():
        if "parameters" in entry:
            reached |= {str(nn) for nn in entry["parameters"].data_vars}
    for dis in kit.discretizations.values():
        if dis.parameters is not None:
            reached |= {str(nn) for nn in dis.parameters.data_vars}
    in_file = {str(nn) for nn in params.data_vars}
    state_sources = {"gwstor_init", "segment_flow_init"} & in_file
    weights_sources = {"hru_segment", "hru_area", "tosegment", "seg_close"}
    unreached = sorted(
        in_file
        - reached
        - state_sources
        - set(prms_units.FLAG_PARAMETERS)
        - weights_sources
    )
    print(
        f"  drb's file holds {len(in_file)} parameters; "
        f"{len(in_file & reached)} reach a process or a grid, "
        f"{len(state_sources)} become initial state "
        f"({sorted(state_sources)}); {len(unreached)} reach nothing and "
        f"are named in no message: {unreached}"
    )
    named = [
        "snowpack_init",
        "stream_tave_init",
        "obsin_segment",
        "gwsink_coef",
    ]
    print(
        "  of the finding's examples, in the file and unreached: "
        f"{[nn for nn in named if nn in unreached]}; not in the file: "
        f"{[nn for nn in named if nn not in in_file]}"
    )
    hru_type = params["hru_type"].values
    codes, counts = np.unique(hru_type, return_counts=True)
    print(
        "  hru_type on drb: "
        f"{dict(zip(codes.tolist(), counts.tolist()))}; seg_close unique "
        f"values: {np.unique(params['seg_close'].values).tolist()[:6]}"
    )
    cls = kit.process_dict["prms_groundwater"]["class"]
    victim = sorted(_dict_of_kind(cls, "parameter"))[0]
    _, exc, _ = attempt(
        lambda: package_parameters(
            params.drop_vars(victim), {"prms_groundwater": cls}
        )
    )
    print(
        f"  a declared parameter ({victim}) absent from the file: "
        f"package_parameters gives {describe(exc)}"
    )
    report(
        "14.5",
        bool(unreached) and isinstance(exc, KeyError),
        f"{len(unreached)} of the {len(in_file)} parameters of drb's "
        "file reach no process, grid or initial state, and nothing lists "
        "them; a declared parameter absent from the file raises KeyError.",
    )


def probe_14_6():
    def dyn(dates, values):
        return xr.DataArray(
            np.array(values, dtype=float)[:, None],
            dims=("time", "nhru"),
            coords={"time": np.array(dates, dtype="datetime64[D]")},
        )

    times = np.arange(np.datetime64("1980-01-01"), np.datetime64("1988-01-01"))

    def on(filled, day):
        return float(filled.sel(time=np.datetime64(day)).values[0])

    late = forward_fill(
        dyn(["1985-01-01", "1986-01-01", "1987-01-01"], [1.0, 2.0, 3.0]), times
    )
    before = on(late, "1980-01-01")
    print(
        "  records at 1985, 1986, 1987 with values 1, 2, 3; run from "
        f"1980-01-01: the value served on 1980-01-01 is {before} (the "
        f"1985 record) on {int((late.values[:, 0] == 1.0).sum()) - 365} "
        "days before the first record"
    )
    unsorted = forward_fill(
        dyn(["1985-01-01", "1987-01-01", "1986-01-01"], [1.0, 3.0, 2.0]), times
    )
    wrong = {
        day: on(unsorted, day)
        for day in ("1985-06-01", "1986-06-01", "1987-06-01")
    }
    print(
        "  the same records written in the order 1985, 1987, 1986: "
        f"served on 1 June of 1985, 1986, 1987: {wrong} (by date: 1.0, "
        "2.0, 3.0); no error"
    )
    twice = forward_fill(
        dyn(["1985-01-01", "1986-01-01", "1986-01-01"], [1.0, 2.0, 3.0]), times
    )
    print(
        "  the date 1986-01-01 twice with values 2 and 3: served on "
        f"1986-06-01: {on(twice, '1986-06-01')}; no error"
    )

    # frost flags under transp_tindex
    ctl = quiet(lambda: readers.load_control(CONTROL))
    modules = dict(ctl.modules)
    classes, exc, _ = attempt(
        lambda: resolve_classes(
            modules,
            {
                "dprst_flag": 1,
                "dyn_springfrost_flag": 1,
                "dyn_fallfrost_flag": 1,
            },
        )
    )
    atmosphere = classes["prms_atmosphere"] if classes else None
    consumes = (
        sorted({"spring_frost", "fall_frost"} & set(atmosphere.get_inputs()))
        if atmosphere
        else None
    )
    print(
        f"  transp_module = {modules.get('transp_module')!r} with both "
        f"dyn frost flags = 1: resolve_classes gives {describe(exc)}, "
        f"atmosphere class "
        f"{atmosphere.__name__ if atmosphere else None}, which takes of "
        f"the two frost inputs: {consumes}"
    )
    bad_order = wrong != {
        "1985-06-01": 1.0,
        "1986-06-01": 2.0,
        "1987-06-01": 3.0,
    }
    report(
        "14.6",
        before == 1.0 and bad_order and exc is None and consumes == [],
        "the first record is served on every day before its date; "
        f"records out of order give {wrong} with no error; the frost "
        "flags under transp_tindex do not raise and select a class that "
        "takes neither frost input.",
    )


def probe_14_7():
    def read(fname: str, text: str):
        path = TMP[0] / fname
        path.write_text(text)
        return attempt(lambda: load_dynamic_parameter(path))

    rows = "1980 1 1 0.1 0.2 0.3\n1981 1 1 0.4 0.5 0.6\n"
    ids, exc_ids, _ = read(
        "ids.param", "a header\n5307 5308 5309\n####\n" + rows
    )
    print(
        "  header line '5307 5308 5309' ahead of the #### marker: "
        f"{describe(exc_ids)}"
    )
    year, exc_year, _ = read(
        "year.param", "a header\n1980 1 2 3 4 5\n####\n" + rows
    )
    print(
        "  header line '1980 1 2 3 4 5' ahead of the #### marker: "
        f"{describe(exc_year)}"
    )
    marked, exc_marked, _ = read(
        "marked.param", "a header\nid_a id_b id_c\n####\n" + rows
    )
    plain, exc_plain, _ = read(
        "plain.param", "a header\nid_a id_b id_c\n" + rows
    )
    print(
        "  ids that are not numbers: with the marker "
        f"{describe(exc_marked)}, shape "
        f"{None if marked is None else marked.shape}; without it "
        f"{describe(exc_plain)}, shape "
        f"{None if plain is None else plain.shape}"
    )
    report(
        "14.7",
        isinstance(exc_ids, ValueError)
        and isinstance(exc_year, ValueError)
        and exc_marked is None
        and exc_plain is None,
        "a header line of ids that starts with a 4-digit number is "
        f"taken for data: {describe(exc_ids)[:110]} / "
        f"{describe(exc_year)[:110]}. Neither message names the header.",
    )


def probe_14_8():
    params = prms_parameter_defaults(base_params())
    good = artifacts()
    _, exc_good, _ = attempt(lambda: verify_preprocessed(good, params))

    reversed_order = good.copy(deep=True)
    reversed_order["segment_order"].values[:] = good["segment_order"].values[
        ::-1
    ]
    _, exc_stamped, _ = attempt(
        lambda: verify_preprocessed(reversed_order, params)
    )

    def is_stamp(key: str) -> bool:
        return key in ("digest", "derivation") or key.startswith(
            "derived_from_"
        )

    # the stamps removed; the other attributes (the shape of each
    # weights matrix) kept
    unstamped = reversed_order.copy(deep=True)
    for name in unstamped.data_vars:
        unstamped[name].attrs = {
            kk: vv
            for kk, vv in unstamped[name].attrs.items()
            if not is_stamp(kk)
        }
    left = sorted(
        {kk for nn in unstamped.data_vars for kk in unstamped[nn].attrs}
    )
    # every attribute removed
    bare = reversed_order.copy(deep=True)
    for name in bare.data_vars:
        bare[name].attrs = {}
    _, exc_unstamped, _ = attempt(
        lambda: verify_preprocessed(unstamped, params)
    )
    _, exc_bare, _ = attempt(lambda: verify_preprocessed(bare, params))
    print(f"  verify_preprocessed, artifacts as derived: {describe(exc_good)}")
    print(f"  segment_order reversed, stamps kept: {describe(exc_stamped)}")
    print(
        "  segment_order reversed, the stamps (digest, derivation, "
        f"derived_from_*) removed, attributes left {left}: "
        f"{describe(exc_unstamped)}; every attribute removed: "
        f"{describe(exc_bare)}"
    )

    def assembled(dataset, fname):
        path = TMP[0] / fname
        dataset.to_netcdf(path)
        kit, exc_kit, _ = attempt(
            lambda: assemble_from_control(CONTROL, preprocessed=path)
        )
        if kit is None:
            return exc_kit, False, "not reached"
        seg = kit.discretizations["nsegment"].parameters["segment_order"]
        used = bool(
            np.array_equal(seg.values, good["segment_order"].values[::-1])
        )
        _, exc_model, _ = attempt(kit.model)
        return exc_kit, used, describe(exc_model)

    exc_kit, used, build = assembled(unstamped, "unstamped_artifacts.nc")
    print(
        "  the file without stamps given as preprocessed=: "
        f"assemble_from_control {describe(exc_kit)}; the segment grid "
        f"holds the reversed order: {used}; Model build: {build}"
    )
    exc_kit_bare, _, _ = assembled(bare, "bare_artifacts.nc")
    print(
        "  the file without any attribute given as preprocessed=: "
        f"assemble_from_control {describe(exc_kit_bare)}"
    )
    exc_missing, _, _ = assembled(
        unstamped.drop_vars("weights_vol_rows"), "missing_artifacts.nc"
    )
    print(f"  the file without weights_vol_rows: {describe(exc_missing)}")
    report(
        "14.8",
        exc_good is None
        and isinstance(exc_stamped, ValueError)
        and exc_unstamped is None
        and exc_bare is None
        and exc_kit is None
        and used,
        "a reversed segment_order raises when the stamps are present "
        "and verifies when they are removed; the assembly then puts it "
        f"on the segment grid (Model build: {build[:80]}). With EVERY "
        "attribute removed the verification also passes, and the "
        f"assembly stops at the weights: {describe(exc_kit_bare)[:60]}.",
    )


def probe_14_10():
    path = DRB / "prcp.cbh"
    start = time_mod.perf_counter()
    da = quiet(lambda: load_cbh(path))
    seconds = time_mod.perf_counter() - start
    final = da.values.nbytes
    tracemalloc.start()
    quiet(lambda: load_cbh(path))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    n_values = da.values.size
    big = 114958 * 17167
    print(
        f"  load_cbh(prcp.cbh), {da.sizes['time']} x {da.sizes['nhru']}: "
        f"{seconds:.2f} s; the float64 result is {final / 1e6:.2f} MB; "
        f"traced peak {peak / 1e6:.2f} MB = {peak / final:.1f} times "
        "the result"
    )
    print(
        "    multiplied out to 114,958 x 17,167 values (not run): "
        f"result {big * 8 / 1e9:.1f} GB, peak "
        f"{big * 8 * peak / final / 1e9:.0f} GB, "
        f"{seconds * big / n_values / 60:.0f} minutes per file"
    )
    tiled = None
    kit, exc, _ = attempt(
        lambda: assemble_from_control(FGR / "spinup.control")
    )
    if kit is None:
        print(f"  fgr_ag_2yr spinup.control: {describe(exc)}")
    else:
        found = [
            (slot, ee["ag_frac"])
            for slot, ee in kit.process_dict.items()
            if isinstance(ee.get("ag_frac"), xr.DataArray)
        ]
        if found:
            slot, arr = found[0]
            vals = arr.values
            held = vals if vals.base is None else vals.base
            tiled = bool((vals == vals[0]).all()) and (
                held.nbytes >= vals.nbytes
            )
            print(
                f"  fgr_ag_2yr spinup.control (flags "
                f"{sorted(kit.config.dyn_param_paths)} dynamic): ag_frac "
                f"given to {slot} is {vals.shape}, {vals.nbytes / 1e6:.2f} "
                f"MB, every row equal to row 0: "
                f"{bool((vals == vals[0]).all())}, the memory behind it: "
                f"{held.nbytes / 1e6:.2f} MB; one row is {vals[0].nbytes / 1e3:.1f}"
                " kB"
            )
        else:
            print("  fgr_ag_2yr spinup.control: no ag_frac input entry")
    report(
        "14.10",
        None,
        f"load_cbh peaks at {peak / final:.1f} times its float64 result "
        f"on drb; the static ag_frac served as an input is a full "
        f"(time, nhru) array of identical rows: {tiled}.",
    )


def probe_14_11():
    md = readers.prms_metadata()["parameters"]
    raw = raw_units()
    flags_f = {"temp_units": 0, "precip_units": 0, "elev_units": 1}
    flags_c = flags_f | {"temp_units": 1}

    def md_units(name):
        return str(md[name].get("units", "")).strip() if name in md else None

    # item 1
    slope = prms_units.resolve(
        "radadj_slope", md_units("radadj_slope"), flags_c
    )
    dday = prms_units.resolve("dday_slope", md_units("dday_slope"), flags_c)
    print(
        f"  item 1, temp_units = 1: radadj_slope (PRMS "
        f"{md_units('radadj_slope')!r}) -> {slope!r}; dday_slope (PRMS "
        f"{md_units('dday_slope')!r}) -> {dday!r}"
    )
    # item 2
    registry = list(Process._registry.values())
    declared = declared_parameters(registry)
    internal = {
        nn: [
            cc.__name__
            for cc in registry
            if nn in _dict_of_kind(cc, "parameter_internal")
        ]
        for nn in ("tsi", "lso")
    }
    print(
        "  item 2: tsi / lso in pyPRMS's parameter metadata: "
        f"{'tsi' in md} / {'lso' in md}; in drb's file: {'tsi' in raw} / "
        f"{'lso' in raw}; declared kind='parameter' by: "
        f"{declared.get('tsi', [])} / {declared.get('lso', [])}; declared "
        f"kind='parameter_internal' by: {internal}"
    )
    # item 3 and the strings the review did not read
    names = (
        "tmax_cbh_adj tmin_cbh_adj tmax_allrain_offset transp_tmax "
        "seg_humidity segshade_sum segshade_win gw_tau ss_tau depth_alpha "
        "depth_m"
    ).split()
    print("  items 3 and 5, PRMS string -> key (temp_units = 0) | declared:")
    for name in names:
        key, exc, _ = attempt(
            lambda name=name: prms_units.resolve(name, md_units(name), flags_f)
        )
        decl = sorted(
            {
                f"{_dict_of_kind(cc, 'parameter')[name].units}"
                for cc in registry
                if name in _dict_of_kind(cc, "parameter")
            }
        )
        print(
            f"    {name}: {md_units(name)!r} -> "
            f"{key if exc is None else describe(exc)!r} | {decl}"
        )
    # item 5: every registered class against the metadata
    packaged = {cc.__name__ for cc in base_config().classes.values()}
    disagree = []
    judged = 0
    for cls in registry:
        for name, meta in _dict_of_kind(cls, "parameter").items():
            if name not in md:
                continue
            key, exc, _ = attempt(
                lambda name=name: prms_units.resolve(
                    name, md_units(name), flags_f
                )
            )
            stamped = key if key is not None else md_units(name)
            judged += 1
            if exc is not None or not prms_units.agree(meta.units, stamped):
                disagree.append((cls.__name__, name, meta.units, stamped))
    print(
        f"  item 5: {judged} (class, parameter) pairs of the "
        f"{len(registry)} registered classes are in pyPRMS's metadata; "
        f"{len(disagree)} would raise in package_parameters (class, "
        "parameter, declared, translated):"
    )
    for row in disagree:
        mark = "" if row[0] in packaged else "  [class not selected on drb]"
        print(f"    {row}{mark}")
    # items 4 and 6
    fraction = prms_units.resolve("not_a_table_name", "fraction")
    both = (
        prms_units.agree("fraction", "none"),
        prms_units.agree("none", "fraction"),
    )
    print(
        f"  item 4: resolve(<any name>, 'fraction') = {fraction!r}; item "
        f"6: agree('fraction', 'none') and the reverse = {both}"
    )
    report(
        "14.11",
        slope == "dday/delta_degF"
        and dday != slope
        and "tsi" not in md
        and "lso" not in md
        and fraction is None
        and both == (True, True),
        f"item 1: {slope!r} against {dday!r}; item 2: tsi and lso are in "
        "neither pyPRMS's metadata nor any kind='parameter' declaration; "
        f"items 4 and 6 as written; {len(disagree)} declarations of "
        "registered classes disagree with the translated metadata units.",
    )


def probe_14_12():
    store = TMP[0] / "never_written.zarr"
    kit = quiet(
        lambda: assemble_from_control(
            CONTROL, {"output_serial_zarr": str(store)}
        )
    )
    kept = kit.control.get("output_var_names", [])
    dropped = kit.dropped_output_var_names
    print(
        f"  drb's control requests {len(kit.config.output_var_names)} "
        f"names; {len(kept)} are kept and {len(dropped)} are in "
        f"kit.dropped_output_var_names: {dropped}"
    )
    no_store = quiet(lambda: assemble_from_control(CONTROL))
    print(
        "  without output_serial_zarr: output_var_names in the kit's "
        f"control: {'output_var_names' in no_store.control}; "
        f"dropped_output_var_names: {no_store.dropped_output_var_names}"
    )
    path = write_control(
        "freq.control", {"nhruOut_freq": ["nhruOut_freq", "1", "1", "3"]}
    )
    cfg = quiet(lambda: from_control(readers.load_control(path), path))
    base = base_config()
    same = cfg.output_var_names == base.output_var_names
    fields = sorted(vars(cfg))
    print(
        "  nhruOut_freq = 3 in place of 1: the same output_var_names: "
        f"{same}; fields of the run configuration: {fields}"
    )
    report(
        "14.12",
        bool(dropped) and same and not no_store.dropped_output_var_names,
        f"{len(dropped)} requested names have no variable and are held "
        "only in kit.dropped_output_var_names (a Model from "
        "model_from_control does not carry the kit); with no store the "
        "list is empty; nhruOut_freq changes nothing. MPI half not run.",
    )


def probe_14_13():
    saved = {
        nn: getattr(addtl, nn)
        for nn in (
            "DATA_DIR",
            "ADDTL_DOMAINS_DIR",
            "ADDTL_DOMAINS_ZIP",
            "ADDTL_DOMAINS_MD5",
            "_fetch_zip",
        )
    }
    calls = []
    try:
        data = TMP[0] / "addtl_data"
        addtl.DATA_DIR = data
        addtl.ADDTL_DOMAINS_DIR = data / "pywatershed_addtl_domains"
        addtl.ADDTL_DOMAINS_ZIP = data / "pywatershed_addtl_domains.zip"
        addtl._fetch_zip = lambda: calls.append("fetch")

        # the domains unpacked, the zip deleted
        (addtl.ADDTL_DOMAINS_DIR / "some_domain").mkdir(parents=True)
        _, exc_a, _ = attempt(addtl.download_addtl_domains)
        fetched = list(calls)
        print(
            "  directory present, zip deleted: _fetch_zip called "
            f"{len(fetched)} time(s) ({describe(exc_a)})"
        )
        # a good zip, a directory left by an interrupted extraction
        with zipfile.ZipFile(addtl.ADDTL_DOMAINS_ZIP, "w") as archive:
            for domain in ("domain_a", "domain_b"):
                member = f"pywatershed_addtl_domains/{domain}/file.txt"
                with archive.open(member, "w") as handle:
                    handle.write(b"x")
        addtl.ADDTL_DOMAINS_MD5 = hashlib.md5(
            addtl.ADDTL_DOMAINS_ZIP.read_bytes()
        ).hexdigest()
        calls.clear()
        got, exc_b, _ = attempt(addtl.download_addtl_domains)
        found = sorted(pp.name for pp in addtl.ADDTL_DOMAINS_DIR.iterdir())
        print(
            "  a zip with domain_a and domain_b that passes its checksum,"
            " and a directory that holds only some_domain: returned "
            f"{'the directory' if got == addtl.ADDTL_DOMAINS_DIR else got} "
            f"({describe(exc_b)}), which holds {found}; _fetch_zip called "
            f"{len(calls)} time(s)"
        )
    finally:
        for nn, vv in saved.items():
            setattr(addtl, nn, vv)
    inside = saved["DATA_DIR"].is_relative_to(ROOT / "pws_phoenix")
    print(f"  DATA_DIR is inside the package directory: {inside}")
    report(
        "14.13",
        fetched == ["fetch"] and found == ["some_domain"] and inside,
        "with the directory present and the zip deleted the download "
        "is started again; with a good zip and a partly filled "
        "directory nothing is extracted and the directory is returned "
        f"as it is ({found}). The download itself was replaced by a "
        "counter.",
    )


def probe_14_14():
    # item 8: an all-nan field declared scalar
    params = base_params()
    cls = base_config().classes["prms_snow"]
    scalars = [
        nn
        for nn, meta in _dict_of_kind(cls, "parameter").items()
        if tuple(meta.dims) == ("scalar",)
        and nn in params
        and params[nn].values.size > 1
    ]
    exc_nan = None
    if scalars:
        victim = scalars[0]
        art = artifacts()
        extra = {nn: art[nn] for nn in ("soltab_potsw", "soltab_horad_potsw")}
        edited = params.copy()
        edited[victim] = xr.full_like(params[victim], np.nan)
        _, exc_nan, _ = attempt(
            lambda: package_parameters(edited, {"prms_snow": cls}, extra=extra)
        )
        print(
            f"  item 8: {victim} (declared scalar, {params[victim].size} "
            f"values in the file) all nan: {describe(exc_nan)}"
        )
    else:
        print("  item 8: PRMSSnow has no scalar parameter given per HRU")
    # item 7: metadata parses per assembly
    counter = {"n": 0}
    original = readers.MetaData

    def counting(*args, **kwargs):
        counter["n"] += 1
        return original(*args, **kwargs)

    readers.MetaData = counting
    try:
        start = time_mod.perf_counter()
        quiet(lambda: assemble_from_control(CONTROL))
        whole = time_mod.perf_counter() - start
    finally:
        readers.MetaData = original
    start = time_mod.perf_counter()
    quiet(readers.prms_metadata)
    one = time_mod.perf_counter() - start
    print(
        f"  item 7: one assemble_from_control builds pyPRMS's MetaData "
        f"{counter['n']} times; one prms_metadata() takes {one:.3f} s, "
        f"the assembly {whole:.2f} s"
    )
    # item 3: which control entries carry force_default
    control_md = original(version=readers.PRMS_VERSION).metadata["control"]
    forced = sorted(
        str(nn) for nn, ee in control_md.items() if "force_default" in ee
    )
    not_dynamic = [nn for nn in forced if not nn.endswith("_dynamic")]
    print(
        f"  item 3: {len(forced)} control entries of pyPRMS's metadata "
        f"carry force_default; {len(not_dynamic)} of them do not end in "
        f"'_dynamic': {not_dynamic}"
    )
    # item 5: names nothing reads
    for word in (
        "COMPUTED_PARAMETERS",
        "_IGNORED_SLOTS",
        "dynamic_parameters",
    ):
        print(
            f"  item 5: {word!r} in the package's .py files: {text_uses(word)}"
        )
    # checklist: are the monthly rows contiguous in memory?
    two_d = [nn for nn in params.data_vars if params[nn].ndim == 2]
    strided = [
        str(nn) for nn in two_d if not params[nn].values.flags.c_contiguous
    ]
    print(
        f"  checklist section: of the {len(two_d)} two-dimensional "
        f"parameters read from drb's file, {len(strided)} are not "
        f"C-contiguous (a row is then every n-th element): {strided[:8]}"
    )
    report(
        "14.14",
        exc_nan is not None and "VARYING" in str(exc_nan) and counter["n"] > 1,
        "item 8: an all-nan field declared scalar is reported as "
        f"spatially VARYING; item 7: {counter['n']} metadata builds per "
        f"assembly; item 3: {len(not_dynamic)} entries other than "
        f"*_dynamic lose force_default; {len(strided)} of {len(two_d)} "
        "two-dimensional parameters are strided.",
    )


def main() -> None:
    with tempfile.TemporaryDirectory(
        dir=HERE, prefix="tmp_confirm_14_"
    ) as tmp:
        TMP.append(pl.Path(tmp))
        for probe in (
            probe_14_1,
            probe_14_2,
            probe_14_3,
            probe_14_4,
            probe_14_5,
            probe_14_6,
            probe_14_7,
            probe_14_8,
            probe_14_10,
            probe_14_11,
            probe_14_12,
            probe_14_13,
            probe_14_14,
        ):
            try:
                probe()
            except Exception as exc:
                report(
                    probe.__name__, None, f"the probe raised: {describe(exc)}"
                )
    print("\nSummary")
    for finding, verdict in RESULTS:
        print(f"  {finding}: {verdict}")


if __name__ == "__main__":
    main()
