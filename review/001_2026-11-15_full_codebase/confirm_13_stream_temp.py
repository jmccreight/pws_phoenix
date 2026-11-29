"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 13
(13_stream_temp.md). Each probe runs the case a finding describes and
prints what happened. Nothing is written to disk.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_13_stream_temp.py

Data: drb_2yr (456 segments, 765 HRUs, 731 days), PRMSStreamTemp as a
one-process Model fed pywatershed's `output_stream_temp` files as its
regression test is, `dt = 1.0`. On drb `seg_close == -1`, `gw_tau ==
45`, `ss_tau == 15` on every segment, so the probes edit copies.

Not probed here: 13.10 (MPI); 13.7, 13.12, 13.13 (reading); the
restart-file half of 13.5 (3.5); `seg_close == nsegment` (13.1) and
`gw_tau = 400` on the LAST segment (13.4), which write or read outside
an array. 13.8 and 13.9 are timed on drb only; the figures for a
larger domain are multiplied out, not run.
"""

import os
import pathlib as pl
import time as time_mod
import warnings

import numpy as np
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.hydrology import prms_stream_temp as st_mod
from pws_phoenix.hydrology.prms_stream_temp import (
    PRMSStreamTemp,
    derive_aggregation_weights,
    resolve_aggregation_topology,
)
from pws_phoenix.model import Model

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
DRB = DATA / "drb_2yr"
GEN = DRB / "output_stream_temp"
RESULTS: list[tuple[str, str]] = []
DT = np.float64(1.0)
KEY = "prms_stream_temp"

INPUTS = (
    "seg_outflow seg_lateral_inflow seg_flow_width seg_tave_air seg_humid "
    "seg_ccov seg_melt seg_rain seg_potet seginc_swrad seginc_sroff "
    "seginc_ssflow seginc_gwflow"
).split()
OUTPUTS = (
    "seg_tave_water seg_tave_upstream seg_tave_gw seg_tave_ss seg_tave_lat "
    "seg_shade"
).split()
TIMES: dict = {}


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
    try:
        return func(), None
    except Exception as exc:
        return None, exc


def fmt(values) -> str:
    text = np.array2string(np.asarray(values), precision=6, separator=", ")
    return text.replace("\n", "")


def same(left, right) -> bool:
    return bool(np.array_equal(left, right, equal_nan=True))


_PARTS: dict = {}


def parts():
    if not _PARTS:
        _PARTS["inputs"] = {
            nn: xr.load_dataarray(GEN / f"{nn}.nc").rename(
                {"nhm_seg": "nsegment"}
            )
            for nn in INPUTS
        }
        st = xr.load_dataset(DRB / "parameters_PRMSStreamTemp.nc")
        shade = xr.load_dataset(DRB / "parameters_PRMSStreamShadeDynamic.nc")
        dis_seg = xr.load_dataset(DRB / "parameters_dis_seg.nc")
        dis_hru = xr.load_dataset(DRB / "parameters_dis_hru.nc")
        _PARTS["params"] = xr.merge(
            [st, shade, dis_seg[["lat_temp_adj"]], dis_hru[["hru_area"]]],
            compat="no_conflicts",
        )
        _PARTS["dis"] = dis_seg
    return _PARTS


def st_model(
    control=None, params=None, dis=None, input_edits=None, state=None
):
    """`input_edits`: `name: function(values)` on a copy. `state`:
    `name: (nsegment,) array or scalar`, supplied initial state."""
    pp = parts()
    entry = {
        "class": PRMSStreamTemp,
        "discretization": "nsegment",
        "parameters": (
            pp["params"].copy(deep=True) if params is None else params
        ),
    }
    for nn in INPUTS:
        arr = pp["inputs"][nn].copy(deep=True)
        if input_edits and nn in input_edits:
            input_edits[nn](arr.values)
        entry[nn] = arr
    nseg = pp["dis"].sizes["nsegment"]
    for nn, vv in (state or {}).items():
        entry[nn] = xr.DataArray(
            np.broadcast_to(np.asarray(vv, dtype=float), (nseg,)).copy(),
            dims="nsegment",
        )
    dis = pp["dis"].copy(deep=True) if dis is None else dis
    return Model(
        {KEY: entry},
        dict(control or {}),
        discretizations={
            "nsegment": Discretization(
                ["nsegment"],
                parameters=dis,
                topo_order={"segment_order": "tosegment"},
            )
        },
    )


def n_days() -> int:
    return int(parts()["inputs"]["seg_outflow"].sizes["time"])


def record(model, names, days):
    refs = model.model_dict[KEY]._refs
    out = {nn: [] for nn in names}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(days):
            model.step(DT)
            for nn in names:
                out[nn].append(refs[nn].copy())
    return {nn: np.array(vv) for nn, vv in out.items()}


_BASE: dict = {}


def base():
    """The unedited run; the first call also times the first step (the
    compilation of the kernels) against the second."""
    if not _BASE:
        model = st_model()
        proc = model.model_dict[KEY]
        started = time_mod.perf_counter()
        first = record(model, OUTPUTS, 1)
        TIMES["first step"] = time_mod.perf_counter() - started
        started = time_mod.perf_counter()
        second = record(model, OUTPUTS, 1)
        TIMES["second step"] = time_mod.perf_counter() - started
        rest = record(model, OUTPUTS, n_days() - 2)
        _BASE.update(
            {
                nn: np.concatenate([first[nn], second[nn], rest[nn]])
                for nn in OUTPUTS
            }
        )
        _BASE["never"] = proc._never_has_flow.copy()
        _BASE["segment_order"] = np.asarray(proc._refs["segment_order"]).copy()
        _BASE["segment_hruarea"] = proc._segment_hruarea.copy()
    return _BASE


def tributaries(tosegment):
    """position -> the positions that drain to it."""
    above = {ii: [] for ii in range(tosegment.shape[0])}
    for jseg, toseg in enumerate(tosegment):
        if toseg > 0:
            above[int(toseg) - 1].append(jseg)
    return above


def area_above(iseg, above, segment_hruarea):
    """HRU area on every segment upstream of `iseg`, any branch."""
    total, stack, seen = 0.0, list(above[iseg]), set()
    while stack:
        jseg = stack.pop()
        if jseg in seen:
            continue
        seen.add(jseg)
        total += segment_hruarea[jseg]
        stack.extend(above[jseg])
    return total


def topo_arrays():
    pp = parts()
    bb = base()
    return {
        "hru_segment": pp["params"]["hru_segment"].values,
        "hru_area": pp["params"]["hru_area"].values,
        "tosegment": pp["dis"]["tosegment"].values,
        "segment_order": bb["segment_order"],
        "seg_close_param": pp["params"]["seg_close"].values,
    }


# ----------------------------------------------------------------------
def probe_13_1():
    """An explicit seg_close is used as a 0-based position."""
    ta = topo_arrays()
    nseg = ta["tosegment"].shape[0]
    auto = resolve_aggregation_topology(**ta)
    no_hru = np.nonzero(auto["segment_hruarea"] <= st_mod.NEARZERO)[0]
    # the same choice written as 1-based segment numbers, the reading
    # the check `seg_close_param[iseg] == 0` implies
    one_based = auto["seg_close"].astype(np.int64) + 1
    usable = one_based[no_hru] < nseg  # leave out a read past the end
    explicit = resolve_aggregation_topology(
        **{**ta, "seg_close_param": one_based}
    )
    unchanged = same(explicit["seg_close"], one_based)
    zero_param = one_based.copy()
    zero_param[no_hru[0]] = 0
    _, exc_zero = attempt(
        lambda: resolve_aggregation_topology(
            **{**ta, "seg_close_param": zero_param}
        )
    )
    if not usable.all():
        safe = one_based.copy()
        bad = no_hru[~usable]
        safe[bad] = auto["seg_close"][bad]
    else:
        safe = one_based
    w_auto = derive_aggregation_weights(**ta)
    w_explicit = derive_aggregation_weights(**{**ta, "seg_close_param": safe})
    rows = no_hru[usable]
    named = auto["seg_close"][rows]
    copies_next = sum(
        same(w_explicit["met"][rr], w_explicit["met"][cc + 1])
        for rr, cc in zip(rows, named, strict=True)
    )
    copies_named = sum(
        same(w_explicit["met"][rr], w_explicit["met"][cc])
        for rr, cc in zip(rows, named, strict=True)
    )
    differ = sum(
        not same(w_explicit["met"][rr], w_auto["met"][rr]) for rr in rows
    )
    report(
        "13.1",
        bool(unchanged and differ > 0 and exc_zero is not None),
        f"drb: {len(no_hru)} segments without HRUs. `seg_close` supplied "
        f"as the automatic choice written 1-based (the segment NUMBER): "
        f"`resolve_aggregation_topology` returns it unchanged: "
        f"{unchanged}. Of {len(rows)} such segments (those whose named "
        f"number is below {nseg}), the 'met' weights row equals the "
        f"same run's row of the segment one position AFTER the one "
        f"named on {copies_next}, of the segment named on "
        f"{copies_named}; it differs from the segment's own automatic "
        f"row on {differ}. A 0 on a segment without HRUs: "
        f"{describe(exc_zero)}",
    )


def probe_13_2():
    """The never-has-flow walk follows the first tributary only."""
    bb = base()
    pp = parts()
    tosegment = pp["dis"]["tosegment"].values
    above = tributaries(tosegment)
    never = np.nonzero(bb["never"])[0]
    wrong = [
        int(ii)
        for ii in never
        if area_above(ii, above, bb["segment_hruarea"]) > st_mod.NEARZERO
    ]
    no_hru = int((bb["segment_hruarea"] <= st_mod.NEARZERO).sum())
    report(
        "13.2, drb as it is",
        None,
        f"{no_hru} segments without HRUs; the walk marks {len(never)} as "
        f"never having flow; of those, segments with HRU area somewhere "
        f"upstream (a walk of every branch): {len(wrong)} {wrong[:10]}.",
    )

    # a confluence C whose lowest-position tributary A is a headwater
    # and whose other tributary B has HRUs: take the HRUs off C and A
    hru_segment = pp["params"]["hru_segment"].values
    pick = None
    for cc in range(tosegment.shape[0]):
        ups = sorted(above[cc])
        if len(ups) < 2 or above[ups[0]]:
            continue
        if any(bb["segment_hruarea"][uu] > st_mod.NEARZERO for uu in ups[1:]):
            pick = (cc, ups[0], ups[1:])
            break
    if pick is None:
        report("13.2, edited", None, "no such confluence on drb")
        return
    cc, aa, others = pick
    params = pp["params"].copy(deep=True)
    values = params["hru_segment"].values
    moved = int(np.isin(hru_segment, [cc + 1, aa + 1]).sum())
    values[np.isin(hru_segment, [cc + 1, aa + 1])] = 0
    model = st_model(params=params)
    proc = model.model_dict[KEY]
    marked = proc._never_has_flow.copy()
    days = 60
    got = record(model, OUTPUTS, days)
    flow = pp["inputs"]["seg_outflow"].values[:days, cc]
    below = int(tosegment[cc]) - 1
    up_diff = (
        np.abs(
            got["seg_tave_upstream"][:, below]
            - bb["seg_tave_upstream"][:days, below]
        )
        if below >= 0
        else np.array([np.nan])
    )
    water_diff = (
        np.abs(
            got["seg_tave_water"][:, below]
            - bb["seg_tave_water"][:days, below]
        )
        if below >= 0
        else np.array([np.nan])
    )
    report(
        "13.2, edited",
        bool(marked[cc] and np.isnan(got["seg_tave_water"][:, cc]).all()),
        f"segment C = {cc} with tributaries A = {aa} (a headwater, the "
        f"lowest position) and {others} (HRU area "
        f"{[float(bb['segment_hruarea'][uu]) for uu in others]}); the "
        f"{moved} HRUs of C and A set to `hru_segment = 0`. The walk "
        f"marks C: {bool(marked[cc])}, A: {bool(marked[aa])} "
        f"({int(marked.sum())} marked in all, {int(bb['never'].sum())} "
        f"before). Over {days} steps `seg_tave_water[C]` is nan on "
        f"{int(np.isnan(got['seg_tave_water'][:, cc]).sum())} days while "
        f"`seg_outflow[C]` is {flow.min():.4g} to {flow.max():.4g}. The "
        f"segment below C ({below}): `seg_tave_upstream` differs from "
        f"the unedited run by up to {np.nanmax(up_diff):.4g} degC, "
        f"`seg_tave_water` by up to {np.nanmax(water_diff):.4g}.",
    )


def probe_13_3():
    """nan in seg_tave_water: mask, computed value, supplied state."""
    bb = base()
    never = bb["never"]
    days = 60
    model = st_model(state={"seg_tave_water": 10.0})
    got = record(model, OUTPUTS, days)
    finite_never = np.isfinite(got["seg_tave_water"][:, never]).all(axis=0)
    changed = [
        int(ii)
        for ii in np.nonzero(~never)[0]
        if not same(
            got["seg_tave_water"][:, ii], bb["seg_tave_water"][:days, ii]
        )
    ]
    report(
        "13.3, supplied state",
        bool(finite_never.any()),
        f"`seg_tave_water = 10.0` supplied on all 456 segments: of the "
        f"{int(never.sum())} never-has-flow segments, "
        f"{int(finite_never.sum())} have a finite `seg_tave_water` on "
        f"every one of {days} steps (values "
        f"{np.nanmin(got['seg_tave_water'][:, never]):.4g} to "
        f"{np.nanmax(got['seg_tave_water'][:, never]):.4g}); other "
        f"segments whose `seg_tave_water` differs from the unedited run: "
        f"{len(changed)} {changed[:8]}.",
    )

    target = int(np.nonzero(~never)[0][5])
    supplied = np.full(never.shape[0], 10.0)
    supplied[target] = np.nan
    model = st_model(state={"seg_tave_water": supplied})
    got = record(model, OUTPUTS, days)
    report(
        "13.3, a supplied nan",
        bool(np.isnan(got["seg_tave_water"][:, target]).all()),
        f"nan supplied on segment {target} (it has flow): "
        f"`seg_tave_water` there is nan on "
        f"{int(np.isnan(got['seg_tave_water'][:, target]).sum())} of "
        f"{days} steps (unedited: "
        f"{int(np.isnan(bb['seg_tave_water'][:days, target]).sum())}).",
    )

    day = 10
    notes = []
    all_latch = True
    for name, value in (
        ("seginc_swrad", -99.9),
        ("seg_humid", np.nan),
        ("seg_ccov", np.nan),
        ("seg_potet", np.nan),
    ):

        def edit(values, value=value):
            values[day, target] = value

        model = st_model(input_edits={name: edit})
        got = record(model, OUTPUTS, days)
        col = got["seg_tave_water"][:, target]
        latch = bool(
            np.isfinite(col[:day]).all() and np.isnan(col[day:]).all()
        )
        all_latch = all_latch and latch
        notes.append(
            f"`{name}[{day}, {target}] = {value}`: nan on "
            f"{int(np.isnan(col[day:]).sum())} of the {days - day} "
            f"steps from {day} on, on {int(np.isnan(col[:day]).sum())} "
            f"before"
        )
    report("13.3, a nan during the run", all_latch, " | ".join(notes))


def probe_13_4():
    """gw_tau against the width of the silos."""
    bb = base()
    pp = parts()
    never = bb["never"]
    seg = int(np.nonzero(~never[:-1] & ~never[1:])[0][10])
    notes = []
    ok = True
    for tau in (400.0, 0.0):
        params = pp["params"].copy(deep=True)
        params["gw_tau"].values[seg] = tau
        model, exc = attempt(lambda params=params: st_model(params=params))
        got = None
        if exc is None:
            proc = model.model_dict[KEY]
            width = proc._gw_silo.shape
            got, exc = attempt(
                lambda model=model: record(model, OUTPUTS, n_days())
            )
        if got is None:
            ok = False
            notes.append(f"`gw_tau[{seg}] = {tau}`: {describe(exc)}")
            continue
        here = got["seg_tave_gw"][:, seg] != bb["seg_tave_gw"][:, seg]
        nxt = got["seg_tave_gw"][:, seg + 1] != bb["seg_tave_gw"][:, seg + 1]
        other = [
            ii
            for ii in range(never.shape[0])
            if ii not in (seg, seg + 1)
            and not same(got["seg_tave_gw"][:, ii], bb["seg_tave_gw"][:, ii])
        ]
        note = (
            f"`gw_tau[{seg}] = {tau}` (silo shape {width}): no error in "
            f"{n_days()} steps; `seg_tave_gw` differs from the unedited "
            f"run on segment {seg} on {int(here.sum())} days and on "
            f"segment {seg + 1} on {int(nxt.sum())} days"
        )
        if nxt.any():
            first = int(np.argmax(nxt))
            diff = np.abs(
                got["seg_tave_gw"][:, seg + 1] - bb["seg_tave_gw"][:, seg + 1]
            )
            note += (
                f" (first on step {first}, by up to {diff.max():.4g} "
                f"degC); final `gw_index[{seg}]` = "
                f"{int(proc._gw_index[seg])}"
            )
        if tau == 0.0:
            note += (
                f"; values of `seg_tave_gw[{seg}]`: "
                f"{fmt(np.unique(got['seg_tave_gw'][:, seg])[:4])}"
            )
            ok = ok and bool((got["seg_tave_gw"][:, seg] == 0.0).all())
        else:
            ok = ok and bool(nxt.any())
        note += f"; other segments that differ: {len(other)}"
        notes.append(note)
    report("13.4", ok, " | ".join(notes))


def probe_13_5():
    """Restart state held in python attributes."""
    model = st_model()
    proc = model.model_dict[KEY]
    state = proc.get_restart_state()
    shapes = {kk: vv.shape for kk, vv in state.items()}
    declared = PRMSStreamTemp.get_restart_variables()
    spec_text = None
    spec, exc_spec = attempt(
        lambda: Model.input_spec(
            {KEY: {"class": PRMSStreamTemp, "discretization": "nsegment"}}
        )
    )
    if exc_spec is None:
        spec_text = str(spec)
    partial = {kk: vv.copy() for kk, vv in state.items() if kk != "ss_index"}
    _, exc_missing = attempt(lambda: proc.set_restart_state(partial))
    extra = {kk: vv.copy() for kk, vv in state.items()}
    extra["not_a_name"] = np.zeros(3)
    _, exc_extra = attempt(lambda: proc.set_restart_state(extra))
    short = {kk: vv.copy() for kk, vv in state.items()}
    short["gw_silo"] = np.full((1, state["gw_silo"].shape[1]), 7.0)
    _, exc_short = attempt(lambda: proc.set_restart_state(short))
    broadcast = bool((proc._gw_silo == 7.0).all())
    _, exc_supply = attempt(
        lambda: (
            st_model(
                params=None,
                state=None,
                input_edits=None,
                control=None,
                dis=None,
            )
            and None
        )
    )

    def supply_silo():
        pp = parts()
        entry_state = xr.DataArray(
            np.zeros(state["gw_silo"].shape), dims=("nsegment", "silo")
        )
        mm = Model(
            {
                KEY: {
                    "class": PRMSStreamTemp,
                    "discretization": "nsegment",
                    "parameters": pp["params"].copy(deep=True),
                    **{nn: pp["inputs"][nn].copy(deep=True) for nn in INPUTS},
                    "gw_silo": entry_state,
                }
            },
            {},
            discretizations={
                "nsegment": Discretization(
                    ["nsegment"],
                    parameters=pp["dis"].copy(deep=True),
                    topo_order={"segment_order": "tosegment"},
                )
            },
        )
        return bool((mm.model_dict[KEY]._gw_silo == 0.0).all())

    took, exc_supply = attempt(supply_silo)
    report(
        "13.5",
        bool(
            isinstance(exc_missing, KeyError)
            and exc_extra is None
            and exc_short is None
            and broadcast
            and not any(kk in declared for kk in state)
        ),
        f"`get_restart_state()` keys and shapes: {shapes}; "
        f"`get_restart_variables()` = {declared}. "
        f"`set_restart_state` without `ss_index`: "
        f"{describe(exc_missing)}; with an extra key: "
        f"{describe(exc_extra)}; with a `(1, 366)` `gw_silo` of 7.0: "
        f"{describe(exc_short)}, every row of the silo is 7.0 "
        f"afterwards: {broadcast}. `gw_silo` named in "
        f"`Model.input_spec`: "
        f"{'not read: ' + describe(exc_spec) if spec_text is None else 'gw_silo' in spec_text}"
        f". An array under the key `gw_silo` in the process's "
        f"`process_dict` entry: "
        f"{describe(exc_supply) if exc_supply is not None else 'no error; the silo holds it: ' + str(took)}",
    )


def probe_13_6():
    """Quirks kept with no comment."""
    args = dict(
        qup=10.0,
        t0=10.0,
        tl_avg=5.0,
        te=20.0,
        ak1=50.0,
        ak2=1.0,
        seg_flow_width=10.0,
        seg_length=1000.0,
    )
    negative = st_mod._twavg(qlat=-0.5, **args)
    zero = st_mod._twavg(qlat=0.0, **args)
    report(
        "13.6 item 1",
        bool(negative == zero),
        f"`_twavg` with `qlat = -0.5`: {negative!r}; with `qlat = 0.0`: "
        f"{zero!r}.",
    )

    ta = topo_arrays()
    auto = resolve_aggregation_topology(**ta)
    first_auto = np.full_like(ta["seg_close_param"], 5)
    first_auto[0] = -1
    got_auto = resolve_aggregation_topology(
        **{**ta, "seg_close_param": first_auto}
    )
    first_set = np.full_like(ta["seg_close_param"], -1)
    first_set[0] = 5
    got_set, exc_set = attempt(
        lambda: resolve_aggregation_topology(
            **{**ta, "seg_close_param": first_set}
        )
    )
    report(
        "13.6 item 2",
        bool(
            same(got_auto["seg_close"], auto["seg_close"])
            and got_set is not None
            and (got_set["seg_close"][1:] == -1).all()
        ),
        f"`seg_close` = -1 on segment 0 and 5 on the other 455: the "
        f"result equals the automatic one: "
        f"{same(got_auto['seg_close'], auto['seg_close'])}. 5 on "
        f"segment 0 and -1 on the others: "
        f"{describe(exc_set) if got_set is None else 'no error; values returned: ' + fmt(np.unique(got_set['seg_close']))}"
        f" (a -1 is then an index in the kernels).",
    )

    bb = base()
    never = bb["never"]
    target = int(np.nonzero(~never)[0][5])
    notes = []
    any_nan = False
    for lat in (66.0, 70.0):
        dis = parts()["dis"].copy(deep=True)
        dis["seg_lat"].values[target] = lat
        model = st_model(dis=dis)
        got = record(model, OUTPUTS, n_days())
        shade_nan = np.isnan(got["seg_shade"][:, target])
        water_nan = np.isnan(got["seg_tave_water"][:, target])
        any_nan = any_nan or bool(shade_nan.any())
        first = int(np.argmax(shade_nan)) if shade_nan.any() else -1
        notes.append(
            f"`seg_lat[{target}] = {lat}`: `seg_shade` nan on "
            f"{int(shade_nan.sum())} of {n_days()} days (first on step "
            f"{first}); `seg_tave_water` nan on {int(water_nan.sum())} "
            f"days, on every day from its first nan on: "
            f"{bool(water_nan.any() and water_nan[int(np.argmax(water_nan)) :].all())}"
        )
    report("13.6 item 4", any_nan, " | ".join(notes))


def probe_13_8_9_11():
    """Costs, timed on drb."""
    ta = topo_arrays()
    started = time_mod.perf_counter()
    weights = derive_aggregation_weights(**ta)
    seconds = time_mod.perf_counter() - started
    nseg, nhru = weights["flow"].shape
    nonzero = {kk: int(np.count_nonzero(vv)) for kk, vv in weights.items()}
    held = sum(vv.nbytes for vv in weights.values()) / 1.0e6
    big_hru, big_seg = 114_958, 57_000
    scale = (big_hru / nhru) * ((big_hru + big_seg) / (nhru + nseg))
    report(
        "13.8",
        None,
        f"`derive_aggregation_weights` on drb ({nseg} x {nhru}): "
        f"{seconds:.4f} s (kernels already compiled), four dense "
        f"matrices of {held:.1f} MB in all, nonzero entries {nonzero} "
        f"of {nseg * nhru} each. Multiplied out to {big_hru} HRUs and "
        f"{big_seg} segments (probes x kernel size, a factor "
        f"{scale:.3g}): {seconds * scale / 60:.1f} minutes and "
        f"{4 * big_hru * big_seg * 8 / 1e9:.0f} GB; not run.",
    )

    model = st_model()
    proc = model.model_dict[KEY]
    internal = [proc._refs[nn] for nn in proc.get_parameters_internal()]
    for array in internal:
        array.flags.writeable = True
    started = time_mod.perf_counter()
    proc.init_from_params()
    seconds = time_mod.perf_counter() - started
    for array in internal:
        array.flags.writeable = False
    private = {
        nn: getattr(proc, nn).nbytes / 1.0e6
        for nn in vars(proc)
        if isinstance(getattr(proc, nn), np.ndarray)
        and getattr(proc, nn).nbytes > 1.0e6
    }
    report(
        "13.9",
        None,
        f"`init_from_params()` on drb ({nseg} segments), run again on a "
        f"built model: {seconds:.3f} s. With the pair loop growing as "
        f"`nsegment ** 2`, {big_seg} segments is a factor "
        f"{(big_seg / nseg) ** 2:.3g}: "
        f"{seconds * (big_seg / nseg) ** 2 / 60:.0f} minutes if the "
        f"whole call scaled so (an upper figure; not run). Private "
        f"arrays above 1 MB on drb: "
        f"{ {kk: round(vv, 2) for kk, vv in private.items()} } MB.",
    )

    cached = [
        nn
        for nn in dir(st_mod)
        if hasattr(getattr(st_mod, nn), "py_func")
        and getattr(getattr(st_mod, nn), "_cache", None).__class__.__name__
        not in ("NullCache", "NoneType")
    ]
    jitted = [
        nn for nn in dir(st_mod) if hasattr(getattr(st_mod, nn), "py_func")
    ]
    report(
        "13.11",
        None,
        f"jitted functions in `prms_stream_temp.py`: {len(jitted)}; with "
        f"a disk cache: {cached or 'none'}. In this process the first "
        f"step of the first model took {TIMES['first step']:.2f} s and "
        f"the second step {TIMES['second step'] * 1000:.2f} ms (the "
        f"first includes the compilation of the step's kernels; the "
        f"build's kernels were compiled before it).",
    )


def main() -> None:
    for probe in (
        probe_13_1,
        probe_13_2,
        probe_13_3,
        probe_13_4,
        probe_13_5,
        probe_13_6,
        probe_13_8_9_11,
    ):
        try:
            probe()
        except Exception as exc:
            report(probe.__name__, None, f"the probe raised: {describe(exc)}")
    print("\nSummary")
    for finding, verdict in RESULTS:
        print(f"  {finding}: {verdict}")


if __name__ == "__main__":
    main()
