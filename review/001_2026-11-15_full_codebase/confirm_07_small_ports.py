"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 7
(07_small_ports.md). Each probe runs the case a finding describes and
prints what happened. Nothing is written to disk.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_07_small_ports.py

The canopy, channel and geometry cases are small Models made here
(3 or 4 HRUs, the 5-segment network of the slice 5 script). 7.3 reads
pywatershed's drb_2yr answer files. pywatershed is imported from the
clone beside this repository for 7.1 and 7.2 (its canopy kernel,
called directly).

Not probed here: 7.6 (needs ModelMPI; on the list of the MPI script),
the out-of-range `tosegment` of 7.5 (a write past the end of an
array), 7.10 to 7.12 (reading).
"""

import os
import pathlib as pl
import sys
import warnings

import numpy as np
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.hydrology import prms_canopy as canopy_module
from pws_phoenix.hydrology.prms_canopy import PRMSCanopy
from pws_phoenix.hydrology.prms_channel import PRMSChannel
from pws_phoenix.hydrology.prms_groundwater import PRMSGroundwater
from pws_phoenix.hydrology.prms_hydraulic_geometry import (
    PRMSHydraulicGeometryFull,
)
from pws_phoenix.model import Model
from pws_phoenix.process import _resolved_fields

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
DRB = DATA / "drb_2yr"
DT = np.float64(86400.0)
RESULTS: list[tuple[str, str]] = []


def report(finding: str, confirmed: bool | None, observed: str) -> None:
    verdict = {True: "CONFIRMED", False: "NOT CONFIRMED", None: "SEE OUTPUT"}
    RESULTS.append((finding, verdict[confirmed]))
    print(f"[{finding}] {verdict[confirmed]}: {observed}", flush=True)


def describe(exc: BaseException | None) -> str:
    if exc is None:
        return "no error"
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__module__}.{type(exc).__name__}: {first[:400]}"


def attempt(func):
    try:
        return func(), None
    except Exception as exc:
        return None, exc


def fmt(values) -> str:
    text = np.array2string(np.asarray(values), precision=6, separator=", ")
    return text.replace("\n", "")


def on_time(values, grid) -> xr.DataArray:
    values = np.asarray(values, dtype=np.float64)
    times = np.datetime64("2000-01-01") + np.arange(values.shape[0]).astype(
        "timedelta64[D]"
    )
    return xr.DataArray(values, dims=("time", grid), coords={"time": times})


def step_record(model, key, n_steps, names) -> dict[str, np.ndarray]:
    refs = model.model_dict[key]._refs
    rows: dict[str, list] = {nn: [] for nn in names}
    for _ in range(n_steps):
        model.step(DT)
        for nn in names:
            rows[nn].append(refs[nn].copy())
    return {nn: np.array(vv) for nn, vv in rows.items()}


# ----------------------------------------------------------------------
# a small canopy Model
# ----------------------------------------------------------------------
CANOPY_PARAMS = {
    "cov_type": 3,  # trees
    "covden_sum": 0.5,
    "covden_win": 0.5,
    "srain_intcp": 0.1,
    "wrain_intcp": 0.1,
    "snow_intcp": 0.1,
    "potet_sublim": 0.5,
}
CANOPY_INPUTS = {
    "pk_ice_prev": 0.0,
    "freeh2o_prev": 0.0,
    "transp_on": 1.0,
    "hru_ppt": 0.0,
    "hru_rain": 0.0,
    "hru_snow": 0.0,
    "potet": 0.0,
    "pptmix": 0.0,
}


def canopy_model(
    n_hru, n_days, params=None, inputs=None, state=None, control=None
):
    """`params`: {name: value or per-hru values}; `inputs`: {name:
    value, per-day values, or a (day, hru) array}."""
    all_params = {**CANOPY_PARAMS, **(params or {})}
    ds = xr.Dataset()
    for nn, vv in all_params.items():
        dtype = np.int64 if nn == "cov_type" else np.float64
        ds[nn] = ("nhru", np.broadcast_to(vv, (n_hru,)).astype(dtype))
    entries = {"class": PRMSCanopy, "discretization": "nhru", "parameters": ds}
    for nn, vv in {**CANOPY_INPUTS, **(inputs or {})}.items():
        arr = np.asarray(vv, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        entries[nn] = on_time(
            np.broadcast_to(arr, (n_days, n_hru)).copy(), "nhru"
        )
    for nn, vv in (state or {}).items():
        entries[nn] = xr.DataArray(np.asarray(vv), dims="nhru")
    return Model(
        {"canopy": entries},
        dict(control or {}),
        discretizations={"nhru": Discretization(["nhru"])},
    )


def probe_7_1_and_7_2():
    """Canopy and groundwater on a LAKE and on an inactive HRU."""
    fields_canopy = _resolved_fields(PRMSCanopy)
    fields_gw = _resolved_fields(PRMSGroundwater)
    sys.path.insert(0, str(ROOT.parent / "pywatershed"))
    pyws, exc = attempt(lambda: __import__("pywatershed"))
    line = (
        f"'hru_type' a field of the port's PRMSCanopy: "
        f"{'hru_type' in fields_canopy}, of PRMSGroundwater: "
        f"{'hru_type' in fields_gw}"
    )
    upstream = None
    if pyws is None:
        line += f"; pywatershed not imported: {describe(exc)}"
    else:
        from pywatershed.hydrology.prms_canopy import PRMSCanopy as PywsCanopy
        from pywatershed.hydrology.prms_groundwater import (
            PRMSGroundwater as PywsGroundwater,
        )

        upstream = bool(
            "hru_type" in PywsCanopy.get_parameters()
            and "hru_type" in PywsGroundwater.get_parameters()
        )
        line += (
            f"; in pywatershed's get_parameters(), canopy: "
            f"{'hru_type' in PywsCanopy.get_parameters()}, groundwater: "
            f"{'hru_type' in PywsGroundwater.get_parameters()}"
        )
    report(
        "7.1 / 7.2 the port's canopy and groundwater do not declare "
        "hru_type; pywatershed's do",
        bool("hru_type" not in fields_canopy and "hru_type" not in fields_gw)
        and (upstream is not False),
        line,
    )

    # one day of rain of 1 inch on three HRUs of trees
    names = ["net_rain", "intcp_stor", "hru_intcpstor"]
    got, exc = attempt(
        lambda: step_record(
            canopy_model(3, 1, inputs={"hru_ppt": 1.0, "hru_rain": 1.0}),
            "canopy",
            1,
            names,
        )
    )
    if got is None:
        report("7.1 / 7.2 port canopy", None, describe(exc))
        return
    port = {nn: got[nn][0] for nn in names}
    line = "port, any hru_type: " + ", ".join(
        f"{nn} {fmt(port[nn])}" for nn in names
    )
    if pyws is None:
        report("7.1 / 7.2 canopy, one day of rain", None, line)
        return

    from pywatershed.hydrology import prms_canopy as pc

    def upstream_kernel():
        n_hru = 3
        nan = np.full(n_hru, np.nan)
        hru_type = np.array([1, 2, 0], dtype=np.int32)  # land, lake, inactive
        wh_active = np.where(hru_type != 0)[0]
        out = PywsCanopy._calculate_numpy(
            nactive_hrus=len(wh_active),
            wh_active_hrus=wh_active,
            cov_type=np.full(n_hru, 3, dtype=np.int32),
            covden_sum=np.full(n_hru, 0.5),
            covden_win=np.full(n_hru, 0.5),
            hru_intcpstor=nan.copy(),
            hru_intcpevap=nan.copy(),
            hru_ppt=np.full(n_hru, 1.0),
            hru_rain=np.full(n_hru, 1.0),
            hru_snow=np.zeros(n_hru),
            intcp_changeover=nan.copy(),
            intcp_evap=nan.copy(),
            # the store starts at zero on active HRUs and at the fill
            # value on the inactive one, as _mask_inactive_hrus leaves it
            intcp_stor=np.array([0.0, 0.0, np.nan]),
            intcp_transp_on=np.zeros(n_hru, dtype=np.int32),
            net_ppt=nan.copy(),
            net_rain=nan.copy(),
            net_snow=nan.copy(),
            pptmix=np.zeros(n_hru),
            pkwater_ante=np.zeros(n_hru),
            potet=np.zeros(n_hru),
            potet_sublim=np.full(n_hru, 0.5),
            snow_intcp=np.full(n_hru, 0.1),
            srain_intcp=np.full(n_hru, 0.1),
            transp_on=np.ones(n_hru),
            wrain_intcp=np.full(n_hru, 0.1),
            time_length=1.0,
            hru_type=hru_type,
            nearzero=pc.nearzero,
            dnearzero=pc.dnearzero,
            baresoil=np.int32(pc.BARESOIL),
            grasses=np.int32(pc.GRASSES),
            land=np.int32(pc.LAND),
            lake=np.int32(pc.LAKE),
            rain=np.int32(pc.RAIN),
            snow=np.int32(pc.SNOW),
            off=np.int32(pc.OFF),
            active=np.int32(pc.ACTIVE),
            intercept=PywsCanopy._intercept,
        )
        keys = (
            "intcp_evap intcp_form intcp_stor net_rain net_snow pptmix "
            "net_ppt hru_intcpstor hru_intcpevap intcp_changeover "
            "intcp_transp_on"
        ).split()
        return dict(zip(keys, out))

    up, exc = attempt(upstream_kernel)
    if up is None:
        report(
            "7.1 / 7.2 pywatershed's canopy kernel",
            None,
            f"{line}; pywatershed: {describe(exc)}",
        )
        return
    line += "; pywatershed, hru_type [land, lake, inactive]: " + ", ".join(
        f"{nn} {fmt(up[nn])}" for nn in names
    )
    report(
        "7.1 on a LAKE HRU the port intercepts rain; pywatershed does not",
        bool(
            port["intcp_stor"][1] > 0.0
            and up["intcp_stor"][1] == 0.0
            and up["net_rain"][1] == 1.0
            and port["net_rain"][1] < 1.0
            and np.array_equal(
                [port[nn][0] for nn in names], [up[nn][0] for nn in names]
            )
        ),
        line,
    )
    report(
        "7.2 on an inactive HRU the port computes; pywatershed's kernel "
        "skips it (the values stay the fill)",
        bool(np.isfinite(port["net_rain"][2]) and np.isnan(up["net_rain"][2])),
        f"port net_rain {port['net_rain'][2]:.6g}, pywatershed "
        f"{up['net_rain'][2]}",
    )


def probe_7_3():
    """pkwater_ante against pk_ice_prev + freeh2o_prev in pywatershed's
    drb_2yr answer files."""
    out = DRB / "output"

    def load(name):
        return xr.load_dataarray(out / f"{name}.nc").values

    pkwater_ante = load("pkwater_ante")
    pk_ice_prev = load("pk_ice_prev")
    freeh2o_prev = load("freeh2o_prev")
    hru_rain = load("hru_rain")
    hru_snow = load("hru_snow")
    cov_type = xr.load_dataset(DRB / "parameters_PRMSCanopy.nc")[
        "cov_type"
    ].values
    dnearzero = canopy_module._DNEARZERO
    nearzero = canopy_module._NEARZERO
    summed = pk_ice_prev + freeh2o_prev
    test_upstream = pkwater_ante < dnearzero
    test_port = summed < dnearzero
    differ = test_upstream != test_port
    grass = np.broadcast_to(cov_type == 1, differ.shape)
    # where the test decides something: grass, rain, no snowfall
    decides = grass & (hru_rain > 0.0) & (hru_snow < nearzero)
    gap = np.abs(pkwater_ante - summed)
    line = (
        f"{differ.shape[0]} days x {differ.shape[1]} HRUs "
        f"({int((cov_type == 1).sum())} grass HRUs); the two tests differ "
        f"on {int(differ.sum())} HRU-days, {int((differ & grass).sum())} of "
        f"them grass, {int((differ & decides).sum())} of them where the "
        f"test decides (grass, rain, no snowfall; {int(decides.sum())} such "
        f"HRU-days); largest |pkwater_ante - (pk_ice_prev + freeh2o_prev)| "
        f"{gap.max():.3e} inches, nonzero on {int((gap > 0).sum())} HRU-days"
    )
    if differ.any():
        where = np.argwhere(differ)[:3]
        line += "; first cases (day, hru, pkwater_ante, sum): " + "; ".join(
            f"({dd}, {hh}, {pkwater_ante[dd, hh]:.3e}, {summed[dd, hh]:.3e})"
            for dd, hh in where
        )
    report(
        "7.3 in pywatershed's drb answers the two snowpack tests "
        "(see the output for whether they ever differ)",
        None,
        line,
    )


def probe_7_4():
    """intcp_stor supplied without hru_intcpstor and intcp_transp_on."""
    has_group = bool(getattr(PRMSCanopy, "state_groups", None))
    stor = np.array([0.08, 0.08, 0.08])
    names = ["hru_intcpstor", "hru_intcpstor_change", "intcp_changeover"]

    def one_step(state, control, **params):
        model = canopy_model(3, 1, params=params, state=state, control=control)
        return step_record(model, "canopy", 1, names)

    built, exc = attempt(
        lambda: canopy_model(3, 1, state={"intcp_stor": stor})
    )
    report(
        "7.4 a Model with intcp_stor supplied alone builds",
        bool(built is not None and not has_group),
        f"PRMSCanopy.state_groups: "
        f"{getattr(PRMSCanopy, 'state_groups', None)!r}; build: "
        f"{describe(exc)}",
    )
    _, exc = attempt(
        lambda: one_step({"intcp_stor": stor}, {"budget": "error"})
    )
    report(
        "7.4 with budget 'error' the first step raises",
        exc is not None,
        describe(exc),
    )
    got, exc = attempt(lambda: one_step({"intcp_stor": stor}, {}))
    if got is None:
        report("7.4 no budget", None, describe(exc))
    else:
        report(
            "7.4 no budget: step 1 reports the supplied store as a gain "
            "(intcp_stor * cov = 0.04)",
            bool(np.allclose(got["hru_intcpstor_change"][0], 0.04)),
            ", ".join(f"{nn} {fmt(got[nn][0])}" for nn in names),
        )
    full = {
        "intcp_stor": stor,
        "hru_intcpstor": stor * 0.5,
        "intcp_transp_on": np.ones(3, dtype=np.int64),
    }
    got, exc = attempt(lambda: one_step(full, {"budget": "error"}))
    report(
        "7.4 all three supplied (for contrast): no raise, no change",
        bool(
            got is not None
            and np.allclose(got["hru_intcpstor_change"][0], 0.0)
        ),
        describe(exc)
        if got is None
        else ", ".join(f"{nn} {fmt(got[nn][0])}" for nn in names),
    )
    # the season flag: transp_on is 1 on day 1, the default flag is 0
    got, exc = attempt(
        lambda: one_step(
            {"intcp_stor": stor}, {}, covden_sum=0.5, covden_win=0.8
        )
    )
    full_flag, exc_2 = attempt(
        lambda: one_step(full, {}, covden_sum=0.5, covden_win=0.8)
    )
    if got is None or full_flag is None:
        report("7.4 changeover", None, describe(exc or exc_2))
    else:
        report(
            "7.4 the default intcp_transp_on = 0 runs the winter-to-summer "
            "changeover on a store supplied for summer cover",
            bool(
                (got["intcp_changeover"][0] != 0.0).all()
                and (full_flag["intcp_changeover"][0] == 0.0).all()
            ),
            f"covden_sum 0.5, covden_win 0.8: intcp_changeover "
            f"{fmt(got['intcp_changeover'][0])} with intcp_stor alone, "
            f"{fmt(full_flag['intcp_changeover'][0])} with all three",
        )


# ----------------------------------------------------------------------
# the 5-segment network of the slice 5 script: 10 -> 30, 20 -> 30,
# 30 -> 50, 40 -> 50, 50 the outlet
# ----------------------------------------------------------------------
N_SEG = 5
TOSEGMENT = np.array([3, 3, 5, 5, 0], dtype=np.int64)


def channel_model(
    n_days, segment_order=None, dis_edits=None, param_edits=None
):
    dis = {
        "tosegment": ("nsegment", TOSEGMENT.copy()),
        "seg_length": ("nsegment", np.array([2e4, 4e4, 8e4, 1.2e5, 2e5])),
        "seg_slope": ("nsegment", np.full(N_SEG, 0.01)),
        "seg_depth": ("nsegment", np.full(N_SEG, 2.0)),
        "segment_type": ("nsegment", np.zeros(N_SEG, dtype=np.int64)),
    }
    for nn, vv in (dis_edits or {}).items():
        dis[nn] = ("nsegment", np.asarray(vv))
    params = {
        "mann_n": ("nsegment", np.full(N_SEG, 0.04)),
        "x_coef": ("nsegment", np.full(N_SEG, 0.2)),
    }
    for nn, vv in (param_edits or {}).items():
        params[nn] = ("nsegment", np.asarray(vv))
    if segment_order is None:
        discretization = Discretization(
            ["nsegment"],
            parameters=xr.Dataset(dis),
            topo_order={"segment_order": "tosegment"},
        )
    else:
        dis["segment_order"] = (
            "nsegment",
            np.asarray(segment_order, dtype=np.int64),
        )
        discretization = Discretization(
            ["nsegment"], parameters=xr.Dataset(dis)
        )
    inflow = np.full((n_days, N_SEG), 10.0)  # cfs on every segment
    entries = {
        "class": PRMSChannel,
        "discretization": "nsegment",
        "parameters": xr.Dataset(params),
        "seg_sroff_vol": on_time(inflow * float(DT), "nsegment"),
        "seg_ssres_flow_vol": on_time(np.zeros_like(inflow), "nsegment"),
        "seg_gwres_flow_vol": on_time(np.zeros_like(inflow), "nsegment"),
    }
    return Model(
        {"channel": entries}, {}, discretizations={"nsegment": discretization}
    )


def probe_7_5():
    """A segment_order supplied in the grid's parameters."""
    right_model, exc = attempt(lambda: channel_model(30))
    if right_model is None:
        report("7.5 the reference", None, describe(exc))
        return
    order = right_model.model_dict["channel"]._refs["segment_order"].copy()
    right = step_record(right_model, "channel", 30, ["seg_outflow"])[
        "seg_outflow"
    ][-1]
    report(
        "7.5 the reference (topo_order=), day 30",
        None,
        f"segment_order {fmt(order)}, seg_outflow {fmt(right)} cfs "
        f"(inflow 10 cfs on each of 5 segments)",
    )
    cases = {
        "reversed": order[::-1],
        "not a permutation (all 0)": np.zeros(N_SEG, dtype=np.int64),
    }
    for label, supplied in cases.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got, exc = attempt(
                lambda supplied=supplied: step_record(
                    channel_model(30, segment_order=supplied),
                    "channel",
                    30,
                    ["seg_outflow"],
                )
            )
        if got is None:
            report(f"7.5 segment_order {label}", False, describe(exc))
            continue
        outflow = got["seg_outflow"][-1]
        report(
            f"7.5 segment_order {label}: accepted, flow is lost, no message",
            bool(outflow[-1] < right[-1] and not caught),
            f"supplied {fmt(supplied)}; day 30 seg_outflow {fmt(outflow)} "
            f"cfs (the outlet should carry {right[-1]:.6g}); "
            f"{len(caught)} warnings",
        )


def probe_7_7():
    """A flat or negative seg_slope, and a nan mann_n."""
    names = ["tsi", "c0", "c1", "c2"]

    def coefficients(**kw):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = channel_model(1, **kw)
        refs = model.model_dict["channel"]._refs
        return {nn: refs[nn].copy() for nn in names}, [
            f"{ww.category.__name__}: {str(ww.message)[:80]}" for ww in caught
        ]

    lake, exc = attempt(
        lambda: coefficients(
            dis_edits={"segment_type": np.array([2, 0, 0, 0, 0])}
        )
    )
    if lake is None:
        report("7.7 a lake segment (the reference)", None, describe(exc))
        return
    lake_row = {nn: lake[0][nn][0] for nn in names}
    report(
        "7.7 a lake segment (24-hour routing, the reference)",
        None,
        str({nn: float(vv) for nn, vv in lake_row.items()}),
    )
    cases = {
        "seg_slope 0.0": {
            "dis_edits": {"seg_slope": np.array([0.0, 0.01, 0.01, 0.01, 0.01])}
        },
        "seg_slope -0.01": {
            "dis_edits": {
                "seg_slope": np.array([-0.01, 0.01, 0.01, 0.01, 0.01])
            }
        },
        "mann_n nan": {
            "param_edits": {
                "mann_n": np.array([np.nan, 0.04, 0.04, 0.04, 0.04])
            }
        },
    }
    for label, kw in cases.items():
        got, exc = attempt(lambda kw=kw: coefficients(**kw))
        if got is None:
            report(f"7.7 {label}", False, f"the build raised: {describe(exc)}")
            continue
        values, caught = got
        same = all(values[nn][0] == lake_row[nn] for nn in names)
        user_warning = any(cc.startswith("UserWarning") for cc in caught)
        report(
            f"7.7 {label} on segment 0: the lake's coefficients, no "
            f"UserWarning",
            bool(same and not user_warning),
            f"{ {nn: float(values[nn][0]) for nn in names} }; warnings: "
            f"{caught}",
        )
    got, exc = attempt(
        lambda: coefficients(
            dis_edits={"seg_slope": np.array([5e-8, 0.01, 0.01, 0.01, 0.01])}
        )
    )
    if got is not None:
        report(
            "7.7 seg_slope 5e-8 (below pywatershed's 1e-7): built, no "
            "UserWarning",
            bool(not any(cc.startswith("UserWarning") for cc in got[1])),
            f"{ {nn: float(got[0][nn][0]) for nn in names} }; warnings: "
            f"{got[1]}",
        )


def probe_7_8():
    """Snow intercepted one day, no precipitation the next."""
    # HRU 0: day 2 dry. HRU 1: day 2 has a trace of snow, 5e-7 inches.
    snow = np.array([[1.0, 1.0], [0.0, 5e-7]])
    got, exc = attempt(
        lambda: step_record(
            canopy_model(
                2,
                2,
                inputs={
                    "hru_snow": snow,
                    "hru_ppt": snow,
                    "potet": 0.02,
                    "transp_on": 0.0,
                },
            ),
            "canopy",
            2,
            ["intcp_stor", "intcp_evap", "intcp_form"],
        )
    )
    if got is None:
        report("7.8", None, describe(exc))
        return
    report(
        "7.8 snow intercepted yesterday leaves at potet (0.02), not at "
        "potet * potet_sublim (0.01), unless snow falls today",
        bool(
            np.isclose(got["intcp_evap"][1, 0], 0.02)
            and np.isclose(got["intcp_evap"][1, 1], 0.01)
        ),
        f"day 1 intcp_stor {fmt(got['intcp_stor'][0])}; day 2 intcp_form "
        f"{fmt(got['intcp_form'][1])}, intcp_evap {fmt(got['intcp_evap'][1])} "
        f"(HRU 0 dry on day 2, HRU 1 with 5e-7 inches of snow)",
    )


def probe_7_9():
    """Hydraulic geometry on a nan and a negative seg_outflow."""
    n_seg = 4
    params = xr.Dataset(
        {
            nn: ("nsegment", np.full(n_seg, vv))
            for nn, vv in {
                "width_alpha": 7.2,
                "width_m": 0.5,
                "depth_alpha": 0.27,
                "depth_m": 0.39,
                "seg_length": 1000.0,
            }.items()
        }
    )
    outflow = np.array([[10.0, 0.0, np.nan, -5.0]])
    names = [
        "seg_flow_width",
        "seg_flow_depth",
        "seg_flow_area",
        "seg_flow_velocity",
        "seg_res_time",
    ]

    def run():
        model = Model(
            {
                "geometry": {
                    "class": PRMSHydraulicGeometryFull,
                    "discretization": "nsegment",
                    "parameters": params,
                    "seg_outflow": on_time(outflow, "nsegment"),
                }
            },
            {},
            discretizations={"nsegment": Discretization(["nsegment"])},
        )
        return step_record(model, "geometry", 1, names)

    got, exc = attempt(run)
    if got is None:
        report("7.9", None, describe(exc))
        return
    zeros = all((got[nn][0, 1:] == 0.0).all() for nn in names)
    report(
        "7.9 a nan and a negative seg_outflow give zero geometry, as a "
        "zero flow does",
        bool(zeros and got["seg_flow_width"][0, 0] > 0.0),
        f"seg_outflow {fmt(outflow[0])}: "
        + ", ".join(f"{nn} {fmt(got[nn][0])}" for nn in names),
    )


def main() -> None:
    for probe in (
        probe_7_1_and_7_2,
        probe_7_3,
        probe_7_4,
        probe_7_5,
        probe_7_7,
        probe_7_8,
        probe_7_9,
    ):
        doc = (probe.__doc__ or "").split("\n")[0]
        print(f"--- {probe.__name__}: {doc}")
        _, exc = attempt(probe)
        if exc is not None:
            report(probe.__name__, None, f"the probe raised: {describe(exc)}")
    print("--- summary")
    for finding, verdict in RESULTS:
        print(f"{verdict:14s} {finding}")


if __name__ == "__main__":
    main()
