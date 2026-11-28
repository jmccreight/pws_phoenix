"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 10
(10_soilzone_ag.md). Each probe runs the case a finding describes and
prints what happened. Nothing is written to disk.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_10_soilzone_ag.py

Data: the whole fgr_ag_2yr domain (612 HRUs, 731 days). The soil zone
is fed from the answer files as its regression tests are (`dt = 1.0`
as there): PRMSSoilzoneAg from `output_spinup` with the static
`ag_frac`, PRMSSoilzoneAgObsET from `output_analysis` with the dynamic
`ag_frac` and `aet_observed.nc`. Every HRU of the domain is LAND with
`pref_flow_den == 0` and `sat_threshold == 999`, so a probe edits the
parameters it needs in a copy.

10.1 was fixed on develop (aaa8862); its probe runs the coupled pair
across the change of `ag_frac`. Not probed here: 10.5 (needs MPI), the
`c3 == 0.0` raise of 10.9 and 10.10 (reading).
"""

import os
import pathlib as pl
import sys
import warnings

import numpy as np
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.hydrology.prms_runoff import PRMSRunoffAg
from pws_phoenix.hydrology.prms_soilzone_ag import (
    PRMSSoilzoneAg,
    PRMSSoilzoneAgObsET,
)
from pws_phoenix.model import Model

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
FGR = DATA / "fgr_ag_2yr"
RESULTS: list[tuple[str, str]] = []
DT = np.float64(1.0)
KEY = "prms_soilzone_ag"
LAND, LAKE, SWALE, INACTIVE = 1, 2, 3, 0

SOIL_INPUTS = (
    "dprst_evap_hru dprst_seep_hru hru_impervevap hru_intcpevap infil "
    "infil_ag potet transp_on snow_evap snowcov_area sroff sroff_vol"
).split()
RUNOFF_INPUTS = (
    "net_rain net_ppt net_snow potet snowmelt snow_evap pkwater_equiv "
    "pptmix_nopack snowcov_area through_rain hru_intcpevap intcp_changeover"
).split()


def report(finding: str, confirmed: bool | None, observed: str) -> None:
    verdict = {True: "CONFIRMED", False: "NOT CONFIRMED", None: "SEE OUTPUT"}
    RESULTS.append((finding, verdict[confirmed]))
    print(f"[{finding}] {verdict[confirmed]}: {observed}", flush=True)


def describe(exc: BaseException | None) -> str:
    if exc is None:
        return "no error"
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    text = f"{type(exc).__module__}.{type(exc).__name__}: {first[:300]}"
    if not first:
        text += "(no message)"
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


_PARTS: dict = {}


def load(gen: str, names):
    key = ("inputs", gen)
    store = _PARTS.setdefault(key, {})
    for nn in names:
        if nn not in store:
            store[nn] = xr.load_dataarray(FGR / gen / f"{nn}.nc").rename(
                {"nhm_id": "nhru"}
            )
    return {nn: store[nn] for nn in names}


def template():
    return load("output_analysis", ["potet"])["potet"]


def static_ag_frac():
    if "static" not in _PARTS:
        _PARTS["static"] = xr.load_dataarray(FGR / "ag_frac_static.nc").values
    return _PARTS["static"]


def dynamic_ag_frac():
    """Forward-fill of the PRMS dynamic parameter file, as
    tests/test_prms_soilzone_ag_obs_et.py does (pywatershed's reader)."""
    if "dynamic" not in _PARTS:
        sys.path.insert(0, str(ROOT.parent / "pywatershed"))
        from pywatershed.utils.prms_dyn_param import PrmsDynamicParameter

        dp = PrmsDynamicParameter.load(
            FGR / "dyn_ag_frac.param", dtype="float"
        )
        file_dates = np.array(
            [
                np.datetime64(f"{int(yy):04d}-{int(mm):02d}-{int(dd):02d}")
                for yy, mm, dd in dp.dates
            ]
        )
        times = template()["time"].values.astype("datetime64[D]")
        idx = np.searchsorted(file_dates, times, side="right") - 1
        idx = np.clip(idx, 0, len(file_dates) - 1)
        _PARTS["dynamic"] = np.array(dp.data[idx, :], dtype=float)
    return _PARTS["dynamic"]


def aet_observed():
    if "aet" not in _PARTS:
        _PARTS["aet"] = (
            xr.load_dataarray(FGR / "aet_observed.nc")
            .sel(time=template()["time"])
            .values.astype(float)
        )
    return _PARTS["aet"]


def on_time(values, name, first=0):
    tt = template()
    return xr.DataArray(
        np.array(values[first:], dtype=float),
        dims=("time", "nhru"),
        coords={"time": tt["time"][first:], "nhru": tt["nhru"]},
        name=name,
    )


def edited(dataset, edits):
    """A deep copy with `name: value` (all HRUs) or `name: array`."""
    out = dataset.copy(deep=True)
    for nn, edit in (edits or {}).items():
        out[nn].values[:] = edit
    return out


def discretization(dis_edits=None):
    dis = edited(xr.load_dataset(FGR / "parameters_dis_hru.nc"), dis_edits)
    return {"nhru": Discretization(["nhru"], parameters=dis)}


def soil_model(
    cls=PRMSSoilzoneAg,
    control=None,
    param_edits=None,
    dis_edits=None,
    state=None,
    ag_frac=None,
    aet=None,
):
    obs = cls is PRMSSoilzoneAgObsET
    gen = "output_analysis" if obs else "output_spinup"
    n_days = template().sizes["time"]
    if ag_frac is None:
        ag_frac = (
            dynamic_ag_frac()
            if obs
            else np.tile(static_ag_frac(), (n_days, 1))
        )
    entry = {
        "class": cls,
        "discretization": "nhru",
        "parameters": edited(
            xr.load_dataset(FGR / "parameters_PRMSSoilzoneAg.nc"), param_edits
        ),
        "ag_frac": on_time(ag_frac, "ag_frac"),
        **{
            nn: da.copy(deep=True) for nn, da in load(gen, SOIL_INPUTS).items()
        },
    }
    if obs:
        entry["aet_observed"] = on_time(
            aet_observed() if aet is None else aet, "aet_observed"
        )
    for nn, vv in (state or {}).items():
        entry[nn] = xr.DataArray(np.asarray(vv, dtype=float), dims="nhru")
    return Model(
        {KEY: entry},
        dict(control or {}),
        discretizations=discretization(dis_edits),
    )


def n_days() -> int:
    return int(template().sizes["time"])


def run_until_error(model, days):
    for tt in range(days):
        try:
            model.step(DT)
        except Exception as exc:
            return tt, exc
    return days, None


def record(model, names, days, key=KEY):
    """The named arrays of one process after each of `days` steps."""
    refs = model.model_dict[key]._refs
    out = {nn: [] for nn in names}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(days):
            model.step(DT)
            for nn in names:
                out[nn].append(refs[nn].copy())
    return {nn: np.array(vv) for nn, vv in out.items()}


def residual_name(cls) -> str:
    return f"{cls.__name__}_mass_residual"


def coupled_model(gen, ag_frac, start, control, dis_edits=None):
    """PRMSRunoffAg then PRMSSoilzoneAg on one grid, as
    tests/test_restart_processes_ag.py builds the pair."""
    runoff_inputs = load(gen, RUNOFF_INPUTS)
    transp = load(gen, ["transp_on"])["transp_on"]
    process_dict = {
        "prms_runoff_ag": {
            "class": PRMSRunoffAg,
            "discretization": "nhru",
            "parameters": xr.load_dataset(FGR / "parameters_PRMSRunoffAg.nc"),
            "ag_frac": on_time(ag_frac, "ag_frac", start),
            **{
                nn: da.isel(time=slice(start, None)).copy(deep=True)
                for nn, da in runoff_inputs.items()
            },
        },
        KEY: {
            "class": PRMSSoilzoneAg,
            "discretization": "nhru",
            "parameters": xr.load_dataset(
                FGR / "parameters_PRMSSoilzoneAg.nc"
            ),
            "transp_on": transp.isel(time=slice(start, None)).copy(deep=True),
        },
    }
    return Model(
        process_dict, dict(control), discretizations=discretization(dis_edits)
    )


# ----------------------------------------------------------------------
# 10.1 (fixed by aaa8862)
# ----------------------------------------------------------------------
def probe_10_1():
    """The coupled pair across the change of ag_frac."""
    start, change, stop = 336, 366, 371
    ag_frac = dynamic_ag_frac()
    changed = ag_frac[change] != ag_frac[change - 1]
    other_days = [
        tt
        for tt in range(start + 1, stop)
        if tt != change and (ag_frac[tt] != ag_frac[tt - 1]).any()
    ]

    model, exc = attempt(
        lambda: coupled_model(
            "output_analysis", ag_frac, start, {"budget": "error"}
        )
    )
    if exc is not None:
        report("10.1 (fixed) the coupled pair builds", False, describe(exc))
        return
    names = [
        "ag_soil_moist",
        "slow_stor",
        "ag_soil_moist_redistribution",
        "slow_stor_redistribution",
        "hru_frac_perv",
        "ag_area",
    ]
    (out, exc) = attempt(lambda: record(model, names, stop - start))
    if exc is not None:
        report(
            "10.1 (fixed) the coupled pair runs across the change with both "
            "budgets in error mode",
            False,
            describe(exc),
        )
        return
    row = change - start
    moved = out["ag_soil_moist_redistribution"]
    to_slow = out["slow_stor_redistribution"]
    before = out["ag_soil_moist"][row - 1]
    holds = changed & (before > 0.0)
    neither = holds & (moved[row] == 0.0) & (to_slow[row] == 0.0)
    old, new = ag_frac[change - 1], ag_frac[change]
    close = np.abs(new - old) <= 1.0e-8 + 1.0e-5 * np.abs(old)
    report(
        "10.1 (fixed) in the coupled pair the soil zone redistributes its "
        "storages on the day ag_frac changes, both budgets in error mode",
        bool(
            (moved[row] != 0.0).any()
            and not (neither & ~close).any()
            and np.abs(np.delete(moved, row, axis=0)[1:]).max() == 0.0
        ),
        f"steps {start} to {stop - 1} from a cold start at {start}; ag_frac "
        f"changes on {int(changed.sum())} HRUs at step {change} (other days "
        f"with a change in the window: {other_days}); of them "
        f"{int(holds.sum())} hold ag soil water, and of those "
        f"{int(neither.sum())} have neither redistribution "
        f"({int((neither & close).sum())} of them with a change inside the "
        f"kernel's tolerance); "
        f"ag_soil_moist_redistribution is not zero on "
        f"{int((moved[row] != 0).sum())} HRUs that day (sum of absolute "
        f"values {np.abs(moved[row]).sum():.6g} inches), "
        f"slow_stor_redistribution on {int((to_slow[row] != 0).sum())} HRUs "
        f"(sum {to_slow[row].sum():.6g}); largest "
        f"|ag_soil_moist_redistribution| on the other days after the first: "
        f"{np.abs(np.delete(moved, row, axis=0)[1:]).max():.3e}",
    )
    # what remains: two writers of hru_frac_perv
    refs = model.model_dict["prms_runoff_ag"]._refs
    area = refs["hru_area"]
    try:
        imperv = refs["hru_percent_imperv"] * area
        dprst = refs["dprst_area_max"]
        ag = ag_frac[stop - 1] * area
        runoff_order = (((area - imperv) - ag) - dprst) / area
        soil_order = (((area - imperv) - dprst) - ag) / area
        held = out["hru_frac_perv"][-1]
        report(
            "10.1 what remains: hru_frac_perv has two writers whose "
            "subtractions are in a different order",
            None,
            f"after the last step: HRUs where the two orders differ "
            f"{int((runoff_order != soil_order).sum())} of {len(area)} "
            f"(largest difference "
            f"{np.abs(runoff_order - soil_order).max():.3e}); the buffer "
            f"equals the soil zone's order on "
            f"{int((held == soil_order).sum())} HRUs and runoff's on "
            f"{int((held == runoff_order).sum())}",
        )
    except KeyError as exc:
        report("10.1 what remains: hru_frac_perv", None, describe(exc))


# ----------------------------------------------------------------------
# 10.2
# ----------------------------------------------------------------------
def probe_10_2():
    """The flag True, an HRU with pref_flow_max == 0."""
    days = n_days()
    n_hru = template().sizes["nhru"]
    den = np.where(np.arange(n_hru) % 2 == 0, 0.1, 0.0)
    resid = residual_name(PRMSSoilzoneAg)
    names = [resid, "slow_stor", "slow_stor_prev", "soil_to_ssr", "sroff"]
    sroff_in = load("output_spinup", ["sroff"])["sroff"].values
    threshold = 0.1

    model = soil_model(
        control={"budget": "warn"},
        param_edits={"sat_threshold": threshold, "pref_flow_den": den},
    )
    flag = model.model_dict[KEY]._pref_flow_flag
    pref_flow_max = model.model_dict[KEY]._refs["pref_flow_max"].copy()
    out = record(model, names, days)
    residual = np.abs(out[resid])
    zero_den = den == 0.0
    bad = residual > 1e-10
    topfr = np.maximum(
        0.0, out["slow_stor_prev"] + out["soil_to_ssr"] - threshold
    )
    gap = np.abs(residual - topfr)[:, zero_den].max()
    report(
        "10.2 with _pref_flow_flag True, the HRUs with pref_flow_den == 0 "
        "lose the water above sat_threshold",
        bool(
            flag
            and bad[:, zero_den].any()
            and residual[:, ~zero_den].max() < 1e-10
        ),
        f"sat_threshold {threshold}, pref_flow_den 0.1 on the even rows and "
        f"0 on the odd ones, _pref_flow_flag {flag}, pref_flow_max of the "
        f"odd rows {np.unique(pref_flow_max[zero_den])}; {days} days: "
        f"|residual| > 1e-10 on {int(bad[:, zero_den].sum())} HRU-days of "
        f"{int(bad[:, zero_den].any(axis=1).sum())} days on "
        f"{int(bad[:, zero_den].any(axis=0).sum())} of {int(zero_den.sum())} "
        f"odd rows, sum {residual[:, zero_den].sum():.6g} inches; largest "
        f"|residual| on the even rows {residual[:, ~zero_den].max():.3e}; "
        f"largest slow_stor on the odd rows "
        f"{out['slow_stor'][:, zero_den].max():.6g}; sroff gained on the odd "
        f"rows {(out['sroff'] - sroff_in)[:, zero_den].sum():.6g}; largest "
        f"| |residual| - max(0, slow_stor_prev + soil_to_ssr - "
        f"sat_threshold) | on the odd rows {gap:.3e}",
    )
    model = soil_model(
        control={"budget": "error"},
        param_edits={"sat_threshold": threshold, "pref_flow_den": den},
    )
    step, exc = run_until_error(model, days)
    report(
        "10.2 with control['budget'] = 'error' the run stops",
        exc is not None,
        f"at step {step}: {describe(exc)}",
    )
    model = soil_model(
        control={"budget": "error"}, param_edits={"sat_threshold": threshold}
    )
    flag = model.model_dict[KEY]._pref_flow_flag
    (out, exc) = attempt(lambda: record(model, ["slow_stor", "sroff"], days))
    report(
        "10.2 with the flag False slow_stor is not limited by "
        "sat_threshold and there is no dunnian flow",
        bool(
            exc is None
            and not flag
            and out["slow_stor"].max() > threshold
            and np.array_equal(out["sroff"], sroff_in)
        ),
        describe(exc)
        if exc is not None
        else f"sat_threshold {threshold}, pref_flow_den 0 everywhere, "
        f"_pref_flow_flag {flag}: {days} days with budget 'error' and no "
        f"error; largest slow_stor {out['slow_stor'].max():.6g}; HRU-days "
        f"with slow_stor above sat_threshold "
        f"{int((out['slow_stor'] > threshold).sum())}; sroff equals its "
        f"input on every HRU-day: {np.array_equal(out['sroff'], sroff_in)}",
    )


# ----------------------------------------------------------------------
# 10.3
# ----------------------------------------------------------------------
def probe_10_3():
    """ObsET: sroff over the passes of one day."""
    days = n_days()
    cls = PRMSSoilzoneAgObsET
    sroff_in = load("output_analysis", ["sroff"])["sroff"].values
    edits = {"sat_threshold": 0.1, "pref_flow_den": 0.1}
    model = soil_model(cls, control={"budget": "warn"}, param_edits=edits)
    refs = model.model_dict[KEY]._refs
    has_dunnian = "dunnian_flow" in refs
    names = ["sroff", "iter_count", residual_name(cls)]
    names += ["dunnian_flow"] if has_dunnian else []
    out = record(model, names, days)
    gain = out["sroff"] - sroff_in
    passes = out["iter_count"]
    if not has_dunnian:
        report(
            "10.3 sroff gains dunnian_flow once per pass",
            None,
            "the class has no field dunnian_flow; sroff gained "
            f"{gain.sum():.6g} inches",
        )
        return
    dunnian = out["dunnian_flow"]
    extra = gain - dunnian
    more = extra > 1e-12
    several = passes > 1
    report(
        "10.3 on a day with several passes sroff gains more than dunnian_flow",
        bool(more.any() and not (more & ~several).any()),
        f"sat_threshold 0.1, pref_flow_den 0.1 everywhere; {days} days: "
        f"days with more than one pass {int(several.any(axis=1).sum())} "
        f"(largest iter_count {int(passes.max())}); HRU-days with "
        f"dunnian_flow > 0: {int((dunnian > 0).sum())}, of them on a day "
        f"with several passes {int(((dunnian > 0) & several).sum())}; "
        f"HRU-days where sroff gained more than dunnian_flow: "
        f"{int(more.sum())} (all on days with several passes: "
        f"{not (more & ~several).any()}); sum of the gain of sroff "
        f"{gain.sum():.6g} inches, sum of dunnian_flow {dunnian.sum():.6g}; "
        f"largest gain / dunnian_flow on those HRU-days "
        f"{(gain[more] / dunnian[more]).max() if more.any() else float('nan'):.4g}"
        f", iter_count there {int(passes[more].max()) if more.any() else 0}; "
        f"largest |soil zone residual| "
        f"{np.abs(out[residual_name(cls)]).max():.3e}",
    )


# ----------------------------------------------------------------------
# 10.4
# ----------------------------------------------------------------------
def probe_10_4():
    """ObsET: a small ag_soil_moist_max (the capped branch)."""
    days = n_days()
    cls = PRMSSoilzoneAgObsET
    cap = 0.01
    resid = residual_name(cls)
    model, exc = attempt(
        lambda: soil_model(
            cls,
            control={"budget": "warn"},
            param_edits={"ag_soil_moist_max": cap},
        )
    )
    if exc is not None:
        report("10.4 ag_soil_moist_max 0.01 builds", False, describe(exc))
        return
    names = [resid, "iter_end_status", "iter_count", "ag_irrigation_add"]
    out = record(model, names, days)
    ag_frac = dynamic_ag_frac()
    residual = np.abs(out[resid])
    status = out["iter_end_status"]
    never = status == -9
    bad = residual > 1e-10
    expected = out["ag_irrigation_add"] * ag_frac
    gap = np.abs(residual - expected)[bad].max() if bad.any() else np.nan
    values, counts = np.unique(status, return_counts=True)
    report(
        "10.4 an HRU in the capped branch ends the day with irrigation in "
        "the budget that the kernel did not receive, and iter_end_status "
        "-9",
        bool(bad.any() and never.any()),
        f"ag_soil_moist_max {cap} everywhere; {days} days: |residual| > "
        f"1e-10 on {int(bad.sum())} HRU-days of "
        f"{int(bad.any(axis=1).sum())} days (sum {residual.sum():.6g} "
        f"inches, largest {residual.max():.4g}); iter_end_status -9 on "
        f"{int(never.sum())} HRU-days; HRU-days with both "
        f"{int((bad & never).sum())}; iter_end_status values and counts "
        f"{dict(zip(values.tolist(), counts.tolist(), strict=True))}; "
        f"largest iter_count {int(out['iter_count'].max())}; on the HRU-days "
        f"with a residual, largest | |residual| - ag_irrigation_add * "
        f"ag_frac | {gap:.3e}",
    )
    model = soil_model(
        cls,
        control={"budget": "error"},
        param_edits={"ag_soil_moist_max": cap},
    )
    step, exc = run_until_error(model, days)
    report(
        "10.4 with control['budget'] = 'error' the run stops",
        exc is not None,
        f"at step {step}: {describe(exc)}",
    )


# ----------------------------------------------------------------------
# 10.6
# ----------------------------------------------------------------------
def probe_10_6():
    """LAKE and INACTIVE HRUs; the assert on ag_frac."""
    days = n_days()
    static = static_ag_frac()
    infil = load("output_spinup", ["infil"])["infil"].values
    no_ag = np.where(static == 0.0)[0]
    wet = no_ag[np.argsort(infil[:, no_ag].sum(axis=0))[::-1][:2]]
    lake, inactive = int(wet[0]), int(wet[1])
    hru_type = np.ones(len(static), dtype=int)
    hru_type[lake] = LAKE
    hru_type[inactive] = INACTIVE
    resid = residual_name(PRMSSoilzoneAg)
    model = soil_model(
        control={"budget": "warn"}, dis_edits={"hru_type": hru_type}
    )
    names = [resid, "hru_frac_perv", "soil_moist", "slow_stor"]
    out = record(model, names, days)
    residual = np.abs(out[resid])
    rows = [lake, inactive]
    expected = infil[:, rows] * out["hru_frac_perv"][:, rows]
    gap = np.abs(residual[:, rows] - expected).max()
    others = np.delete(residual, rows, axis=1).max()
    report(
        "10.6 on a LAKE HRU the infiltration is a budget input that "
        "reaches no store",
        bool(residual[:, lake].sum() > 0 and gap < 1e-10),
        f"rows {lake} (lake) and {inactive} (inactive), no ag area, {days} "
        f"days: hru_frac_perv there {fmt(out['hru_frac_perv'][-1, rows])}; "
        f"days with |residual| > 1e-10 "
        f"{fmt((residual[:, rows] > 1e-10).sum(axis=0))}; sum of |residual| "
        f"{fmt(residual[:, rows].sum(axis=0))} inches; sum of infil "
        f"{fmt(infil[:, rows].sum(axis=0))}; largest | |residual| - infil * "
        f"hru_frac_perv | {gap:.3e}; soil_moist changed over the run on "
        f"these rows: "
        f"{fmt(np.ptp(out['soil_moist'][:, rows], axis=0) > 0)}; largest "
        f"|residual| on the other HRUs {others:.3e}",
    )
    print(
        f"    10.6 one-process Model, INACTIVE row {inactive}: sum of "
        f"|residual| {residual[:, inactive].sum():.6g} inches, hru_frac_perv "
        f"{out['hru_frac_perv'][-1, inactive]:.6g}"
    )
    model = coupled_model(
        "output_spinup",
        np.tile(static, (days, 1)),
        0,
        {"budget": "warn"},
        dis_edits={"hru_type": hru_type},
    )
    out = record(model, [resid, "hru_frac_perv", "infil"], days)
    residual = np.abs(out[resid])
    expected = out["infil"][:, rows] * out["hru_frac_perv"][:, rows]
    gap = np.abs(residual[:, rows] - expected).max()
    report(
        "10.6 in the coupled pair (PRMSRunoffAg first) the same loss is on "
        "the INACTIVE HRU too",
        bool(residual[:, inactive].sum() > 0 and gap < 1e-10),
        f"rows {lake} (lake) and {inactive} (inactive), {days} days: "
        f"hru_frac_perv there {fmt(out['hru_frac_perv'][-1, rows])}; days "
        f"with |soil zone residual| > 1e-10 "
        f"{fmt((residual[:, rows] > 1e-10).sum(axis=0))}; sum of |residual| "
        f"{fmt(residual[:, rows].sum(axis=0))} inches; sum of runoff's infil "
        f"{fmt(out['infil'][:, rows].sum(axis=0))}; largest | |residual| - "
        f"infil * hru_frac_perv | {gap:.3e}",
    )
    # the assert
    ag_row = int(np.argmax(static))
    hru_type = np.ones(len(static), dtype=int)
    hru_type[ag_row] = LAKE
    model = soil_model(dis_edits={"hru_type": hru_type})
    step, exc = run_until_error(model, 3)
    report(
        "10.6 ag_frac > 0 on a LAKE HRU at step 0: an AssertionError with "
        "no message",
        bool(isinstance(exc, AssertionError) and step == 0 and not str(exc)),
        f"row {ag_row}, ag_frac {static[ag_row]:.3g}; at step {step}: "
        f"{describe(exc)}",
    )
    later = np.tile(static, (days, 1))
    later[0, ag_row] = 0.0
    model = soil_model(dis_edits={"hru_type": hru_type}, ag_frac=later)
    step, exc = run_until_error(model, 5)
    report(
        "10.6 ag_frac > 0 on a LAKE HRU from step 1 on: not checked",
        bool(exc is None),
        f"ag_frac of row {ag_row} is 0 on day 0 and {static[ag_row]:.3g} "
        f"after; 5 steps: {describe(exc)}",
    )


# ----------------------------------------------------------------------
# 10.7
# ----------------------------------------------------------------------
def probe_10_7():
    """ObsET: aet_observed == -1.0 on an HRU with ag area."""
    days = n_days()
    cls = PRMSSoilzoneAgObsET
    aet = aet_observed()
    ag_frac = dynamic_ag_frac()
    inputs = load("output_analysis", ["transp_on", "potet", "hru_intcpevap"])
    intcp = inputs["hru_intcpevap"].values
    transp = inputs["transp_on"].values != 0.0
    potet = inputs["potet"].values
    in_data = (aet == -1.0) & (ag_frac > 0.0)
    print(
        f"    10.7 in the fgr files unedited: aet_observed is -1.0 on "
        f"{int((aet == -1.0).sum())} HRU-days, of them with ag_frac > 0: "
        f"{int(in_data.sum())}"
    )
    names = "AET_external ag_actet unused_ag_et iter_end_status".split()
    base = record(soil_model(cls, control={"budget": "error"}), names, days)
    first, last = 180, 190
    aet = aet.copy()
    aet[first : last + 1] = np.where(
        ag_frac[first : last + 1] > 0, -1.0, aet[first : last + 1]
    )
    model = soil_model(cls, control={"budget": "error"}, aet=aet)
    (out, exc) = attempt(lambda: record(model, names, days))
    if exc is not None:
        report("10.7 the analysis run", False, describe(exc))
        return
    missing = (aet == -1.0) & (ag_frac > 0.0)
    growing = missing & transp
    values, counts = np.unique(
        out["iter_end_status"][growing], return_counts=True
    )
    report(
        "10.7 where aet_observed is -1.0 on an HRU with ag area, the ag "
        "area gets no soil evapotranspiration and the status is 0 "
        "(converged)",
        bool(
            growing.any()
            and (out["AET_external"][missing] == -1.0).all()
            and out["ag_actet"][growing].sum()
            < 0.01 * base["ag_actet"][growing].sum()
            and (out["unused_ag_et"][growing] == 0.0).all()
            and (out["iter_end_status"][growing] == 0).all()
        ),
        f"aet_observed set to -1.0 on steps {first} to {last} where "
        f"ag_frac > 0, {days} days with budget 'error' and no error: it is "
        f"-1.0 with ag_frac > 0 on {int(missing.sum())} HRU-days "
        f"({int(missing.any(axis=1).sum())} days, "
        f"{int(missing.any(axis=0).sum())} HRUs), of them with transp_on "
        f"{int(growing.sum())}; there: AET_external is -1.0 on all: "
        f"{bool((out['AET_external'][missing] == -1.0).all())}; largest "
        f"ag_actet {out['ag_actet'][growing].max() if growing.any() else 0:.3g}"
        f" (not zero on {int((out['ag_actet'][growing] > 0).sum())} of them, "
        f"sum {out['ag_actet'][growing].sum():.6g} inches; largest "
        f"|ag_actet - hru_intcpevap| there "
        f"{np.abs(out['ag_actet'] - intcp)[growing].max():.3e})"
        f"; largest unused_ag_et "
        f"{out['unused_ag_et'][growing].max() if growing.any() else 0:.3g}; "
        f"iter_end_status values and counts "
        f"{dict(zip(values.tolist(), counts.tolist(), strict=True))}; mean "
        f"potet on those HRU-days "
        f"{potet[growing].mean() if growing.any() else 0:.4g} inches; for "
        f"contrast, on the same HRU-days of the run with the files "
        f"unedited: mean ag_actet "
        f"{base['ag_actet'][growing].mean() if growing.any() else 0:.4g}, "
        f"sum {base['ag_actet'][growing].sum() if growing.any() else 0:.6g} "
        f"inches",
    )


# ----------------------------------------------------------------------
# 10.8 and the third statement of 10.9
# ----------------------------------------------------------------------
def probe_10_8():
    """Supplied state of the Ag soil zone."""
    resid = residual_name(PRMSSoilzoneAg)
    cold = soil_model()
    refs = cold.model_dict[KEY]._refs
    moist = 0.5 * refs["soil_moist_max"]
    rechr = 0.5 * refs["soil_rechr_max"]
    lower = np.zeros_like(moist)
    default_ag_rechr = refs["ag_soil_rechr"].copy()
    default_ag_moist = refs["ag_soil_moist"].copy()
    restart_names = sorted(
        nn
        for nn, meta in type(cold.model_dict[KEY]).get_variables().items()
        if getattr(meta, "restart", False)
    )
    print(f"    10.8 restart variables: {restart_names}")
    print(f"    10.8 state_groups: {PRMSSoilzoneAg.state_groups}")

    state = {"soil_moist": moist, "soil_rechr": rechr, "soil_lower": lower}
    model = soil_model(control={"budget": "error"}, state=state)
    names = [resid, "soil_lower_redistribution", "soil_lower_prev"]
    (out, exc) = attempt(lambda: record(model, names, 3))
    if exc is not None:
        report(
            "10.8 an inconsistent soil_lower is hidden from the budget",
            False,
            describe(exc),
        )
    else:
        booked = out["soil_lower_redistribution"][0]
        report(
            "10.8 soil_lower supplied as 0 with soil_moist - soil_rechr > "
            "0: no budget error; the difference is booked as "
            "soil_lower_redistribution",
            bool(
                np.allclose(booked, moist - rechr, rtol=0, atol=1e-12)
                and (moist - rechr).max() > 0
            ),
            f"soil_moist and soil_rechr supplied as half of their maxima, "
            f"soil_lower 0; 3 steps with budget 'error' and no error; at "
            f"step 0 soil_lower_prev is 0 on all HRUs: "
            f"{bool((out['soil_lower_prev'][0] == 0).all())}; "
            f"soil_lower_redistribution sums to {booked.sum():.6g} inches "
            f"(soil_moist - soil_rechr sums to {(moist - rechr).sum():.6g}), "
            f"largest difference {np.abs(booked - (moist - rechr)).max():.3e}"
            f"; largest |residual| {np.abs(out[resid]).max():.3e}",
        )

    small = np.full_like(moist, 0.01)
    fractions = {
        "ag_soil_moist_init_frac": 0.5,
        "ag_soil_rechr_init_frac": 0.5,
    }
    refs = soil_model(param_edits=fractions).model_dict[KEY]._refs
    default_ag_rechr = refs["ag_soil_rechr"].copy()
    default_ag_moist = refs["ag_soil_moist"].copy()
    model, exc = attempt(
        lambda: soil_model(
            param_edits=fractions, state={"ag_soil_moist": small}
        )
    )
    if exc is not None:
        report("10.8 ag_soil_moist supplied alone", None, describe(exc))
    else:
        held = model.model_dict[KEY]._refs
        above = held["ag_soil_rechr"] > held["ag_soil_moist"]
        report(
            "10.8 ag_soil_moist supplied alone builds, and ag_soil_rechr "
            "keeps its default, above the supplied ag_soil_moist",
            bool(
                above.any()
                and np.array_equal(held["ag_soil_rechr"], default_ag_rechr)
            ),
            f"ag_soil_moist_init_frac and ag_soil_rechr_init_frac set to "
            f"0.5 (both are 0 in the fgr file, so the defaults there are "
            f"0); ag_soil_moist supplied as 0.01 (default "
            f"{default_ag_moist.min():.4g} to {default_ag_moist.max():.4g}); "
            f"ag_soil_rechr is the default on every HRU: "
            f"{np.array_equal(held['ag_soil_rechr'], default_ag_rechr)}; "
            f"ag_soil_rechr > ag_soil_moist on {int(above.sum())} of "
            f"{len(above)} HRUs",
        )

    watch = (
        "ag_soil_lower ag_soil_moist soil_moist slow_stor ssres_flow".split()
    )
    base = record(soil_model(), watch, 5)
    model, exc = attempt(
        lambda: soil_model(state={"ag_soil_lower": np.full_like(moist, 99.0)})
    )
    if exc is not None:
        report("10.8 ag_soil_lower supplied", None, describe(exc))
    else:
        start_value = model.model_dict[KEY]._refs["ag_soil_lower"].copy()
        out = record(model, watch, 5)
        report(
            "10.8 a supplied ag_soil_lower is discarded: the run equals the "
            "run without it",
            bool(
                (start_value == 99.0).all()
                and all(np.array_equal(out[nn], base[nn]) for nn in watch)
            ),
            f"ag_soil_lower supplied as 99 (held before step 0: "
            f"{bool((start_value == 99.0).all())}); 5 steps: {watch} are bit "
            f"for bit those of the run without it: "
            f"{all(np.array_equal(out[nn], base[nn]) for nn in watch)}; "
            f"largest ag_soil_lower after step 0 "
            f"{out['ag_soil_lower'][0].max():.4g}",
        )

    # 10.9, third statement: redistribution on a day with no change
    days = n_days()
    out = record(soil_model(), ["soil_lower_redistribution"], days)
    moved = out["soil_lower_redistribution"]
    report(
        "10.9 soil_lower_redistribution is not zero on days when ag_frac "
        "did not change",
        bool((moved[1:] != 0).any()),
        f"static ag_frac, {days} days: soil_lower_redistribution is not "
        f"zero on {int((moved[1:] != 0).sum())} HRU-days after step 0 "
        f"({int((moved[1:] != 0).any(axis=1).sum())} days, "
        f"{int((moved[1:] != 0).any(axis=0).sum())} HRUs), largest absolute "
        f"value {np.abs(moved[1:]).max():.3e} inches; at step 0 on "
        f"{int((moved[0] != 0).sum())} HRUs",
    )


def main() -> None:
    print(f"data: {DATA}")
    for probe in (
        probe_10_1,
        probe_10_2,
        probe_10_3,
        probe_10_4,
        probe_10_6,
        probe_10_7,
        probe_10_8,
    ):
        print(f"--- {probe.__name__}: {probe.__doc__.strip().splitlines()[0]}")
        try:
            probe()
        except Exception as exc:
            report(f"{probe.__name__} (the probe itself)", None, describe(exc))
            import traceback

            traceback.print_exc()
    print("\nsummary")
    for finding, verdict in RESULTS:
        print(f"  {verdict:14s} {finding}")


if __name__ == "__main__":
    main()
