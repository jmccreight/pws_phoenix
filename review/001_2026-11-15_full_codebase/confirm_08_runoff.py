"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 8
(08_runoff.md). Each probe runs the case a finding describes and
prints what happened. Nothing is written to disk.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_08_runoff.py

Data: the fgr_ag_2yr domain (8.1 the whole model from its spinup
control; 8.2 and 8.5 PRMSRunoffAg alone, fed from the answer files as
its regression test is) and three HRUs of drb_2yr (8.4, 8.6, 8.7:
the three with the most spill from open depressions in pywatershed's
answers).

8.3 and 8.5 were fixed on develop (aaa8862); the 8.5 probe runs the
case the re-check says no test reaches (rain on an HRU whose
`ag_frac` changed). Not probed here: 8.3, 8.8 to 8.11 (reading).
"""

import os
import pathlib as pl
import warnings

import numpy as np
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.hydrology.prms_runoff import PRMSRunoff, PRMSRunoffAg
from pws_phoenix.model import Model
from pws_phoenix.process import Process

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
DRB = DATA / "drb_2yr"
FGR = DATA / "fgr_ag_2yr"
RESULTS: list[tuple[str, str]] = []

DRB_INPUTS = (
    "soil_lower_prev soil_rechr_prev net_rain net_ppt net_snow potet "
    "snowmelt snow_evap pkwater_equiv pptmix_nopack snowcov_area "
    "through_rain hru_intcpevap intcp_changeover"
).split()
FGR_INPUTS = DRB_INPUTS + ["ag_soil_moist_prev", "ag_soil_rechr_prev"]
DPRST_GROUP = (
    "dprst_vol_open dprst_vol_clos dprst_area_open dprst_area_clos "
    "dprst_stor_hru"
).split()


def report(finding: str, confirmed: bool | None, observed: str) -> None:
    verdict = {True: "CONFIRMED", False: "NOT CONFIRMED", None: "SEE OUTPUT"}
    RESULTS.append((finding, verdict[confirmed]))
    print(f"[{finding}] {verdict[confirmed]}: {observed}", flush=True)


def describe(exc: BaseException | None) -> str:
    if exc is None:
        return "no error"
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    text = f"{type(exc).__module__}.{type(exc).__name__}: {first[:400]}"
    inner = exc.__cause__ or exc.__context__
    if inner is not None:
        text += f" (from {type(inner).__name__}: {str(inner)[:120]})"
    return text


def zero_division(exc) -> bool:
    """A ZeroDivisionError, or the SystemError that carries one out of
    a kernel compiled parallel=True."""
    inner = getattr(exc, "__cause__", None) or getattr(
        exc, "__context__", None
    )
    return isinstance(exc, ZeroDivisionError) or isinstance(
        inner, ZeroDivisionError
    )


def attempt(func):
    try:
        return func(), None
    except Exception as exc:
        return None, exc


def fmt(values) -> str:
    text = np.array2string(np.asarray(values), precision=6, separator=", ")
    return text.replace("\n", "")


def load_inputs(directory, names):
    return {
        nn: xr.load_dataarray(directory / f"{nn}.nc").rename(
            {"nhm_id": "nhru"}
        )
        for nn in names
    }


# ----------------------------------------------------------------------
# 8.1: the whole fgr_ag_2yr model, canopy computed
# ----------------------------------------------------------------------
def probe_8_1():
    """The canopy's changeover water in a model built from the control."""
    from pws_phoenix.prms_translate import model_from_control

    model = model_from_control(FGR / "spinup.control", control={})
    keys = list(model.model_dict)
    canopy = model.model_dict["prms_canopy"]
    runoff = model.model_dict["prms_runoff"]
    print(
        f"    8.1 processes: {keys}; runoff class "
        f"{type(runoff).__name__}, _intcp_changeover_in_net_rain = "
        f"{type(runoff)._intcp_changeover_in_net_rain}"
    )
    c_refs = canopy._refs
    r_refs = runoff._refs
    area = r_refs["hru_area"]
    n_days = int(model.ntime)
    answer_rain = xr.load_dataarray(
        FGR / "output_spinup" / "net_rain.nc"
    ).values
    answer_change = xr.load_dataarray(
        FGR / "output_spinup" / "intcp_changeover.nc"
    ).values
    total = 0.0
    budget_total = 0.0
    hru_days = 0
    days = 0
    largest = 0.0
    gap_sum = 0.0  # (GSFLOW net_rain - the port's net_rain) on those HRU-days
    change_sum = 0.0
    for tt in range(n_days):
        model.step(np.float64(86400.0))
        change = c_refs["intcp_changeover"]
        mask = change > 0.0
        if mask.any():
            days += 1
            hru_days += int(mask.sum())
            total += float((change * area).sum())
            largest = max(largest, float(change.max()))
            gap_sum += float(
                ((answer_rain[tt] - c_refs["net_rain"]) * area)[mask].sum()
            )
            change_sum += float((change * area)[mask].sum())
        budget_total += float((r_refs["intcp_changeover_budget"] * area).sum())
    answer_total = float((answer_change * area).sum())
    report(
        "8.1 the canopy's intcp_changeover reaches nothing in runoff",
        bool(total > 0.0 and budget_total == 0.0),
        f"{n_days} days, {len(area)} HRUs: the canopy's intcp_changeover is "
        f"positive on {hru_days} HRU-days of {days} days, largest "
        f"{largest:.4g} inches, total {total:.6g} acre-inches (GSFLOW's "
        f"answer file: {answer_total:.6g}); runoff's "
        f"intcp_changeover_budget totals {budget_total:.6g}",
    )
    report(
        "8.1 on those HRU-days GSFLOW's net_rain exceeds the port "
        "canopy's net_rain by the changeover",
        bool(change_sum > 0.0 and abs(gap_sum / change_sum - 1.0) < 0.05),
        f"sum of (GSFLOW net_rain - port net_rain) x area "
        f"{gap_sum:.6g} acre-inches; sum of the port's intcp_changeover x "
        f"area {change_sum:.6g}; ratio {gap_sum / change_sum:.4f}"
        if change_sum > 0.0
        else "no changeover in the run",
    )


# ----------------------------------------------------------------------
# PRMSRunoffAg alone, as tests/test_prms_runoff_ag.py builds it
# ----------------------------------------------------------------------
_FGR: dict = {}


def fgr_parts():
    if not _FGR:
        _FGR["inputs"] = load_inputs(FGR / "output_spinup", FGR_INPUTS)
        _FGR["static"] = xr.load_dataarray(FGR / "ag_frac_static.nc").values
    return _FGR


def ag_model(runoff_class, ag_frac_values, control):
    parts = fgr_parts()
    template = parts["inputs"]["potet"]
    ag_frac = xr.DataArray(
        ag_frac_values,
        dims=("time", "nhru"),
        coords={"time": template["time"], "nhru": template["nhru"]},
        name="ag_frac",
    )
    process_dict = {
        "prms_runoff_ag": {
            "class": runoff_class,
            "discretization": "nhru",
            "parameters": xr.load_dataset(FGR / "parameters_PRMSRunoffAg.nc"),
            "ag_frac": ag_frac,
            **parts["inputs"],
        },
    }
    discretizations = {
        "nhru": Discretization(
            ["nhru"], parameters=FGR / "parameters_dis_hru.nc"
        ),
    }
    return Model(process_dict, dict(control), discretizations=discretizations)


def probe_8_2():
    """PRMSRunoffAg with the flag False: the budget residual."""

    class Probe8FlagFalse(PRMSRunoffAg):
        _intcp_changeover_in_net_rain = False

    Process._registry.pop("Probe8FlagFalse", None)
    parts = fgr_parts()
    n_days = parts["inputs"]["potet"].sizes["time"]
    static = np.tile(parts["static"], (n_days, 1))
    model = ag_model(Probe8FlagFalse, static, {"budget": "warn"})
    refs = model.model_dict["prms_runoff_ag"]._refs
    residual_name = "Probe8FlagFalse_mass_residual"
    dprst_frac = refs["dprst_frac"]
    worst = 0.0  # | |residual| - changeover * dprst_frac |
    largest_residual = 0.0
    hru_days = 0
    days_bad = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_days):
            model.step(np.float64(1.0))
            residual = np.abs(refs[residual_name])
            expected = refs["intcp_changeover"] * dprst_frac
            worst = max(worst, float(np.abs(residual - expected).max()))
            bad = residual > 1e-10
            if bad.any():
                days_bad += 1
                hru_days += int(bad.sum())
                largest_residual = max(largest_residual, float(residual.max()))
    report(
        "8.2 with the flag False the Ag mass budget is off by "
        "intcp_changeover * dprst_frac",
        bool(hru_days > 0 and worst < 1e-10),
        f"{n_days} days: |residual| above 1e-10 on {hru_days} HRU-days of "
        f"{days_bad} days, largest {largest_residual:.4g} inches; largest "
        f"difference between |residual| and intcp_changeover * dprst_frac "
        f"over all HRU-days {worst:.3e}",
    )
    model_true, exc = attempt(
        lambda: ag_model(PRMSRunoffAg, static, {"budget": "error"})
    )
    _, exc = attempt(
        lambda: [model_true.step(np.float64(1.0)) for _ in range(n_days)]
    )
    report(
        "8.2 with the flag True (for contrast) the budget closes on every day",
        exc is None,
        describe(exc),
    )


def probe_8_5():
    """PRMSRunoffAg across a change of ag_frac on a day with rain
    (fixed by aaa8862; this is the case no test reaches)."""
    parts = fgr_parts()
    inputs = parts["inputs"]
    n_days = inputs["potet"].sizes["time"]
    static = parts["static"]
    wet = (inputs["net_rain"].values + inputs["snowmelt"].values) * (
        static > 0
    )
    # the change day: the wettest day on the agricultural HRUs, after
    # the first month
    day = 30 + int(np.argmax(wet[30:].sum(axis=1)))
    n_wet = int((wet[day] > 0).sum())
    cases = {
        "ag_frac halved from that day": (static, static * 0.5),
        "ag_frac doubled from that day (half before)": (static * 0.5, static),
        "ag_frac to zero from that day": (static, static * 0.0),
        "ag_frac from zero to its value on that day": (static * 0.0, static),
    }
    for label, (before, after) in cases.items():
        values = np.tile(before, (n_days, 1))
        values[day:] = after

        def run(values=values):
            model = ag_model(PRMSRunoffAg, values, {"budget": "error"})
            for _ in range(n_days):
                model.step(np.float64(1.0))
            return model

        _, exc = attempt(run)
        report(
            f"8.5 (fixed) {label}: the budget closes with "
            f"control['budget'] = 'error'",
            exc is None,
            f"change on day {day} (0-based), rain or melt on {n_wet} of "
            f"{int((static > 0).sum())} agricultural HRUs that day; "
            f"{n_days} days run: {describe(exc)}",
        )


# ----------------------------------------------------------------------
# three HRUs of drb_2yr
# ----------------------------------------------------------------------
_DRB: dict = {}


def drb_parts():
    if not _DRB:
        params = xr.load_dataset(DRB / "parameters_PRMSRunoff.nc")
        spill = xr.load_dataarray(DRB / "output" / "dprst_sroff_hru.nc").values
        order = np.argsort(spill.sum(axis=0))[::-1]
        pick = np.sort(order[:3])
        _DRB["pick"] = pick
        _DRB["params"] = params.isel(nhru=pick).load()
        _DRB["dis"] = xr.load_dataset(DRB / "parameters_dis_hru.nc").isel(
            nhru=pick
        )
        _DRB["inputs"] = {
            nn: da.isel(nhru=pick).load()
            for nn, da in load_inputs(DRB / "output", DRB_INPUTS).items()
        }
    return _DRB


def drb_model(
    control=None, param_edits=None, dis_edits=None, state=None, inputs=None
):
    parts = drb_parts()
    params = parts["params"].copy(deep=True)
    for nn, (row, value) in (param_edits or {}).items():
        params[nn].values[row] = value
    dis = parts["dis"].copy(deep=True)
    for nn, (row, value) in (dis_edits or {}).items():
        dis[nn].values[row] = value
    entries = {
        "class": PRMSRunoff,
        "discretization": "nhru",
        "parameters": params,
        **(inputs or parts["inputs"]),
    }
    for nn, vv in (state or {}).items():
        entries[nn] = xr.DataArray(np.asarray(vv), dims="nhru")
    return Model(
        {"prms_runoff": entries},
        dict(control or {}),
        discretizations={"nhru": Discretization(["nhru"], parameters=dis)},
    )


def run_until_error(model, n_days):
    for tt in range(n_days):
        try:
            model.step(np.float64(1.0))
        except Exception as exc:
            return tt, exc
    return n_days, None


def probe_8_4():
    """imperv_stor supplied without hru_impervstor."""
    parts = drb_parts()
    n_days = parts["inputs"]["potet"].sizes["time"]
    print(
        f"    the three drb HRUs (0-based positions): {fmt(parts['pick'])}; "
        f"hru_percent_imperv {fmt(parts['params']['hru_percent_imperv'].values)}"
        f", dprst_frac {fmt(parts['params']['dprst_frac'].values)}"
    )
    stor = np.full(3, 0.02)
    groups = PRMSRunoff.state_groups
    in_group = any("imperv_stor" in gg for gg in groups)
    built, exc = attempt(
        lambda: drb_model({"budget": "error"}, state={"imperv_stor": stor})
    )
    report(
        "8.4 imperv_stor is in no state group; a Model with it supplied "
        "alone builds",
        bool(built is not None and not in_group),
        f"state_groups {groups}; build: {describe(exc)}",
    )
    if built is not None:
        day, exc = run_until_error(built, n_days)
        report(
            "8.4 with budget 'error' the first step raises",
            bool(exc is not None and day == 0),
            f"raised at step {day}: {describe(exc)}",
        )
    quiet, exc = attempt(
        lambda: drb_model({"budget": "warn"}, state={"imperv_stor": stor})
    )
    plain, exc_2 = attempt(lambda: drb_model({"budget": "warn"}))
    if quiet is None or plain is None:
        report("8.4 the residual", None, describe(exc or exc_2))
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quiet.step(np.float64(1.0))
        plain.step(np.float64(1.0))
    refs = quiet.model_dict["prms_runoff"]._refs
    residual = refs["PRMSRunoff_mass_residual"].copy()
    expected = stor * refs["hru_percent_imperv"]
    report(
        "8.4 the step-1 residual is imperv_stor * hru_percent_imperv",
        bool(np.allclose(np.abs(residual), expected, rtol=1e-9, atol=1e-14)),
        f"|residual| {fmt(np.abs(residual))}, imperv_stor * "
        f"hru_percent_imperv {fmt(expected)}; without supplied state "
        f"{fmt(plain.model_dict['prms_runoff']._refs['PRMSRunoff_mass_residual'])}"
        f"; hru_impervstor_change {fmt(refs['hru_impervstor_change'])}",
    )
    # hru_impervstor supplied alone. Day 1 of the data has rain or
    # melt (see the first line of output below), so a second run has
    # no water on the first three days.
    dry = {nn: da.copy(deep=True) for nn, da in parts["inputs"].items()}
    for nn in (
        "net_rain net_ppt net_snow snowmelt through_rain intcp_changeover"
    ).split():
        dry[nn].values[:3] = 0.0
    as_is, exc = attempt(
        lambda: drb_model({}, state={"hru_impervstor": np.full(3, 0.5)})
    )
    if as_is is not None:
        as_is.step(np.float64(1.0))
        refs = as_is.model_dict["prms_runoff"]._refs
        print(
            f"    8.4 with the data as they are, step 1: net_rain "
            f"{fmt(parts['inputs']['net_rain'].values[0])}, snowmelt "
            f"{fmt(parts['inputs']['snowmelt'].values[0])}, imperv_stor "
            f"{fmt(refs['imperv_stor'])}, hru_impervstor "
            f"{fmt(refs['hru_impervstor'])}"
        )
    alone, exc = attempt(
        lambda: drb_model(
            {}, state={"hru_impervstor": np.full(3, 0.5)}, inputs=dry
        )
    )
    if alone is None:
        report("8.4 hru_impervstor alone", None, describe(exc))
        return
    refs = alone.model_dict["prms_runoff"]._refs
    before = refs["hru_impervstor"].copy()
    rows = []
    for _ in range(3):
        alone.step(np.float64(1.0))
        rows.append(
            f"imperv_stor {fmt(refs['imperv_stor'])} hru_impervstor "
            f"{fmt(refs['hru_impervstor'])}"
        )
    kept = bool(
        ((refs["hru_impervstor"] == 0.5) & (refs["imperv_stor"] == 0.0)).any()
    )
    wet = bool((refs["imperv_stor"] > 0.0).all())
    report(
        "8.4 hru_impervstor supplied alone (0.5) is kept on days with "
        "no water on the impervious part",
        kept if not wet else None,
        f"after the build {fmt(before)}; steps 1 to 3: " + "; ".join(rows),
    )


def probe_8_6():
    """A zero pervious fraction, and an open volume with no open
    depression."""
    parts = drb_parts()
    n_days = parts["inputs"]["potet"].sizes["time"]
    # 0.5 + 0.5: the pervious area is then exactly 0.0 (with the
    # HRU's own dprst_frac, 1 - dprst_frac left -4.6e-17)
    edits = {"hru_percent_imperv": (0, 0.5), "dprst_frac": (0, 0.5)}
    model, exc = attempt(lambda: drb_model({}, param_edits=edits))
    if model is None:
        report(
            "8.6 hru_percent_imperv + dprst_frac == 1",
            False,
            f"the build raised: {describe(exc)}",
        )
    else:
        refs = model.model_dict["prms_runoff"]._refs
        frac = refs["hru_frac_perv"].copy()
        day, exc = run_until_error(model, n_days)
        report(
            "8.6 hru_percent_imperv + dprst_frac == 1 on one HRU: built, "
            "then a division by zero stops a step",
            zero_division(exc),
            f"hru_frac_perv {fmt(frac)}; raised at step {day} of {n_days}: "
            f"{describe(exc)}",
        )

    # all depressions closed on HRU 0, and an open volume supplied
    def closed_case():
        edits = {"dprst_frac_open": (0, 0.0)}
        cold = drb_model({}, param_edits=edits)
        refs = cold.model_dict["prms_runoff"]._refs
        state = {nn: refs[nn].copy() for nn in DPRST_GROUP}
        open_max = refs["dprst_vol_open_max"].copy()
        state["dprst_vol_open"][0] = 1.0
        return open_max, drb_model({}, param_edits=edits, state=state)

    got, exc = attempt(closed_case)
    if got is None:
        report(
            "8.6 dprst_vol_open supplied where dprst_vol_open_max is 0",
            None,
            f"the build raised: {describe(exc)}",
        )
        return
    open_max, model = got
    day, exc = run_until_error(model, n_days)
    report(
        "8.6 dprst_vol_open > 0 supplied where dprst_vol_open_max is 0: "
        "built, then a division by zero stops a step",
        zero_division(exc),
        f"dprst_vol_open_max {fmt(open_max)}; raised at step {day} of "
        f"{n_days}: {describe(exc)}",
    )


def probe_8_7():
    """The spill of open depressions on an HRU that is not LAND."""
    parts = drb_parts()
    n_days = parts["inputs"]["potet"].sizes["time"]

    cold = drb_model({})
    c_refs = cold.model_dict["prms_runoff"]._refs
    # the depressions start full (the cold start leaves them at
    # dprst_frac_init of full, and without runoff from the pervious
    # part they never reach the spill threshold on these HRUs)
    state = {
        "dprst_vol_open": c_refs["dprst_vol_open_max"].copy(),
        "dprst_vol_clos": c_refs["dprst_vol_clos"].copy(),
        "dprst_area_open": c_refs["dprst_area_open_max"].copy(),
        "dprst_area_clos": c_refs["dprst_area_clos"].copy(),
    }
    state["dprst_stor_hru"] = (
        state["dprst_vol_open"] + state["dprst_vol_clos"]
    ) / c_refs["hru_area"]

    def totals(dis_edits):
        model = drb_model(
            {"budget": "error"}, dis_edits=dis_edits, state=state
        )
        refs = model.model_dict["prms_runoff"]._refs
        sums = {
            nn: np.zeros(3) for nn in ("dprst_sroff_hru", "sroff", "infil_hru")
        }
        for _ in range(n_days):
            model.step(np.float64(1.0))
            for nn in sums:
                sums[nn] += refs[nn]
        return sums

    land, exc = attempt(lambda: totals(None))
    if land is None:
        report("8.7 the three HRUs as LAND", None, describe(exc))
        return
    for code, word in ((2, "LAKE"), (3, "SWALE"), (0, "INACTIVE")):
        got, exc = attempt(lambda code=code: totals({"hru_type": (0, code)}))
        if got is None:
            report(f"8.7 hru_type {code} ({word})", None, describe(exc))
            continue
        report(
            f"8.7 hru_type {code} ({word}) on HRU 0: the depressions spill, "
            f"sroff is 0, the budget closes",
            bool(got["dprst_sroff_hru"][0] > 0.0 and got["sroff"][0] == 0.0),
            f"{n_days}-day sums on HRU 0, inches: dprst_sroff_hru "
            f"{got['dprst_sroff_hru'][0]:.6g}, sroff {got['sroff'][0]:.6g} "
            f"(as LAND: {land['dprst_sroff_hru'][0]:.6g} and "
            f"{land['sroff'][0]:.6g})",
        )


def main() -> None:
    for probe in (
        probe_8_1,
        probe_8_2,
        probe_8_5,
        probe_8_4,
        probe_8_6,
        probe_8_7,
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
