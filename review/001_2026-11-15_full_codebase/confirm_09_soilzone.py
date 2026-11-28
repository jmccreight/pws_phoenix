"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 9
(09_soilzone.md). Each probe runs the case a finding describes and
prints what happened. Nothing is written to disk.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_09_soilzone.py

Data: five HRUs of drb_2yr (0-based positions 3, 9, 227, 611, 683:
the three of the slice 8 script, which have depressions, and two with
many days of capillary excess), the soil zone fed from pywatershed's
answer files as its regression test is, `dt = 1.0` as there.

Every HRU of drb is LAND with `pref_flow_den == 0` and
`sat_threshold == 999`, so each probe edits the parameters it needs
in a copy.

Not probed here: 9.7, 9.8 (reading); pywatershed's side of 9.5 (its
`> zero` test) is read, not run.
"""

import os
import pathlib as pl
import warnings

import numpy as np
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.hydrology.prms_runoff import PRMSRunoff
from pws_phoenix.hydrology.prms_soilzone import (
    PRMSSoilzone,
    PRMSSoilzoneNoDprst,
)
from pws_phoenix.model import Model

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
DRB = DATA / "drb_2yr"
RESULTS: list[tuple[str, str]] = []
PICK = np.array([3, 9, 227, 611, 683])
DT = np.float64(1.0)

SOIL_INPUTS = (
    "dprst_evap_hru dprst_seep_hru hru_impervevap hru_intcpevap infil_hru "
    "potet transp_on snow_evap snowcov_area sroff sroff_vol"
).split()
RUNOFF_INPUTS = (
    "net_rain net_ppt net_snow potet snowmelt snow_evap pkwater_equiv "
    "pptmix_nopack snowcov_area through_rain hru_intcpevap intcp_changeover"
).split()
LAND, LAKE, SWALE, INACTIVE = 1, 2, 3, 0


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


_PARTS: dict = {}


def parts():
    if not _PARTS:
        names = sorted(set(SOIL_INPUTS) | set(RUNOFF_INPUTS))
        _PARTS["inputs"] = {
            nn: xr.load_dataarray(DRB / "output" / f"{nn}.nc")
            .rename({"nhm_id": "nhru"})
            .isel(nhru=PICK)
            .load()
            for nn in names
        }
        for cls_name in ("PRMSSoilzone", "PRMSSoilzoneNoDprst", "PRMSRunoff"):
            _PARTS[cls_name] = (
                xr.load_dataset(DRB / f"parameters_{cls_name}.nc")
                .isel(nhru=PICK)
                .load()
            )
        _PARTS["dis"] = (
            xr.load_dataset(DRB / "parameters_dis_hru.nc")
            .isel(nhru=PICK)
            .load()
        )
    return _PARTS


def edited(dataset, edits):
    """A deep copy with `name: value` (all HRUs) or `name: (row, value)`."""
    out = dataset.copy(deep=True)
    for nn, edit in (edits or {}).items():
        if isinstance(edit, tuple):
            out[nn].values[edit[0]] = edit[1]
        else:
            out[nn].values[:] = edit
    return out


def soil_entry(cls, param_edits=None, state=None, input_names=SOIL_INPUTS):
    pp = parts()
    names = [
        nn
        for nn in input_names
        if cls is PRMSSoilzone or not nn.startswith("dprst_")
    ]
    entry = {
        "class": cls,
        "discretization": "nhru",
        "parameters": edited(pp[cls.__name__], param_edits),
        **{nn: pp["inputs"][nn].copy(deep=True) for nn in names},
    }
    for nn, vv in (state or {}).items():
        entry[nn] = xr.DataArray(np.asarray(vv, dtype=float), dims="nhru")
    return entry


def soil_model(
    cls=PRMSSoilzone,
    control=None,
    param_edits=None,
    dis_edits=None,
    state=None,
):
    dis = edited(parts()["dis"], dis_edits)
    return Model(
        {"prms_soilzone": soil_entry(cls, param_edits, state)},
        dict(control or {}),
        discretizations={"nhru": Discretization(["nhru"], parameters=dis)},
    )


def n_days() -> int:
    return int(parts()["inputs"]["potet"].sizes["time"])


def run_until_error(model, days):
    for tt in range(days):
        try:
            model.step(DT)
        except Exception as exc:
            return tt, exc
    return days, None


def record(model, names, days):
    """The named arrays of the soil zone after each of `days` steps."""
    refs = model.model_dict["prms_soilzone"]._refs
    out = {nn: [] for nn in names}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(days):
            model.step(DT)
            for nn in names:
                out[nn].append(refs[nn].copy())
    return {nn: np.array(vv) for nn, vv in out.items()}


RESIDUAL = "PRMSSoilzone_mass_residual"


# ----------------------------------------------------------------------
# 9.1
# ----------------------------------------------------------------------
def probe_9_1():
    """Supplied pref_flow_stor above pref_flow_max, no preferential
    infiltration."""
    edits = {
        "sat_threshold": 2.0,
        "pref_flow_den": 0.25,
        "pref_flow_infil_frac": 0.0,
    }
    start = np.full(len(PICK), 1.5)
    days = n_days()

    def build(control):
        return soil_model(
            control=control, param_edits=edits, state={"pref_flow_stor": start}
        )

    model = build({"budget": "warn"})
    refs = model.model_dict["prms_soilzone"]._refs
    pref_flow_max = refs["pref_flow_max"].copy()
    sroff_in = parts()["inputs"]["sroff"].values
    out = record(
        model,
        [RESIDUAL, "dunnian_flow", "pref_flow_stor", "sroff", "pref_flow"],
        days,
    )
    residual = np.abs(out[RESIDUAL])
    excess0 = start - pref_flow_max
    bad_days = (residual > 1e-10).sum(axis=0)
    sroff_gain = out["sroff"] - sroff_in
    report(
        "9.1 supplied pref_flow_stor above pref_flow_max: dunnian flow "
        "that left no store",
        bool(
            (excess0 > 0).all()
            and np.allclose(out["dunnian_flow"][0], excess0, atol=1e-12)
            and np.allclose(residual[0], excess0, atol=1e-12)
        ),
        f"pref_flow_max {fmt(pref_flow_max)}, supplied pref_flow_stor "
        f"{fmt(start)}; step 0: dunnian_flow {fmt(out['dunnian_flow'][0])}, "
        f"|mass residual| {fmt(residual[0])}, pref_flow (interflow) "
        f"{fmt(out['pref_flow'][0])}, pref_flow_stor after "
        f"{fmt(out['pref_flow_stor'][0])}; sroff gained "
        f"{fmt(sroff_gain[0])}",
    )
    report(
        "9.1 the residual repeats until interflow drains the store",
        bool((bad_days > 1).all()),
        f"days with |residual| > 1e-10, per HRU: {fmt(bad_days)} of {days}; "
        f"sum of |residual| over those days {fmt(residual.sum(axis=0))} "
        f"inches; sum of dunnian_flow {fmt(out['dunnian_flow'].sum(axis=0))}"
        f"; final pref_flow_stor {fmt(out['pref_flow_stor'][-1])}",
    )
    model, exc = attempt(lambda: build({"budget": "error"}))
    step, exc = run_until_error(model, 3) if exc is None else (-1, exc)
    report(
        "9.1 with control['budget'] = 'error' the run stops",
        bool(exc is not None and step == 0),
        f"at step {step}: {describe(exc)}",
    )
    report(
        "9.1 the class has no check_initial_state of its own",
        "check_initial_state" not in vars(PRMSSoilzone)
        and "check_initial_state" not in vars(PRMSSoilzoneNoDprst),
        "'check_initial_state' is in neither class's own namespace",
    )


# ----------------------------------------------------------------------
# 9.2
# ----------------------------------------------------------------------
def probe_9_2():
    """soil_moist, soil_rechr and a soil_lower that is not their
    difference."""
    cold = soil_model()
    refs = cold.model_dict["prms_soilzone"]._refs
    # the cold start of these HRUs can be an empty reservoir: supply
    # half of each maximum instead
    moist = 0.5 * refs["soil_moist_max"]
    rechr = 0.5 * refs["soil_rechr_max"]
    frac_perv = refs["hru_frac_perv"].copy()
    lower = np.zeros(len(PICK))
    state = {"soil_moist": moist, "soil_rechr": rechr, "soil_lower": lower}

    _, exc = attempt(
        lambda: soil_model(state={"soil_moist": moist, "soil_rechr": rechr})
    )
    report(
        "9.2 (contrast) two of the three supplied raises at build",
        exc is not None,
        describe(exc),
    )
    model, exc = attempt(
        lambda: soil_model(control={"budget": "warn"}, state=state)
    )
    if exc is not None:
        report("9.2 the inconsistent three build", False, describe(exc))
        return
    out = record(
        model, [RESIDUAL, "soil_lower_prev", "soil_lower", "soil_moist"], 3
    )
    residual = np.abs(out[RESIDUAL])
    expected = (moist - rechr - lower) * frac_perv
    report(
        "9.2 soil_lower supplied as 0 with soil_moist - soil_rechr > 0: "
        "builds, and step 0 has a residual of (soil_moist - soil_rechr "
        "- soil_lower) * hru_frac_perv",
        bool(
            (expected > 0).all()
            and np.allclose(residual[0], expected, rtol=0, atol=1e-12)
            and (out["soil_lower_prev"][0] == lower).all()
            and (residual[1:] < 1e-10).all()
        ),
        f"supplied soil_moist {fmt(moist)}, soil_rechr {fmt(rechr)}, "
        f"soil_lower {fmt(lower)}; after step 0 soil_lower_prev "
        f"{fmt(out['soil_lower_prev'][0])} (what runoff reads), soil_lower "
        f"{fmt(out['soil_lower'][0])}; |residual| at step 0 "
        f"{fmt(residual[0])}, expected {fmt(expected)}; largest |residual| "
        f"at steps 1 and 2: {residual[1:].max():.3e}",
    )
    model = soil_model(control={"budget": "error"}, state=state)
    step, exc = run_until_error(model, 3)
    report(
        "9.2 with control['budget'] = 'error' the run stops at step 0",
        bool(exc is not None and step == 0),
        f"at step {step}: {describe(exc)}",
    )


# ----------------------------------------------------------------------
# 9.3
# ----------------------------------------------------------------------
TYPES = np.array([SWALE, LAND, LAND, LAKE, INACTIVE])


def probe_9_3():
    """HRUs that are not LAND: the two paths."""
    days = n_days()
    infil = parts()["inputs"]["infil_hru"].values
    names = [RESIDUAL, "soil_to_ssr", "pref_flow_stor", "dunnian_flow"]
    dis_edits = {"hru_type": TYPES}
    print(
        f"    9.3 hru_type by row: {fmt(TYPES)} (3 swale, 1 land, 2 lake, "
        f"0 inactive); days with infil_hru > 0: {fmt((infil > 0).sum(axis=0))}"
    )

    # path 2 alone: no preferential share
    model = soil_model(control={"budget": "warn"}, dis_edits=dis_edits)
    out = record(model, names, days)
    residual = np.abs(out[RESIDUAL])
    to_ssr = out["soil_to_ssr"]
    not_stored = [3, 4]
    gap = np.abs(residual - to_ssr)[:, not_stored].max()
    report(
        "9.3 path 2: on a LAKE and on an INACTIVE HRU the residual is "
        "soil_to_ssr",
        bool(
            (to_ssr[:, not_stored].sum(axis=0) > 0).all()
            and gap < 1e-10
            and residual[:, :3].max() < 1e-10
        ),
        f"{days} days, pref_flow_infil_frac 0: days with soil_to_ssr > 0, "
        f"per HRU {fmt((to_ssr > 0).sum(axis=0))}; days with |residual| > "
        f"1e-10 {fmt((residual > 1e-10).sum(axis=0))}; sum of |residual| "
        f"{fmt(residual.sum(axis=0))} inches; sum of soil_to_ssr "
        f"{fmt(to_ssr.sum(axis=0))}; largest | |residual| - soil_to_ssr | "
        f"on the lake and the inactive HRU {gap:.3e}; largest |residual| "
        f"on the swale and the two LAND HRUs {residual[:, :3].max():.3e}",
    )

    # path 1: a preferential share of infiltration on every HRU
    share = 0.3
    model = soil_model(
        control={"budget": "warn"},
        param_edits={"pref_flow_infil_frac": share},
        dis_edits=dis_edits,
    )
    refs = model.model_dict["prms_soilzone"]._refs
    pref_flow_max = refs["pref_flow_max"].copy()
    out = record(model, names, days)
    residual = np.abs(out[RESIDUAL])
    to_ssr = out["soil_to_ssr"]
    expected = infil * share
    expected[:, not_stored] += to_ssr[:, not_stored]
    gap = np.abs(residual - expected)[:, [0, 3, 4]].max()
    report(
        "9.3 path 1: with pref_flow_infil_frac > 0 on a SWALE, LAKE or "
        "INACTIVE HRU the residual is infil_hru * pref_flow_infil_frac "
        "(plus path 2's soil_to_ssr on the lake and the inactive HRU)",
        bool(
            gap < 1e-10
            and (residual[:, 0] > 1e-10).any()
            and residual[:, 1:3].max() < 1e-10
        ),
        f"{days} days, pref_flow_infil_frac {share}, pref_flow_max "
        f"{fmt(pref_flow_max)}: days with |residual| > 1e-10, per HRU "
        f"{fmt((residual > 1e-10).sum(axis=0))}; sum of |residual| "
        f"{fmt(residual.sum(axis=0))} inches; sum of infil_hru * "
        f"{share} {fmt((infil * share).sum(axis=0))}; largest difference "
        f"from the expected value on the three HRUs that are not LAND "
        f"{gap:.3e}; largest pref_flow_stor after a step "
        f"{out['pref_flow_stor'].max():.3e}; largest |residual| on the two "
        f"LAND HRUs {residual[:, 1:3].max():.3e}",
    )
    model = soil_model(
        control={"budget": "error"},
        param_edits={"pref_flow_infil_frac": share},
        dis_edits=dis_edits,
    )
    step, exc = run_until_error(model, days)
    report(
        "9.3 with control['budget'] = 'error' the run stops",
        exc is not None,
        f"at step {step}: {describe(exc)}",
    )


# ----------------------------------------------------------------------
# 9.4
# ----------------------------------------------------------------------
def division_in_prange():
    """What numba does with x / 0.0 in the body of a prange loop, and
    in an njit function called from it (compiled as the kernels are)."""
    import numba

    @numba.njit
    def helper(top, bottom):
        return top / bottom

    @numba.njit(parallel=True)
    def in_body(out, top, bottom):
        for ii in numba.prange(out.shape[0]):
            out[ii] = top[ii] / bottom[ii]

    @numba.njit(parallel=True)
    def in_helper(out, top, bottom):
        for ii in numba.prange(out.shape[0]):
            out[ii] = helper(top[ii], bottom[ii])

    @numba.njit
    def serial_body(out, top, bottom):
        for ii in range(out.shape[0]):
            out[ii] = top[ii] / bottom[ii]

    top = np.array([1.0, 0.0, 1.0])
    bottom = np.array([0.0, 0.0, 2.0])
    for label, func in (
        ("the division in the body of a prange loop", in_body),
        (
            "the division in an njit function called from a prange loop",
            in_helper,
        ),
        (
            "the division in a loop of an njit function without parallel",
            serial_body,
        ),
    ):
        out = np.full(3, -1.0)
        _, exc = attempt(lambda func=func, out=out: func(out, top, bottom))
        print(
            f"    numba {numba.__version__}, [1, 0, 1] / [0, 0, 2], {label}: "
            f"{describe(exc)}; out {fmt(out)}"
        )


def probe_9_4():
    """An HRU with no pervious area."""
    division_in_prange()
    infil = parts()["inputs"]["infil_hru"].values
    cases = {
        "PRMSSoilzone, hru_percent_imperv 0.5 and dprst_frac 0.5 on row 0": (
            PRMSSoilzone,
            {"hru_percent_imperv": (0, 0.5), "dprst_frac": (0, 0.5)},
        ),
        "PRMSSoilzoneNoDprst, hru_percent_imperv 1.0 on row 0": (
            PRMSSoilzoneNoDprst,
            {"hru_percent_imperv": (0, 1.0)},
        ),
    }
    names = (
        "cap_waterin soil_moist soil_rechr slow_stor soil_to_ssr ssres_flow "
        "soil_to_gw hru_actet " + RESIDUAL
    ).split()
    for label, (cls, edits) in cases.items():
        residual_name = f"{cls.__name__}_mass_residual"
        model, exc = attempt(
            lambda cls=cls, edits=edits: soil_model(cls, param_edits=edits)
        )
        if exc is not None:
            report(f"9.4 {label}: builds", False, describe(exc))
            continue
        frac = model.model_dict["prms_soilzone"]._refs["hru_frac_perv"].copy()
        step, exc = run_until_error(model, n_days())
        report(
            f"9.4 {label}: the build passes and step 0 stops on a division "
            f"by zero",
            bool(exc is not None and step == 0 and zero_division(exc)),
            f"hru_frac_perv {fmt(frac)}; infil_hru of row 0 on day 0 "
            f"{infil[0, 0]:.4g}; {n_days()} days, stopped at step {step}: "
            f"{describe(exc)}",
        )
        model = soil_model(cls, control={"budget": "warn"}, param_edits=edits)
        these = [nn.replace(RESIDUAL, residual_name) for nn in names]
        out = record(model, these, n_days())
        row0 = {nn: out[nn][:, 0] for nn in these}
        not_finite = {
            nn: int((~np.isfinite(vv)).sum()) for nn, vv in row0.items()
        }
        lost = np.abs(row0[residual_name])
        gap = np.abs(lost - infil[:, 0]).max()
        other_bad = [
            nn for nn in these if (~np.isfinite(out[nn][:, 1:])).any()
        ]
        report(
            f"9.4 {label}: what the run gives instead (budget 'warn')",
            None,
            "row 0 after step 0: "
            + ", ".join(f"{nn} {vv[0]:.4g}" for nn, vv in row0.items())
            + f"; over the run the sum of |residual| on row 0 is "
            f"{lost.sum():.6g} inches, the sum of infil_hru {infil[:, 0].sum():.6g}"
            f", largest | |residual| - infil_hru | {gap:.3e}"
            f"; days of {n_days()} with a value that is not finite on row "
            f"0: {not_finite}; variables with such a value on another row: "
            f"{other_bad}",
        )
        model = soil_model(cls, control={"budget": "error"}, param_edits=edits)
        step, exc = run_until_error(model, 3)
        report(
            f"9.4 {label}: with control['budget'] = 'error'",
            None,
            f"stopped at step {step}: {describe(exc)}",
        )


# ----------------------------------------------------------------------
# 9.5
# ----------------------------------------------------------------------
def probe_9_5():
    """nan and a negative value in pref_flow_infil_frac."""
    _, exc = attempt(
        lambda: soil_model(param_edits={"pref_flow_infil_frac": (0, -0.1)})
    )
    report(
        "9.5 (contrast) a negative pref_flow_infil_frac raises at build",
        isinstance(exc, ValueError),
        describe(exc),
    )
    model, exc = attempt(
        lambda: soil_model(
            control={"budget": "warn"},
            param_edits={"pref_flow_infil_frac": (0, np.nan)},
        )
    )
    if exc is not None:
        report("9.5 a nan pref_flow_infil_frac builds", False, describe(exc))
        return
    names = (
        "pref_flow_stor soil_moist soil_rechr slow_stor ssres_flow "
        "soil_to_gw hru_actet recharge pref_flow_infil cap_waterin "
        "pref_flow_in ssres_in ssres_stor soil_moist_tot dunnian_flow sroff "
        + RESIDUAL
    ).split()
    days = n_days()
    out = record(model, names, days)
    nan_days = {nn: int(np.isnan(out[nn][:, 0]).sum()) for nn in names}
    nan_row0 = [nn for nn in names if nan_days[nn] > 0]
    nan_other = [nn for nn in names if np.isnan(out[nn][:, 1:]).any()]
    report(
        "9.5 a nan pref_flow_infil_frac builds, and the port's `!= 0.0` "
        "test enters the block: nan in that HRU's preferential store",
        bool("pref_flow_stor" in nan_row0) and not nan_other,
        f"nan on row 0, {days} days: days with nan on row 0, by variable "
        f"{ {nn: nan_days[nn] for nn in nan_row0} }; never nan there: "
        f"{[nn for nn in names if nn not in nan_row0]}; nan on another row "
        f"in {nan_other}. pywatershed's `> zero` test was not run",
    )
    report(
        "9.5 the nan spreads to soil_moist and every flux of that HRU",
        bool("soil_moist" in nan_row0 and "ssres_flow" in nan_row0),
        f"soil_moist nan on {nan_days['soil_moist']} days, ssres_flow on "
        f"{nan_days['ssres_flow']}, the mass residual on "
        f"{nan_days[RESIDUAL]}",
    )


# ----------------------------------------------------------------------
# 9.6
# ----------------------------------------------------------------------
def pair_model(soil_cls, soil_first=False, dis_edits=None, control=None):
    pp = parts()
    runoff_entry = {
        "class": PRMSRunoff,
        "discretization": "nhru",
        "parameters": pp["PRMSRunoff"].copy(deep=True),
        **{nn: pp["inputs"][nn].copy(deep=True) for nn in RUNOFF_INPUTS},
    }
    from_files = "potet transp_on snow_evap snowcov_area hru_intcpevap".split()
    entry = soil_entry(soil_cls, input_names=from_files)
    for nn in RUNOFF_INPUTS:
        if nn in entry:
            entry[nn] = runoff_entry[nn]  # one array for a shared input
    pairs = [("prms_runoff", runoff_entry), ("prms_soilzone", entry)]
    if soil_first:
        pairs.reverse()
    dis = edited(pp["dis"], dis_edits)
    return Model(
        dict(pairs),
        dict(control or {}),
        discretizations={"nhru": Discretization(["nhru"], parameters=dis)},
    )


def probe_9_6():
    """hru_frac_perv written by runoff and by the soil zone."""
    pp = parts()
    print(
        f"    9.6 hru_percent_imperv "
        f"{fmt(pp['PRMSRunoff']['hru_percent_imperv'].values)}, dprst_frac "
        f"{fmt(pp['PRMSRunoff']['dprst_frac'].values)}"
    )

    def fractions(model):
        refs = model.model_dict["prms_runoff"]._refs
        return refs["hru_frac_perv"].copy(), refs["hru_perv"] / refs[
            "hru_area"
        ]

    model, exc = attempt(lambda: pair_model(PRMSSoilzone))
    if exc is not None:
        report("9.6 PRMSRunoff + PRMSSoilzone builds", False, describe(exc))
    else:
        frac, own = fractions(model)
        report(
            "9.6 (contrast) PRMSRunoff + PRMSSoilzone: hru_frac_perv is "
            "runoff's hru_perv / hru_area",
            bool(np.array_equal(frac, own)),
            f"hru_frac_perv {fmt(frac)}; hru_perv / hru_area {fmt(own)}",
        )

    model, exc = attempt(
        lambda: pair_model(PRMSSoilzoneNoDprst, control={"budget": "error"})
    )
    if exc is not None:
        report(
            "9.6 PRMSRunoff + PRMSSoilzoneNoDprst builds", False, describe(exc)
        )
    else:
        frac, own = fractions(model)
        step, exc = run_until_error(model, n_days())
        report(
            "9.6 PRMSRunoff + PRMSSoilzoneNoDprst (built by hand) builds "
            "with no error, and runoff reads a hru_frac_perv that is not "
            "its own hru_perv / hru_area",
            bool(not np.allclose(frac, own, rtol=1e-12, atol=0)),
            f"hru_frac_perv {fmt(frac)}; runoff's hru_perv / hru_area "
            f"{fmt(own)}; {n_days()} days with control['budget'] = 'error': "
            f"stopped at step {step}: {describe(exc)}"
            if exc is not None
            else f"hru_frac_perv {fmt(frac)}; runoff's hru_perv / hru_area "
            f"{fmt(own)}; {n_days()} days with control['budget'] = 'error' "
            f"ran with no error",
        )

    # an INACTIVE HRU (row 0), the two orders of process_dict
    values = {}
    for soil_first in (False, True):
        label = "soil zone first" if soil_first else "runoff first"
        model, exc = attempt(
            lambda soil_first=soil_first: pair_model(
                PRMSSoilzone,
                soil_first=soil_first,
                dis_edits={"hru_type": (0, INACTIVE)},
            )
        )
        if exc is not None:
            print(f"    9.6 inactive row 0, {label}: {describe(exc)}")
            continue
        values[label] = fractions(model)[0]
        print(
            f"    9.6 inactive row 0, {label}: hru_frac_perv "
            f"{fmt(values[label])}"
        )
    if len(values) == 2:
        first, second = values.values()
        report(
            "9.6 on an INACTIVE HRU the value of hru_frac_perv depends on "
            "the order of process_dict",
            bool(
                first[0] != second[0] and np.array_equal(first[1:], second[1:])
            ),
            f"row 0: {first[0]:.6f} with runoff first (the soil zone "
            f"writes last), {second[0]:.6f} with the soil zone first; the "
            f"other rows are equal",
        )
    else:
        report(
            "9.6 on an INACTIVE HRU the value of hru_frac_perv depends on "
            "the order of process_dict",
            None,
            f"only these orders built: {list(values)}",
        )


def main() -> None:
    print(f"data: {DATA}; HRUs (0-based): {fmt(PICK)}")
    for probe in (
        probe_9_1,
        probe_9_2,
        probe_9_3,
        probe_9_4,
        probe_9_5,
        probe_9_6,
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
