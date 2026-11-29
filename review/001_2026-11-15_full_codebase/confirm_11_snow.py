"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 11
(11_snow.md). Each probe runs the case a finding describes and prints
what happened. Nothing is written to disk.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_11_snow.py

Data: the whole drb_2yr domain (765 HRUs, 731 days from 1979-01-01),
PRMSSnow as a one-process Model fed from pywatershed's answer files as
its regression test is, `dt = 1.0`. Every HRU of drb is LAND, with
`snowpack_init == 0`, `melt_look == 90`, `melt_force == 140`, five
depletion curves.

Not probed here: the MPI half of 11.1 and 11.2 (3.7); 11.7 items 1, 2,
5, 6 and 11.8 (reading); the October 1 reset of 11.6 (reading). The
probes of 11.5 read memory outside an array and are run last.
"""

import os
import pathlib as pl
import warnings

import numpy as np
import xarray as xr
from pws_phoenix.discretization import Discretization
from pws_phoenix.hydrology.prms_snow import PRMSSnow
from pws_phoenix.model import Model

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
DRB = DATA / "drb_2yr"
RESULTS: list[tuple[str, str]] = []
DT = np.float64(1.0)
DNEARZERO = 2.23e-16

INPUTS = (
    "hru_ppt hru_intcpevap net_ppt net_rain net_snow orad_hru potet pptmix "
    "prmx swrad tavgc tmaxc tminc transp_on"
).split()
OUTPUTS = (
    "pkwater_equiv pk_ice freeh2o snowmelt snow_evap through_rain "
    "snowcov_area iso mso tcal pk_depth pk_den albedo pk_temp pk_def"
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


def parts():
    if not _PARTS:
        _PARTS["inputs"] = {
            nn: xr.load_dataarray(DRB / "output" / f"{nn}.nc").rename(
                {"nhm_id": "nhru"}
            )
            for nn in INPUTS
        }
        params = xr.load_dataset(DRB / "parameters_PRMSSnow.nc")
        soltab = xr.load_dataarray(
            DRB / "output" / "soltab_horad_potsw.nc"
        ).rename({"doy": "ndoy", "nhm_id": "nhru"})
        _PARTS["params"] = xr.merge(
            [params, soltab.to_dataset(name="soltab_horad_potsw")]
        )
        _PARTS["dis"] = xr.load_dataset(DRB / "parameters_dis_hru.nc")
    return _PARTS


def snow_model(
    control=None, params=None, input_edits=None, state=None, dis=None
):
    """`input_edits`: `name: function(array)` applied to a copy's values.
    `state`: `name: value or (nhru,) array`, supplied initial state."""
    pp = parts()
    entry = {
        "class": PRMSSnow,
        "discretization": "nhru",
        "parameters": (
            pp["params"].copy(deep=True) if params is None else params
        ),
    }
    for nn in INPUTS:
        arr = pp["inputs"][nn].copy(deep=True)
        if input_edits and nn in input_edits:
            input_edits[nn](arr.values)
        entry[nn] = arr
    nhru = pp["dis"].sizes["nhru"]
    for nn, vv in (state or {}).items():
        entry[nn] = xr.DataArray(
            np.broadcast_to(np.asarray(vv, dtype=float), (nhru,)).copy(),
            dims="nhru",
        )
    dis = pp["dis"].copy(deep=True) if dis is None else dis
    return Model(
        {"prms_snow": entry},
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
    """The named arrays after each of `days` steps, and the residual of
    the mass budget computed here from its seven terms."""
    refs = model.model_dict["prms_snow"]._refs
    out = {nn: [] for nn in [*names, "residual"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(days):
            model.step(DT)
            for nn in names:
                out[nn].append(refs[nn].copy())
            out["residual"].append(
                refs["net_rain"]
                + refs["net_snow"]
                - refs["snow_evap"]
                - refs["snowmelt"]
                - refs["through_rain"]
                - refs["freeh2o_change"]
                - refs["pk_ice_change"]
            )
    return {nn: np.array(vv) for nn, vv in out.items()}


_BASE: dict = {}


def base():
    if not _BASE:
        _BASE.update(record(snow_model(), OUTPUTS, n_days()))
    return _BASE


def same(left, right) -> bool:
    return bool(np.array_equal(left, right, equal_nan=True))


# ----------------------------------------------------------------------
def probe_11_1():
    """No state group; the guard on snowpack_init."""
    bb = base()
    supplied = 5.0
    model, exc = attempt(lambda: snow_model(state={"pkwater_equiv": supplied}))
    if exc is not None:
        report("11.1 a", False, f"the build raised: {describe(exc)}")
    else:
        got = record(model, OUTPUTS, n_days())
        resid = got["residual"]
        first_day = np.argmax(np.abs(resid) > 1e-10, axis=0)
        has = (np.abs(resid) > 1e-10).any(axis=0)
        cols = np.arange(resid.shape[1])
        on_day = resid[first_day, cols]
        melt_on_day = got["snowmelt"][first_day, cols]
        base_melt = bb["snowmelt"][first_day, cols]
        pack_sum = got["pk_ice"] + got["freeh2o"]
        blind = (got["pkwater_equiv"] > DNEARZERO) & (pack_sum < DNEARZERO)
        before = np.arange(resid.shape[0])[:, None] < first_day[None, :]
        report(
            "11.1 a",
            bool(has.all() and np.allclose(on_day, -supplied, atol=0.5)),
            f"`pkwater_equiv = {supplied}` supplied alone on 765 HRUs: "
            f"the build accepts it. HRUs with a residual above 1e-10: "
            f"{int(has.sum())}; its first day per HRU: step "
            f"{int(first_day.min())} to {int(first_day.max())}; the "
            f"residual on that day: {on_day.min():.6f} to "
            f"{on_day.max():.6f}; `snowmelt` on that day minus the "
            f"unsupplied run's: {(melt_on_day - base_melt).min():.6f} to "
            f"{(melt_on_day - base_melt).max():.6f}; days with a "
            f"residual per HRU: "
            f"{int((np.abs(resid) > 1e-10).sum(axis=0).min())} to "
            f"{int((np.abs(resid) > 1e-10).sum(axis=0).max())}; sum of "
            f"the residual per HRU: {resid.sum(axis=0).min():.6f} to "
            f"{resid.sum(axis=0).max():.6f}. Before that day: minimum "
            f"`freeh2o` "
            f"{got['freeh2o'][before].min() if before.any() else np.nan:.6f}"
            f" on {int(before.sum())} HRU-days, largest residual "
            f"{np.abs(resid[before]).max() if before.any() else np.nan:.3e}"
            f". Whole run: HRU-days with `freeh2o < 0`: "
            f"{int((got['freeh2o'] < 0).sum())}, minimum "
            f"{got['freeh2o'].min():.6f}; `pkwater_equiv` after step 0: "
            f"{got['pkwater_equiv'][0].min():.6f} to "
            f"{got['pkwater_equiv'][0].max():.6f}. "
            f"HRU-days with `pkwater_equiv > 2.23e-16` and `pk_ice + "
            f"freeh2o < 2.23e-16` (canopy sees no pack): "
            f"{int(blind.sum())} on {int(blind.any(axis=0).sum())} HRUs.",
        )
        model = snow_model({"budget": "error"}, state={"pkwater_equiv": 5.0})
        step, exc = run_until_error(model, n_days())
        report(
            "11.1 a, budget error",
            exc is not None,
            f"stops at step {step}: {describe(exc)}",
        )

    def with_init(value):
        params = parts()["params"].copy(deep=True)
        params["snowpack_init"].values[0] = value
        return attempt(lambda: snow_model(params=params))[1]

    positive, negative, nan = (
        with_init(1.0),
        with_init(-1.0),
        with_init(np.nan),
    )
    report(
        "11.1 b, the guard",
        isinstance(positive, NotImplementedError)
        and negative is None
        and nan is None,
        f"`snowpack_init[0] = 1.0`: {describe(positive)}. `-1.0`: "
        f"{describe(negative)}. nan: {describe(nan)}.",
    )
    report(
        "11.1 c, declarations",
        PRMSSnow.state_groups == () and PRMSSnow.required_initial_state == (),
        f"`PRMSSnow.state_groups` = {PRMSSnow.state_groups}, "
        f"`required_initial_state` = {PRMSSnow.required_initial_state}.",
    )


def probe_11_2():
    """A zero row of soltab_horad_potsw under a pack."""
    bb = base()
    # the HRUs with a pack on the most days of the unedited run
    days_with_pack = (bb["pkwater_equiv"] > 0).sum(axis=0)
    hru = int(np.argmax(days_with_pack))

    def run(orad_value, storms):
        params = parts()["params"].copy(deep=True)
        params["soltab_horad_potsw"].values[:, hru] = 0.0
        if storms:
            params["tstorm_mo"].values[:, hru] = 1

        def set_orad(values):
            values[:, hru] = orad_value

        model = snow_model(
            params=params,
            input_edits={"orad_hru": set_orad, "swrad": set_orad},
        )
        return attempt(lambda: record(model, OUTPUTS, n_days()))

    notes = []
    raised = False
    finite = True
    for orad_value, storms in ((0.0, False), (0.0, True), (100.0, True)):
        got, exc = run(orad_value, storms)
        label = (
            f"`orad_hru = {orad_value}`, `tstorm_mo = "
            f"{1 if storms else 'as in drb'}`"
        )
        if exc is not None:
            raised = True
            notes.append(f"{label}: {describe(exc)}")
            continue
        nan_names = [nn for nn in OUTPUTS if np.isnan(got[nn][:, hru]).any()]
        finite = finite and not nan_names
        others = np.delete(np.arange(got["snowmelt"].shape[1]), hru)
        notes.append(
            f"{label}: no error in {n_days()} steps; days with a pack "
            f"on the HRU: {int((got['pkwater_equiv'][:, hru] > 0).sum())}; "
            f"variables with a nan on the HRU: {nan_names or 'none'}; "
            f"the other 764 HRUs equal the unedited run: "
            f"{all(same(got[nn][:, others], bb[nn][:, others]) for nn in OUTPUTS)}"
        )
    report(
        "11.2",
        raised,
        f"HRU {hru} (pack on {int(days_with_pack[hru])} days of the "
        f"unedited run), its 366 rows of `soltab_horad_potsw` set to 0. "
        + " | ".join(notes)
        + (
            ""
            if raised
            else " The division is in the body of the `numba.prange` "
            "loop, where numba 0.68.1 gives nan or inf and no error "
            "(the 9.4 result)."
        ),
    )


def probe_11_3():
    """pkwater_equiv against pk_ice + freeh2o at every step end."""
    bb = base()
    pkw = bb["pkwater_equiv"]
    both = bb["pk_ice"] + bb["freeh2o"]
    port_no_pack = both < DNEARZERO
    pws_pack = pkw > DNEARZERO  # pywatershed: not (pkwater_ante < DNEARZERO)
    pws_pack_exact = ~(pkw < DNEARZERO)
    differ = pws_pack_exact & port_no_pack
    differ_other = (~pws_pack_exact) & (~port_no_pack)
    gap = np.abs(pkw - both)
    with_pack = pkw > 0
    smallest = pkw[with_pack].min() if with_pack.any() else np.nan
    cov_type = parts()["params"]["cov_type"].values
    net_rain = parts()["inputs"]["net_rain"].values
    last_step = pkw.shape[0] - 1
    cases = "; ".join(
        f"step {tt}, HRU {hh}: `pkwater_equiv` {pkw[tt, hh]:.3e}, "
        f"`pk_ice` {bb['pk_ice'][tt, hh]:.3e}, `freeh2o` "
        f"{bb['freeh2o'][tt, hh]:.3e}, `cov_type` {int(cov_type[hh])}, "
        f"`pkwater_equiv` one step later "
        f"{pkw[min(tt + 1, last_step), hh]:.3e}, `net_rain` one step "
        f"later {net_rain[min(tt + 1, last_step), hh]:.3e}"
        for tt, hh in zip(*np.nonzero(differ), strict=True)
    )
    report(
        "11.3",
        None,
        f"drb, {pkw.shape[0]} step ends x {pkw.shape[1]} HRUs: HRU-days "
        f"with a pack (`pkwater_equiv > 0`): {int(with_pack.sum())}. "
        f"HRU-days where pywatershed's test says pack (`not "
        f"pkwater_equiv < 2.23e-16`) and canopy's says none (`pk_ice + "
        f"freeh2o < 2.23e-16`): {int(differ.sum())}; the reverse: "
        f"{int(differ_other.sum())} (with `>` in place of `not <`: "
        f"{int((pws_pack & port_no_pack).sum())}). Largest "
        f"`|pkwater_equiv - (pk_ice + freeh2o)|`: {gap.max():.3e}; "
        f"HRU-days where the two are not equal: {int((gap > 0).sum())}. "
        f"Smallest nonzero `pkwater_equiv` at a step end: {smallest:.3e}; "
        f"HRU-days with `0 < pkwater_equiv < 1e-10`: "
        f"{int(((pkw > 0) & (pkw < 1e-10)).sum())}. The differing "
        f"HRU-days: {cases}.",
    )


def probe_11_4():
    """ai is restart state that the first step discards."""
    bb = base()
    model = snow_model(state={"ai": 7.0})
    refs = model.model_dict["prms_snow"]._refs
    at_build = refs["ai"].copy()
    got = record(model, [*OUTPUTS, "ai"], 60)
    equal = all(same(got[nn], bb[nn][:60]) for nn in OUTPUTS)
    restart_names = PRMSSnow.get_restart_variables()
    report(
        "11.4",
        bool(
            (at_build == 7.0).all()
            and "ai" in restart_names
            and equal
            and not (got["ai"][0] == 7.0).any()
        ),
        f"`ai` in `PRMSSnow.get_restart_variables()` "
        f"({len(restart_names)} names): {'ai' in restart_names}. "
        f"Supplied `ai = 7.0`: accepted, the buffer holds "
        f"{fmt(np.unique(at_build))} after the build; after step 0 its "
        f"values are {fmt(np.unique(got['ai'][0])[:4])} ...; HRUs still "
        f"at 7.0: {int((got['ai'][0] == 7.0).sum())}. The "
        f"{len(OUTPUTS)} recorded variables over 60 steps equal the run "
        f"without it, bit for bit: {equal}.",
    )


def probe_11_6():
    """Season flags by equality with the day of year; trace snow."""
    bb = base()
    times = parts()["inputs"]["potet"]["time"].values
    start = np.datetime64("1979-06-01")
    stop = np.datetime64("1979-09-30")
    first = int(np.searchsorted(times, start))
    last = int(np.searchsorted(times, stop))
    model = snow_model({"start_time": start, "end_time": stop})
    got = record(model, ["iso", "mso"], last - first + 1)
    report(
        "11.6, season flags",
        bool(
            (got["iso"] == 1).all()
            and (got["mso"] == 1).all()
            and (bb["iso"][first : last + 1] == 2).all()
        ),
        f"a cold start on 1979-06-01 (day of year 152; `melt_look` 90, "
        f"`melt_force` 140), run to 1979-09-30: `iso` values "
        f"{fmt(np.unique(got['iso']))}, `mso` values "
        f"{fmt(np.unique(got['mso']))}. The run from 1979-01-01 on the "
        f"same days: `iso` {fmt(np.unique(bb['iso'][first : last + 1]))}, "
        f"`mso` {fmt(np.unique(bb['mso'][first : last + 1]))}.",
    )

    # a trace all-snow day on HRUs with no pack: a summer day
    day = first + 45
    trace = 5.0e-7
    no_pack = bb["pkwater_equiv"][day - 1] == 0.0

    def fill(value):
        def edit(values):
            values[day, :] = value

        return edit

    edits = {
        "net_snow": fill(trace),
        "net_ppt": fill(trace),
        "hru_ppt": fill(trace),
        "net_rain": fill(0.0),
        "prmx": fill(0.0),
        "pptmix": fill(0.0),
    }
    model = snow_model(input_edits=edits)
    got = record(model, OUTPUTS, day + 1)
    melt = got["snowmelt"][day]
    rain = got["through_rain"][day]
    resid = got["residual"][day]
    twice = (melt == trace) & (rain == trace)
    model = snow_model({"budget": "error"}, input_edits=edits)
    step, exc = run_until_error(model, day + 2)
    report(
        "11.6, trace snow",
        bool(twice.any() and np.allclose(resid[twice], -trace, atol=1e-12)),
        f"step {day} ({times[day].astype('datetime64[D]')}), `net_snow = "
        f"net_ppt = hru_ppt = {trace}`, `net_rain = 0` on every HRU "
        f"({int(no_pack.sum())} without a pack the day before): HRUs "
        f"with `snowmelt == {trace}` and `through_rain == {trace}`: "
        f"{int(twice.sum())}; the residual on them: "
        f"{resid[twice].min() if twice.any() else np.nan:.3e} to "
        f"{resid[twice].max() if twice.any() else np.nan:.3e}; the "
        f"other HRUs: `snowmelt` {fmt(np.unique(melt[~twice])[:3])}, "
        f"`through_rain` {fmt(np.unique(rain[~twice])[:3])}. "
        f"`budget = 'error'`: stops at step {step}: {describe(exc)}",
    )


def probe_11_7():
    """Item 3: a per-HRU den_max does not raise; HRU 0's value is used."""
    bb = base()
    pp = parts()["params"]
    nhru = pp.sizes["nhru"]
    notes = []
    all_equal = True
    for name in ("den_max", "den_init", "settle_const"):
        values = np.full(nhru, float(pp[name].values[0]) * 0.5)
        values[0] = float(pp[name].values[0])
        params = pp.drop_vars(name).copy(deep=True)
        params[name] = xr.DataArray(values, dims="nhru")
        model, exc = attempt(lambda params=params: snow_model(params=params))
        if exc is not None:
            all_equal = False
            notes.append(f"`{name}` on `nhru`: {describe(exc)}")
            continue
        got = record(model, OUTPUTS, 120)
        equal = all(same(got[nn], bb[nn][:120]) for nn in OUTPUTS)
        all_equal = all_equal and equal
        notes.append(
            f"`{name}` on `nhru` (HRU 0 as in drb, the other 764 "
            f"halved): no error; 120 steps equal the unedited run bit "
            f"for bit: {equal}"
        )
    report("11.7 item 3", all_equal, " | ".join(notes))


def probe_11_5():
    """Indices taken on trust. These runs read memory outside an array."""
    bb = base()
    pp = parts()["params"]
    days = 120
    notes = []
    no_error = True
    for value in (0, 6, 1000):
        params = pp.copy(deep=True)
        hru = int(np.argmax((bb["pkwater_equiv"][:days] > 0).sum(axis=0)))
        params["hru_deplcrv"].values[hru] = value
        model, exc = attempt(lambda params=params: snow_model(params=params))
        if exc is None:
            got, exc = attempt(
                lambda model=model: record(model, OUTPUTS, days)
            )
        if exc is not None:
            no_error = False
            notes.append(f"`hru_deplcrv = {value}`: {describe(exc)}")
            continue
        sca = got["snowcov_area"][:, hru]
        notes.append(
            f"`hru_deplcrv[{hru}] = {value}` (5 curves; drb has "
            f"{int(pp['hru_deplcrv'].values[hru])}): no error; "
            f"`snowcov_area` on the HRU ranges {np.nanmin(sca):.4g} to "
            f"{np.nanmax(sca):.4g} (unedited 0 to "
            f"{bb['snowcov_area'][:days, hru].max():.4g}), differs from "
            f"the unedited run on "
            f"{int((sca != bb['snowcov_area'][:days, hru]).sum())} of "
            f"{days} days, nan on {int(np.isnan(sca).sum())}; "
            f"`snowmelt` differs on "
            f"{int((got['snowmelt'][:, hru] != bb['snowmelt'][:days, hru]).sum())}"
        )
    report("11.5, hru_deplcrv", no_error, " | ".join(notes))

    params = pp.isel(ndoy=slice(0, 365)).copy(deep=True)
    model, exc = attempt(lambda: snow_model(params=params))
    if exc is None:
        got, exc = attempt(lambda: record(model, OUTPUTS, n_days()))
    if exc is not None:
        report("11.5, 365 rows", False, describe(exc))
        return
    last = n_days() - 1
    times = parts()["inputs"]["potet"]["time"].values
    differ = [nn for nn in OUTPUTS if not same(got[nn][last], bb[nn][last])]
    before = all(same(got[nn][:last], bb[nn][:last]) for nn in OUTPUTS)
    report(
        "11.5, 365 rows",
        True,
        f"`soltab_horad_potsw` with 365 rows: the build and "
        f"{n_days()} steps give no error. Step {last} is "
        f"{times[last].astype('datetime64[D]')}, day of year 366; HRUs "
        f"with a pack that day: "
        f"{int((bb['pkwater_equiv'][last] > 0).sum())}. Variables that "
        f"differ from the unedited run on that day: {differ or 'none'}; "
        f"all earlier days equal: {before}. (`trd` from the row read "
        f"past the end is used only when `hru_ppt > 0` and `tstorm_mo "
        f"== 1`.)",
    )


def main() -> None:
    for probe in (
        probe_11_1,
        probe_11_2,
        probe_11_3,
        probe_11_4,
        probe_11_6,
        probe_11_7,
        probe_11_5,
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
