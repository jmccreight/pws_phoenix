"""Step 0b of FIX_PLAN.md: the confirmation runs of slice 12
(12_atmosphere.md). Each probe runs the case a finding describes and
prints what happened. Nothing is written to disk.

Run from the repository root, environment pwpx2:

    python review/001_2026-11-15_full_codebase/confirm_12_atmosphere.py

Data: the whole drb_2yr domain (765 HRUs, 731 days from 1979-01-01),
PRMSAtmosphere as a one-process Model fed the CBH files and the
generated solar tables as its regression test is, `dt = 1.0`. On drb
`transp_beg == 1`, `transp_end == 13`, `transp_tmax == 1.0`,
`temp_units == 0` on every HRU, so the probes edit copies.

Not probed here: pywatershed's side of 12.1 (read; only its day of
year is computed); the MPI side of 12.5 (3.7); 12.9 and 12.10
(reading); a one-row monthly parameter under the dim name `nmonth`
(12.7). The probes of 12.7 read memory outside an array and are run
last but one; 12.8 holds several GB for a few seconds and is last.
"""

import inspect
import os
import pathlib as pl
import sys
import time as time_mod
import tracemalloc
import warnings

import numpy as np
import xarray as xr
from pws_phoenix import units as units_mod
from pws_phoenix.atmosphere import prms_solar_geometry as solar
from pws_phoenix.atmosphere.prms_atmosphere import (
    PRMSAtmosphere,
    PRMSAtmosphereTranspFrost,
)
from pws_phoenix.discretization import Discretization
from pws_phoenix.model import Model

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = pl.Path(os.environ.get("PWS_TEST_DATA", ROOT / "test_data"))
DRB = DATA / "drb_2yr"
RESULTS: list[tuple[str, str]] = []
DT = np.float64(1.0)
KEY = "prms_atmosphere"

CBH = ("prcp", "tmax", "tmin")
OUTPUTS = (
    "tmaxf tminf tmaxc tminc tavgc prmx hru_ppt hru_rain hru_snow pptmix "
    "swrad orad_hru potet transp_on ccov_hru"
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


def same(left, right) -> bool:
    return bool(np.array_equal(left, right, equal_nan=True))


_PARTS: dict = {}


def read_partial_param(path: pl.Path, name: str) -> np.ndarray:
    lines = path.read_text().splitlines()
    ii = lines.index(name)
    ndims = int(lines[ii + 1])
    size = int(lines[ii + 2 + ndims])
    vals = lines[ii + 4 + ndims : ii + 4 + ndims + size]
    return np.array([float(vv) for vv in vals], dtype=np.float64)


def parts():
    if not _PARTS:
        _PARTS["inputs"] = {
            nn: xr.load_dataarray(DRB / f"{nn}.nc")
            .rename({"nhm_id": "nhru"})
            .astype(np.float64)
            for nn in CBH
        }
        params = xr.load_dataset(DRB / "parameters_PRMSAtmosphere.nc")
        soltabs = [
            xr.load_dataarray(DRB / "output" / f"{nn}.nc")
            .rename({"doy": "ndoy", "nhm_id": "nhru"})
            .to_dataset(name=nn)
            for nn in ("soltab_potsw", "soltab_horad_potsw")
        ]
        _PARTS["params"] = xr.merge([params, *soltabs])
        _PARTS["dis"] = xr.load_dataset(DRB / "parameters_dis_hru.nc")
    return _PARTS


def atm_model(control=None, params=None, dis=None, state=None, cls=None):
    pp = parts()
    cls = PRMSAtmosphere if cls is None else cls
    entry = {
        "class": cls,
        "discretization": "nhru",
        "parameters": (
            pp["params"].copy(deep=True) if params is None else params
        ),
        **{nn: pp["inputs"][nn].copy(deep=True) for nn in CBH},
    }
    nhru = pp["dis"].sizes["nhru"]
    for nn, vv in (state or {}).items():
        entry[nn] = xr.DataArray(
            np.broadcast_to(np.asarray(vv, dtype=float), (nhru,)).copy(),
            dims="nhru",
        )
    dis = pp["dis"].copy(deep=True) if dis is None else dis
    return Model(
        {KEY: entry},
        dict(control or {}),
        discretizations={"nhru": Discretization(["nhru"], parameters=dis)},
    )


def n_days() -> int:
    return int(parts()["inputs"]["prcp"].sizes["time"])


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
    if not _BASE:
        _BASE.update(record(atm_model(), OUTPUTS, n_days()))
    return _BASE


def declared_units(cls, name):
    """The units a class declares for a field, None when it has none."""
    for klass in cls.__mro__:
        meta = vars(klass).get(name)
        if meta is not None and hasattr(meta, "units"):
            return meta.units
    return None


def labelled(dataset, cls, relabel=None):
    """A deep copy with `attrs["units"]` from the class's declarations,
    then `relabel` (name: units) on top."""
    out = dataset.copy(deep=True)
    for nn in out.data_vars:
        uu = declared_units(cls, nn)
        if uu is not None:
            out[nn].attrs["units"] = uu
    for nn, uu in (relabel or {}).items():
        out[nn].attrs["units"] = uu
    return out


def units_control(mode):
    return {
        "units": mode,
        "units_patch": {nn: declared_units(PRMSAtmosphere, nn) for nn in CBH},
    }


# ----------------------------------------------------------------------
def probe_12_1():
    """The first-step block tests the day of the month."""
    sys.path.insert(0, str(ROOT.parent / "pywatershed"))
    doy_note = ""
    try:
        from pywatershed.utils.time_utils import datetime_doy

        doy_note = (
            " pywatershed's `datetime_doy` of 1979-04-05 is "
            f"{int(datetime_doy(np.datetime64('1979-04-05')))}, so its "
            "`start_day > 10` is true (its run was not made here)."
        )
    except Exception as exc:
        doy_note = f" pywatershed's `datetime_doy` not run: {describe(exc)}."

    notes = []
    late = {}
    for tmax_index in (1.0, 500.0):
        for start in ("1979-04-05", "1979-04-11"):
            params = parts()["params"].copy(deep=True)
            params["transp_beg"].values[:] = 4
            params["transp_end"].values[:] = 10
            params["transp_tmax"].values[:] = tmax_index
            model = atm_model(
                {
                    "start_time": np.datetime64(start),
                    "end_time": np.datetime64("1979-06-30"),
                },
                params=params,
            )
            refs = model.model_dict[KEY]._refs
            on0 = refs["transp_on"].copy()
            check0 = refs["transp_check"].copy()
            days = int(
                (np.datetime64("1979-06-30") - np.datetime64(start))
                / np.timedelta64(1, "D")
            )
            got = record(model, ["transp_on"], days + 1)
            off = got["transp_on"] == 0.0
            late[(tmax_index, start)] = int(off.sum())
            per_hru = off.sum(axis=0)
            notes.append(
                f"`transp_tmax = {tmax_index}`, start {start}: after the "
                f"build `transp_on` is {fmt(np.unique(on0))} and "
                f"`transp_check` {fmt(np.unique(check0))}; HRU-days with "
                f"`transp_on == 0` to 1979-06-30: {int(off.sum())} "
                f"({int(per_hru.min())} to {int(per_hru.max())} days per "
                f"HRU)"
            )
    report(
        "12.1",
        late[(500.0, "1979-04-05")] > 0 and late[(500.0, "1979-04-11")] == 0,
        "`transp_beg = 4`, `transp_end = 10` on every HRU. "
        + " | ".join(notes)
        + "."
        + doy_note,
    )


def probe_12_2():
    """Temperature differences declared degF."""
    pp = parts()
    declared = {
        nn: declared_units(PRMSAtmosphere, nn)
        for nn in ("tmax_cbh_adj", "tmin_cbh_adj", "tmax_allrain_offset")
    }
    in_vocab = "delta_degF" in units_mod.VOCABULARY

    def run(mode, label):
        params = labelled(
            pp["params"], PRMSAtmosphere, {"tmax_cbh_adj": label}
        )
        params["tmax_cbh_adj"].values[:] = 0.0
        dis = labelled(pp["dis"], PRMSAtmosphere)
        model = atm_model(units_control(mode), params=params, dis=dis)
        refs = model.model_dict[KEY]._refs
        held = refs["tmax_cbh_adj"].copy()
        got = record(model, ["tmaxf"], 1)
        return held, got["tmaxf"][0]

    plain, exc_plain = attempt(
        lambda: run("convert", declared["tmax_cbh_adj"])
    )
    conv, exc_conv = attempt(lambda: run("convert", "degC"))
    _, exc_delta = attempt(lambda: run("check", "delta_degF"))
    if conv is None or plain is None:
        report(
            "12.2",
            None,
            f"declared: {declared}. labelled as declared: "
            f"{describe(exc_plain)}; labelled `degC`: {describe(exc_conv)}",
        )
        return
    shift = conv[1] - plain[1]
    report(
        "12.2",
        bool(
            all(uu == "degF" for uu in declared.values())
            and not in_vocab
            and np.allclose(conv[0], 32.0, rtol=0.0, atol=1e-9)
            and np.allclose(shift, 32.0)
        ),
        f"declared units: {declared}. `'delta_degF' in "
        f"units.VOCABULARY`: {in_vocab}. `control['units'] = 'convert'`, "
        f"`tmax_cbh_adj` all 0 and labelled `degC`: no error; the "
        f"model's buffer holds {fmt(np.unique(conv[0]))}; `tmaxf` on "
        f"step 0 is {shift.min():.6f} to {shift.max():.6f} above the run "
        f"with the label `degF`. Labelled `delta_degF` with `'check'`: "
        f"{describe(exc_delta)}",
    )


def probe_12_3():
    """transp_tmax converted twice."""
    pp = parts()

    def run(mode, label):
        params = pp["params"].copy(deep=True)
        params["temp_units"].values[:] = 1
        params["transp_tmax"].values[:] = 10.0
        dis = pp["dis"]
        control = {}
        if mode is not None:
            params = labelled(params, PRMSAtmosphere, {"transp_tmax": label})
            dis = labelled(dis, PRMSAtmosphere)
            control = units_control(mode)
        model = atm_model(control, params=params, dis=dis)
        refs = model.model_dict[KEY]._refs
        return float(refs["transp_tmax"][0]), float(refs["transp_tmax_f"][0])

    off, exc_off = attempt(lambda: run(None, None))
    conv, exc_conv = attempt(lambda: run("convert", "degC"))
    wrong, exc_wrong = attempt(lambda: run("convert", "degF"))
    _, exc_check = attempt(lambda: run("check", "degC"))
    report(
        "12.3",
        bool(
            off is not None
            and conv is not None
            and off[1] == 50.0
            and np.isclose(conv[1], 122.0)
            and exc_check is not None
        ),
        f"`temp_units = 1`, `transp_tmax = 10.0` (degC; 50 degF). Units "
        f"mode off: (`transp_tmax`, `transp_tmax_f`) = "
        f"{off if off is not None else describe(exc_off)}. `'convert'`, "
        f"labelled `degC`: {conv if conv is not None else describe(exc_conv)}"
        f". `'convert'`, labelled `degF`: "
        f"{wrong if wrong is not None else describe(exc_wrong)}. "
        f"`'check'`, labelled `degC`: {describe(exc_check)}",
    )


def soltab_variant(copies: bool):
    """`compute_soltab` compiled from its source, with a count of the
    elements that take each of the two "second period" blocks, and
    with `t3 = t7.copy()` / `t2 = t6.copy()` when `copies`."""
    source = inspect.getsource(solar.compute_soltab)
    edits = [
        (
            "    if len(wh_t7_gt_t0[0]):\n",
            "    COUNTS['t7 > t0'] += len(wh_t7_gt_t0[0])\n"
            "    if len(wh_t7_gt_t0[0]):\n",
        ),
        (
            "    if len(wh_t6_lt_t1[0]):\n",
            "    COUNTS['t6 < t1'] += len(wh_t6_lt_t1[0])\n"
            "    if len(wh_t6_lt_t1[0]):\n",
        ),
        (
            "    wh_d1_lt_zero = np.where(d1 < 0.0)\n",
            "    wh_d1_lt_zero = np.where(d1 < 0.0)\n"
            "    COUNTS['d1 < 0'] += len(wh_d1_lt_zero[0])\n",
        ),
    ]
    if copies:
        edits += [
            ("    t3 = t7\n", "    t3 = t7.copy()\n"),
            ("    t2 = t6\n", "    t2 = t6.copy()\n"),
        ]
    for old, new in edits:
        if source.count(old) != 1:
            raise RuntimeError(f"source line not found once: {old!r}")
        source = source.replace(old, new)
    counts = {"t7 > t0": 0, "t6 < t1": 0, "d1 < 0": 0}
    namespace = dict(vars(solar))
    namespace["COUNTS"] = counts
    exec(compile(source, "<compute_soltab variant>", "exec"), namespace)
    return namespace["compute_soltab"], counts


def probe_12_4():
    """t3 = t7 and t2 = t6 are aliases; the two blocks cannot run."""
    dis = parts()["dis"]
    cases = {
        "drb, 765 HRUs": (
            dis["hru_slope"].values,
            dis["hru_aspect"].values,
            dis["hru_lat"].values,
        ),
        "one HRU at 60 N, slope 1.0, aspect 0": (
            np.array([1.0]),
            np.array([0.0]),
            np.array([60.0]),
        ),
        "one HRU at 49 N, slope 0.9, aspect 0": (
            np.array([0.9]),
            np.array([0.0]),
            np.array([49.0]),
        ),
    }
    notes = []
    alias_never = True
    steep_differs = False
    for label, (slopes, aspects, lats) in cases.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            as_is = solar.compute_soltab(
                slopes.copy(), aspects.copy(), lats.copy()
            )
            alias_fn, alias_counts = soltab_variant(False)
            alias = alias_fn(slopes.copy(), aspects.copy(), lats.copy())
            copy_fn, copy_counts = soltab_variant(True)
            copied = copy_fn(slopes.copy(), aspects.copy(), lats.copy())
        alias_never = alias_never and (
            alias_counts["t7 > t0"] == 0 and alias_counts["t6 < t1"] == 0
        )
        differ = int((copied[0] != alias[0]).sum())
        if label != "drb, 765 HRUs" and differ:
            steep_differs = True
        ratio = np.divide(
            copied[0],
            alias[0],
            out=np.ones_like(copied[0]),
            where=alias[0] != 0,
        )
        notes.append(
            f"{label}: the counted source equals the module's function: "
            f"{same(as_is[0], alias[0]) and same(as_is[1], alias[1])}; "
            f"as written, elements taking the blocks: {alias_counts}; "
            f"with copies: {copy_counts}; `solt` elements that differ "
            f"between the two: {differ} of {copied[0].size} (ratio "
            f"copies / as written {ratio.min():.4g} to {ratio.max():.4g}); "
            f"`sunh` elements that differ: "
            f"{int((copied[1] != alias[1]).sum())}"
        )
    report("12.4", alias_never and steep_differs, " | ".join(notes))


def probe_12_5():
    """The hemisphere guard asks for ANY northern HRU."""
    pp = parts()
    mixed = pp["dis"].copy(deep=True)
    mixed["hru_lat"].values[1:] = -mixed["hru_lat"].values[1:]
    zero = pp["dis"].copy(deep=True)
    zero["hru_lat"].values[:] = 0.0
    south = pp["dis"].copy(deep=True)
    south["hru_lat"].values[:] = -south["hru_lat"].values
    _, exc_mixed = attempt(lambda: atm_model(dis=mixed))
    _, exc_zero = attempt(lambda: atm_model(dis=zero))
    _, exc_south = attempt(lambda: atm_model(dis=south))
    report(
        "12.5",
        exc_mixed is None
        and isinstance(exc_zero, NotImplementedError)
        and isinstance(exc_south, NotImplementedError),
        f"HRU 0 at {float(pp['dis']['hru_lat'].values[0]):.2f} N and the "
        f"other 764 south of the equator: {describe(exc_mixed)}. Every "
        f"`hru_lat` 0.0: {describe(exc_zero)}. Every HRU south: "
        f"{describe(exc_south)}",
    )


def probe_12_6():
    """transp_on is restart state in the frost class, and is discarded."""
    pp = parts()
    frost = xr.Dataset(
        {
            nn: (
                ("nhru",),
                read_partial_param(DRB / "transp_frost.param", nn),
            )
            for nn in ("spring_frost", "fall_frost")
        }
    )
    params = xr.merge([pp["params"], frost])

    def run(state):
        model = atm_model(
            params=params.copy(deep=True),
            state=state,
            cls=PRMSAtmosphereTranspFrost,
        )
        refs = model.model_dict[KEY]._refs
        return refs["transp_on"].copy(), record(model, OUTPUTS, 30)

    plain = run(None)
    supplied = run({"transp_on": 1.0})
    equal = all(same(plain[1][nn], supplied[1][nn]) for nn in OUTPUTS)
    names = PRMSAtmosphereTranspFrost.get_restart_variables()
    report(
        "12.6",
        bool(
            "transp_on" in names
            and (supplied[0] == 1.0).all()
            and (supplied[1]["transp_on"][0] == 0.0).all()
            and equal
        ),
        f"`PRMSAtmosphereTranspFrost.get_restart_variables()` = {names}. "
        f"`transp_on = 1.0` supplied on 765 HRUs (start January 1, "
        f"`spring_frost` {frost['spring_frost'].values.min():.0f} to "
        f"{frost['spring_frost'].values.max():.0f}): accepted, the "
        f"buffer holds {fmt(np.unique(supplied[0]))} after the build "
        f"and {fmt(np.unique(supplied[1]['transp_on'][0]))} after step "
        f"0; {len(OUTPUTS)} variables over 30 steps equal the run "
        f"without it bit for bit: {equal}. "
        f"`PRMSAtmosphere.get_restart_variables()` = "
        f"{PRMSAtmosphere.get_restart_variables()}.",
    )


def probe_12_7():
    """Rows indexed by day of year and by month, sizes not checked."""
    bb = base()
    pp = parts()
    last = n_days() - 1
    times = pp["inputs"]["prcp"]["time"].values

    params = pp["params"].isel(ndoy=slice(0, 365)).copy(deep=True)
    model, exc = attempt(lambda: atm_model(params=params))
    got = None
    if exc is None:
        got, exc = attempt(lambda: record(model, OUTPUTS, n_days()))
    if got is None:
        report("12.7, 365 rows", False, describe(exc))
    else:
        differ = {
            nn: (
                f"{np.nanmin(got[nn][last]):.4g} to "
                f"{np.nanmax(got[nn][last]):.4g} (unedited "
                f"{bb[nn][last].min():.4g} to {bb[nn][last].max():.4g}), "
                f"nan on {int(np.isnan(got[nn][last]).sum())} HRUs"
            )
            for nn in OUTPUTS
            if not same(got[nn][last], bb[nn][last])
        }
        before = all(same(got[nn][:last], bb[nn][:last]) for nn in OUTPUTS)
        report(
            "12.7, 365 rows",
            bool(differ) and before,
            f"both solar tables with 365 rows: the build and "
            f"{n_days()} steps give no error. Step {last} is "
            f"{times[last].astype('datetime64[D]')}, day of year 366: "
            f"variables that differ from the unedited run on that day: "
            f"{differ or 'none'}; all earlier days equal: {before}.",
        )

    one_row = pp["params"].drop_vars("tmax_cbh_adj").copy(deep=True)
    one_row["tmax_cbh_adj"] = xr.DataArray(
        pp["params"]["tmax_cbh_adj"].values[:1].copy(),
        dims=("one_month", "nhru"),
    )
    model, exc = attempt(lambda: atm_model(params=one_row))
    got = None
    if exc is None:
        got, exc = attempt(lambda: record(model, ["tmaxf"], 60))
    if got is None:
        report("12.7, one monthly row", False, describe(exc))
        return
    january = same(got["tmaxf"][:31], bb["tmaxf"][:31])
    feb = got["tmaxf"][31:60] - bb["tmaxf"][31:60]
    adj_feb = pp["params"]["tmax_cbh_adj"].values[1]
    implied = feb + adj_feb[None, :]
    report(
        "12.7, one monthly row",
        bool(january and (feb != 0).any()),
        f"`tmax_cbh_adj` supplied as `(one_month, nhru)` with 1 row: no "
        f"error at the build or in 60 steps. `tmaxf` equals the "
        f"unedited run in January: {january}. In February the "
        f"adjustment the kernel read (row 1, past the end) is "
        f"{np.nanmin(implied):.4g} to {np.nanmax(implied):.4g} "
        f"(the file's February row: {adj_feb.min():.4g} to "
        f"{adj_feb.max():.4g}); HRU-days of February where `tmaxf` "
        f"differs: {int((feb != 0).sum())} of {feb.size}.",
    )


def probe_12_8():
    """Peak memory of compute_soltabs at 114,958 HRUs."""
    dis = parts()["dis"]
    nhru = 114_958
    reps = int(np.ceil(nhru / dis.sizes["nhru"]))
    big = xr.Dataset(
        {
            nn: ("nhru", np.tile(dis[nn].values, reps)[:nhru])
            for nn in ("hru_slope", "hru_aspect", "hru_lat")
        }
    )
    one = 366 * nhru * 8 / 1.0e9
    tracemalloc.start()
    started = time_mod.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tables = solar.compute_soltabs(big)
    seconds = time_mod.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    held = sum(tables[nn].nbytes for nn in tables.data_vars) / 1.0e9
    report(
        "12.8",
        None,
        f"`compute_soltabs` on {nhru} HRUs (drb's slope, aspect and "
        f"latitude repeated): {seconds:.1f} s; peak memory traced by "
        f"`tracemalloc` {peak / 1.0e9:.2f} GB = {peak / 1.0e9 / one:.1f} "
        f"arrays of `(366, nhru)` float64 ({one:.3f} GB each); the "
        f"result ({list(tables.data_vars)}) holds {held:.2f} GB.",
    )


def main() -> None:
    for probe in (
        probe_12_1,
        probe_12_2,
        probe_12_3,
        probe_12_4,
        probe_12_5,
        probe_12_6,
        probe_12_7,
        probe_12_8,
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
