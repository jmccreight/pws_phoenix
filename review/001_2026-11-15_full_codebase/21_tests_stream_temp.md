<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->
**Table of Contents**  *generated with [DocToc](https://github.com/thlorenz/doctoc)*

- [Slice 21: the stream-temperature tests](#slice-21-the-stream-temperature-tests)
  - [Findings](#findings)
    - [21.1 Every comparison keeps only the finite values of the port's output, for every variable; a nan or inf in the output is never a failure](#211-every-comparison-keeps-only-the-finite-values-of-the-ports-output-for-every-variable-a-nan-or-inf-in-the-output-is-never-a-failure)
    - [21.2 No segment-day of drb is without flow: the three no-flow exits, the no-flow test in the mixing, and every `seginc_swrad < -99` branch are compared with no answer](#212-no-segment-day-of-drb-is-without-flow-the-three-no-flow-exits-the-no-flow-test-in-the-mixing-and-every-seginc_swrad---99-branch-are-compared-with-no-answer)
    - [21.3 `test_tabulated_shade_is_exact` has the split shade functions on both sides, on four days of the year; the split and the rewritten `_rprnvg` are compared with nothing but PRMS at 5e-3, on the branches drb takes](#213-test_tabulated_shade_is_exact-has-the-split-shade-functions-on-both-sides-on-four-days-of-the-year-the-split-and-the-rewritten-_rprnvg-are-compared-with-nothing-but-prms-at-5e-3-on-the-branches-drb-takes)
    - [21.4 The full chain allows 0.5% of segment-days outside 5e-3 for all six variables, by any amount; three of the six measure exactly zero](#214-the-full-chain-allows-05%25-of-segment-days-outside-5e-3-for-all-six-variables-by-any-amount-three-of-the-six-measure-exactly-zero)
    - [21.5 The humidity leaf is given a `seg_humidity` built from the answers it is then compared with, at 5e-3](#215-the-humidity-leaf-is-given-a-seg_humidity-built-from-the-answers-it-is-then-compared-with-at-5e-3)
    - [21.6 Comparisons of only some steps, variables or classes](#216-comparisons-of-only-some-steps-variables-or-classes)
    - [21.7 In the two MPI files a raise on rank 0 while it writes the input file leaves ranks 1-3 in `comm.Barrier()`](#217-in-the-two-mpi-files-a-raise-on-rank-0-while-it-writes-the-input-file-leaves-ranks-1-3-in-commbarrier)
    - [21.8 Guards and branches with no test](#218-guards-and-branches-with-no-test)
    - [21.9 Comments and docstrings that do not match the code, conventions, side effects](#219-comments-and-docstrings-that-do-not-match-the-code-conventions-side-effects)
  - [Code findings of slice 13: why did no test catch this?](#code-findings-of-slice-13-why-did-no-test-catch-this)
  - [Questions handed to this slice](#questions-handed-to-this-slice)
  - [Checklist T, item by item](#checklist-t-item-by-item)
  - [Notes for later slices](#notes-for-later-slices)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->

# Slice 21: the stream-temperature tests

- pws_phoenix commit: 8fc5222 (branch `review_001`; read from
  `.git/HEAD` and `.git/refs/heads/review_001` as text). The commits
  since e33e217 are review commits, so the code lines of
  `coverage_serial.txt` still apply. The 9 files total 2,309 lines,
  as in the plan.
- pywatershed commit: ba3974b (`develop`), confirmed by reading
  `.git/HEAD` and `.git/refs/heads/develop` as text. Read for
  comparison: its stream-temperature autotest and the file lists of
  `test_data/drb_2yr/`.
- Paths (under `tests/`): `test_prms_stream_shade.py` (208),
  `test_prms_stream_temp.py` (179),
  `test_prms_stream_temp_aggregates.py` (282),
  `test_prms_stream_temp_chain.py` (300),
  `test_prms_stream_temp_const_shade.py` (161),
  `test_prms_stream_temp_full_chain.py` (344),
  `test_prms_stream_temp_full_chain_mpi.py` (382),
  `test_prms_stream_temp_mpi.py` (271),
  `test_prms_stream_temp_seg_humidity.py` (182)
- Checklist: T. Covers code slice 13. Reviewed 2026-11-20.
- Method: `/code-review high` on the 9 files (10 candidates: 9 kept,
  in 21.1, 21.4, 21.5, 21.7, 21.9; 1 refuted in part, below). Added
  by the read: 21.2, 21.3, 21.6, 21.8. Then every file of the slice,
  whole, against checklist T.
  - Refuted in part: "the test compares the aggregation kernel with
    a numpy copy of the cloud-cover formula; the shipped
    `PRMSAtmosphereBase._compute_ccov_hru` is never called"
    (`tests/test_prms_stream_temp_aggregates.py:257-267`). True of
    this file, but `tests/test_prms_atmosphere.py:147-174`
    (`test_ccov_hru_pin`) compares the shipped kernel with the same
    numpy formula on every step with `assert_array_equal`. So:
    shipped kernel == formula (exact), and formula through the
    weights == the in-loop block of the aggregation kernel (1e-12).
    What is left is in 21.8 (the clamps) and 21.9 item 9 (the formula
    is written out in two test files).
  - Outside the slice, through CodeGraph and direct reads:
    `pws_phoenix/hydrology/prms_stream_temp.py:100-141`, `:244-258`,
    `:296-359`, `:400-470`, `:516-577`, `:623-629`, `:748-872`,
    `:1165-1270`, `:1279-1391`, `:1394-1553`, `:1700-1829`,
    `:1895-2124`;
    `pws_phoenix/hydrology/prms_stream_shade.py:97-150` (headers),
    `:175-433`, `:437-509`, `:513-700`, `:757-878`;
    `pws_phoenix/process.py:321-323`;
    `pws_phoenix/prms_translate/assemble.py:71-88`;
    `pws_phoenix/atmosphere/prms_atmosphere.py:675-704`;
    `tests/test_units.py:132-155`;
    `tests/test_prms_atmosphere.py:147-174`;
    `tests/run_tests.sh:59-70`; `docs/PORTS.md:83-89`, `:351-399`.
  - pywatershed: `autotest/test_prms_stream_temp.py:21-36`,
    `:294-308`, `:417-424`; `autotest/utils_compare.py:43-51`; the
    function list of `pywatershed/hydrology/prms_stream_shade.py`;
    the file lists of `test_data/drb_2yr/` and of its
    `output_stream_temp*/` directories.
  - Before the review: `coverage_serial.txt:73`, `:90`, `:95`, `:96`;
    the findings file of slice 13, whole; 15.13, 16.12, 17.11
    item 5, 19.8, 19.9, 19.11; the notes for slice 21 at the end of
    the files of slices 13, 17, 19 and 20.
- Run: the seven serial files in env pwpx2, with
  `--error-for-skips`: 14 passed in 10.9 s. The full chain printed
  its outlier fractions (21.4). The two MPI files were not run. No
  test was changed to see whether it then fails, and no data value
  was read: a finding that depends on one says so and names the run
  that would settle it (the last section).
- Re-checked 2026-11-24 against 055b38c (step 0a of `FIX_PLAN.md`):
  each finding has an `At 055b38c:` line under its `Outcome:` line.
  Every other line number in this file is from before the merge
  (e33e217). Read-only git commands (`git diff`, `git log`,
  `git grep`) and direct reads. Nothing was run.
  - Seven of the 9 test files are unchanged. Two changed:
    `tests/test_prms_stream_shade.py` (2d58f37, ee1f3fe: one comment,
    and the two kernel calls of `test_tabulated_shade_is_exact` now
    list every argument where they had `*tables`, `*veg[3:]`,
    `*veg[:8]`, `*veg[8:]`; lines hold up to `:164`, old `:182` is
    `:186`, the file ends at `:235`, was `:208`) and
    `tests/test_prms_stream_temp_const_shade.py` (2d58f37: three
    docstring lines, `initialize` -> `init_from_params`, no shift).
  - `pws_phoenix/hydrology/prms_stream_temp.py` (2d58f37, 0a94062,
    02f71db): lines hold up to `:53`; old `:54` to old `:485` add 1;
    old `:514` to old `:1164` subtract 3 (`_gw_sum` / `_ss_sum` left
    `_update_running_avg_temp`). `initialize()` (old `:1165`) is
    `allocate()` `:1162`, `init_from_params()` `:1189` and
    `init_state(time)` `:1273`; the raise at old `:1182` is `:1196`;
    `calculate` old `:1279` is `:1299`; old `:1369` is `:1387`.
    PRMSStreamTemp's `initialize()` (old `:1435`) is `allocate()`
    `:1453` and `init_from_params()` `:1467`. From old `:1463` on
    add 22.
  - `pws_phoenix/hydrology/prms_stream_shade.py`: two docstring
    lines changed in place, so every line number holds, and so do
    the line numbers of `coverage_serial.txt:95`.
  - `docs/PORTS.md`: the table rows `:83` to `:89` hold; the section
    "The stream-temperature chain" is at `:361` (was `:351`), so old
    `:395-399` is `:405-409`. `pws_phoenix/prms_translate/assemble.py`:
    `class HumidityCarrier` is at `:83` (was `:71`).
    `prms_atmosphere.py`: `_compute_ccov_hru` is at `:682`, its
    upper clamp at `:708` (was `:703`). `tests/test_units.py:149`
    and `pws_phoenix/process.py:323` hold.
  - New since the merge, read by no slice:
    `tests/test_init_replay.py` has three tests that build from
    drb's `nhm_stream_temp.control` (`:716`, `:780`, `:828`). The
    first was read: it compares the state after a replay with the
    state after the build, and no temperature with an answer. Of
    the twenty new test files, a text search for `StreamTemp`,
    `stream_temp`, `seg_tave` and `seg_close` finds that file and
    `tests/test_translate_domain.py` alone (file names only, in the
    second).
  - Result: 9 findings still present as written (lines moved in
    21.2, 21.3, 21.5, 21.8; one item added to 21.9). None fixed,
    none changed in part.

On drb_2yr the six stream-temperature variables are compared with
PRMS's answers at every step and on every segment, at pywatershed's
own 5e-3, in four serial configurations and one MPI run; the ten
aggregates are compared at 1e-5 on every day, and the weights with
the kernels at 1e-12. The gaps are these. The comparison drops every
value of the port's output that is not finite, for every variable
(21.1). drb has no segment-day without flow, so the no-flow
sentinel and every `seginc_swrad < -99` branch reach no answer
(21.2). The test called an exact pin of the shade split has the
split on both sides, and drb takes one side of most shade branches
(21.3). The findings are ordered by consequence: 21.1-21.3, then
the loose criteria (21.4, 21.5), the partial comparisons (21.6), a
hang (21.7), untested guards (21.8) and the text (21.9).

## Findings

### 21.1 Every comparison keeps only the finite values of the port's output, for every variable; a nan or inf in the output is never a failure

- Where: `tests/test_prms_stream_temp.py:152-165`, `:172`;
  `tests/test_prms_stream_temp_chain.py:270-273`;
  `tests/test_prms_stream_temp_seg_humidity.py:172-175`;
  `tests/test_prms_stream_temp_mpi.py:257-260`;
  `tests/test_prms_stream_temp_full_chain.py:331-337`;
  `tests/test_prms_stream_temp_full_chain_mpi.py:364-370`;
  `tests/test_prms_stream_temp_const_shade.py:152-161`; pywatershed
  `autotest/test_prms_stream_temp.py:24`, `:417-424`,
  `autotest/utils_compare.py:43-51`
- Code, the port:

      for nn in ANSWER_NAMES:
          actual = output_ds[nn].values
          desired = answers[nn].values
          finite = np.isfinite(actual)
          if nn == "seg_tave_water":
              nan_cols = np.isnan(actual).all(axis=0)
              assert (np.isnan(actual) == nan_cols[None, :]).all()
          np.testing.assert_allclose(
              actual[finite], desired[finite], rtol=RTOL, atol=ATOL,

  pywatershed:

      var_sentinel_to_nan = {"seg_tave_water": -99.9}
      ...
      actual = np.where(actual <= sentinel, np.nan, actual)
      desired = np.where(desired <= sentinel, np.nan, desired)

- Consequence:
  - The mask is built from the port's output and is applied to all
    six variables (seven in the humidity file), not only to
    `seg_tave_water`. For the other variables nothing is asserted
    about where the output is nan. A change that makes `seg_tave_gw`
    nan on some segments, or `seg_tave_water` inf (a zero
    `seg_flow_width`, the question 7.9 left open), drops those
    points and passes.
  - For `seg_tave_water` the only assert is that the nan set is the
    same on every step. A column that is nan from the first step is
    accepted: the segment that 13.2 marks wrongly, a supplied
    `seg_tave_water` with nan (13.3), a nan input on step 1 that
    latches (13.3). An output that is nan everywhere passes the
    four files that use `assert_allclose` (two empty arrays compare
    equal).
    The two full-chain files fail in that case, by accident:
    `bad.mean()` of an empty array is nan and `nan <= 5e-3` is
    False.
  - The nan set is compared with the answers in one place:
    `test_never_flow_structure_unchanged`, on
    PRMSStreamTempConstantShade, against the columns of the answers
    that are constant and `<= -98.0`. `initialize()` is shared, so
    on drb that test also covers PRMSStreamTemp's nan set, but the
    six files that mask do not depend on it and do not say so.
  - pywatershed's own test is stricter: it turns values `<= -99.9`
    into nan on both sides for `seg_tave_water` only, and the
    positions must then agree; the other variables are compared
    with no mask.
  - `mask = desired <= -99.9` for `seg_tave_water` alone, an assert
    that the port's nan set equals that mask, and no mask for the
    other variables, gives pywatershed's standard.
- Source: /code-review, confirmed by reading; the pywatershed
  autotest read
- Outcome: open
- At 055b38c: still present at the same lines of all seven test
  files (six are unchanged;
  `tests/test_prms_stream_temp_const_shade.py:152-161` holds).
  "`initialize()` is shared" now reads: the base
  `init_from_params()` fills the mask `_never_has_flow`
  (`prms_stream_temp.py:1241-1265`) and the base `init_state()`
  writes nan from it (`:1283`). New since the merge: the mask is an
  attribute apart from the variable (02f71db), and a text search of
  `tests/` finds no test that reads `_never_has_flow`.

### 21.2 No segment-day of drb is without flow: the three no-flow exits, the no-flow test in the mixing, and every `seginc_swrad < -99` branch are compared with no answer

- Where: `coverage_serial.txt:96`;
  `pws_phoenix/hydrology/prms_stream_temp.py:761-764`, `:789-791`,
  `:797-799`, `:809-811`, `:459-460`, `:519-520`, `:628-629`,
  `:784-786`, `:1818-1819`;
  `tests/test_prms_stream_temp_full_chain.py:26-29`
- Code:

      if seg_outflow[jj] <= 0.0:
          seg_tave_water[jj] = NOFLOW_TEMP          # :790, never run
          continue
      ...
      if upstream_flow * CFS_TO_CMS <= NEARZERO and qlat <= NEARZERO:
          seg_tave_water[jj] = NOFLOW_TEMP          # :798, never run
          continue
      ...
      if np.isnan(t_in):
          seg_tave_water[jj] = NOFLOW_TEMP          # :810, never run
          continue

  and the test's docstring:

      Stream temperature is mostly damped against flow noise, but
      NOFLOW / mixed-inlet knife edges flip individual seg-days to
      sentinels, so the criterion is the stream-temp family
      tolerance (5e-3) with a small allowed outlier fraction

- Consequence:
  - `coverage_serial.txt:96` lists `790-791`, `798-799` and
    `810-811` as never executed by the serial sweep, the full chain
    included. So in every test, every segment that is not
    never-has-flow goes through `_equilb` and `_twavg` on every
    day, and the port never writes -98.9 to `seg_tave_water`.
  - It follows that `seg_tave_water[up_idx] > NOFLOW_TEMP` (`:763`)
    is never False for a segment that is not nan: an upstream
    segment that had no flow today, left out of the mixing below
    it, occurs in no test.
  - The docstring's reason for the outlier allowance does not hold
    on the port's side: no segment-day flips to a sentinel. The
    "mixed-inlet" part can hold (`:462` and `:464` are run). What
    the 0.16% of outliers are was not looked at.
  - Also never run: the `seginc_swrad < -99.0` skips in all three
    loop kernels (`:520`, `:629`, `:785-786`), the kernel line that
    writes the -99.9 marker (`:1819`), `seg_tave_gw = 0.0` for an
    empty silo (`:542`, `:570`), and `return np.nan` of
    `_compute_mixed_inlet_temp` (`:460`).
  - A dry reach is ordinary outside drb (ephemeral streams, and
    most of the western NHM). The answers that would test it need a
    domain with zero `seg_outflow` on some segment-days and a
    stream-temperature control. In the pywatershed clone's
    `test_data/`, drb_2yr is the only domain with a
    `*stream_temp*.control` file.
- Source: coverage; the read
- Outcome: open
- At 055b38c: still present at `prms_stream_temp.py:758-761` (the
  test `> NOFLOW_TEMP` at `:760`), `:786-788`, `:794-796`,
  `:806-808` (the three no-flow exits; the writes at `:787`, `:795`,
  `:807`), `:460-461`, `:516-517`, `:625-626`, `:781-783`,
  `:1840-1841`; `seg_tave_gw[jj] = 0.0` at `:539`,
  `seg_tave_ss[jj] = 0.0` at `:567`.
  `tests/test_prms_stream_temp_full_chain.py:26-29` holds. The
  kernels' text did not change (only two unused arguments left
  `_update_running_avg_temp`), and every test of the slice is still
  drb_2yr, so "never executed" rests on `coverage_serial.txt` as it
  was; the new coverage report of step 0b would confirm it.
- 2026-11-27, by the coverage run of step 0b
  (`coverage_serial_055b38c.txt`): confirmed. Every line named is
  still missed: `prms_stream_temp.py:787-788`, `:795-796`,
  `:807-808` (the three no-flow exits), `:461`, `:517`, `:626`,
  `:782-783`, `:1841`, `:539`, `:567`. The twenty test files that
  are new since the review run none of them.

### 21.3 `test_tabulated_shade_is_exact` has the split shade functions on both sides, on four days of the year; the split and the rewritten `_rprnvg` are compared with nothing but PRMS at 5e-3, on the branches drb takes

- Where: `tests/test_prms_stream_shade.py:3`, `:18-22`, `:134-138`,
  `:182`, `:186-208`;
  `pws_phoenix/hydrology/prms_stream_shade.py:150`, `:485-509`,
  `:757-765`; `pws_phoenix/hydrology/prms_stream_temp.py:902`,
  `:943`, `:1449-1491`; `coverage_serial.txt:95`;
  `docs/PORTS.md:83`
- Code, the test:

      test_tabulated_shade_is_exact pins the Oct 2026 split of shday
      ... must equal _shday_vectorized bit for bit, since the two
      run the same operations in the same order.
      ...
      for tt, doy in ((0, 274), (91, 1), (182, 92), (273, 183)):

  the package:

      def _shday(...):
          hrsr, hrrh, hrss, sti, totsh = _shday_statics(
              seg_lat, declination, azrh, alte, altw, maxiter_sntemp
          )
          return _shday_from_statics(hrsr, hrrh, hrss, sti, totsh, ...

- Consequence:
  - `_shday_vectorized` calls `_shday` (`:150`), and `_shday` is now
    the two halves of the split called one after the other. The
    tabulated path (`_shade_statics_table`, `_shade_all`) calls the
    same two functions. Both sides of `assert_array_equal` run the
    same code, so the test checks the storage and the lookup by
    `(doy - 1, segment)`, and cannot see an error in the split or
    in `_rprnvg`. The unsplit `_shday` no longer exists in the
    package; the docstrings still call `_shday_vectorized`
    "verbatim-extracted" (`:3`) and "the verbatim composition"
    (`:135`).
  - It checks 4 of the 366 table rows. All 366 are cheap:
    `test_shday_all_days_all_segments` runs the shade for 731 days
    in 7.6 s with numba off (`coverage_serial.txt:53`).
  - It calls the two kernels by hand with its own argument order
    (`*tables`, `*veg[3:]`). `PRMSStreamTemp.initialize()` and
    `_compute_shade` pass 11 and 23 positional arguments
    (`prms_stream_temp.py:1449-1491`); that wiring is compared only
    at 5e-3 through the Model.
  - So the two Oct 2026 changes (the split, and the rewritten
    `_rprnvg` whose docstring says "agree to rounding", 13.7) rest
    on `test_shday_all_days_all_segments` and the Model runs: PRMS
    at `rtol = atol = 5e-3`, with an observed maximum of 2.4e-3
    that no test asserts. An error of 2e-3 in shade passes.
  - On drb those comparisons take one side of most branches.
    `coverage_serial.txt:95`, never executed:
    - reach azimuth at or below zero: `218`, `224`, `249`, `253`,
      `265`, `277-278`;
    - level banks, the branch the split had to restate: `268-271`,
      and `281`, `314`;
    - the reach hour angle clipped to sunrise: `340`;
    - every clamp of `sti` and `svi`: `423`, `425`, `427`, `429`;
    - in the rewritten `_rprnvg`: all six guards (`790`, `793`,
      `795`, `841`, `844`, `846`), three of four clamps of `temp`
      (`802`, `851`, `853`), the sign change in the west-bank loop
      (`862`; the east-bank one at `811` is run), and the case with
      no east-bank interval (`777->827`);
    - in `_solalt` and `_snr_sst`: `533-536`, `624`, `626`, `630`,
      `645`, `682`, `684`, `693`.
  - pywatershed's `_shday` and `_rprnvg` are module-level functions
    (`pywatershed/hydrology/prms_stream_shade.py:484`, `:952`). A
    parity test on made-up inputs that reach these branches (as
    `tests/test_starfit_daily_parity.py` does for its node) would
    pin the split exactly and the rewrite to rounding.
- Source: the read; coverage
- Outcome: open
- At 055b38c: still present at `tests/test_prms_stream_shade.py:3`,
  `:18-22`, `:134-138` (hold), `:186` (the four days, was `:182`),
  `:189-235` (was `:186-208`); `prms_stream_shade.py:150`,
  `:485-509`, `:757-765` (hold); `prms_stream_temp.py:899`, `:940`,
  and the two calls with 11 and 23 positional arguments at
  `:1471-1483` (now in `init_from_params()`) and `:1489-1513`;
  `docs/PORTS.md:83` holds. The test changed in form only
  (ee1f3fe): it names `hrsr, hrrh, hrss, sti, totsh` and lists
  every argument of `_shade_all` and `_shday_vectorized`, where it
  had `*tables`, `*veg[3:]`, `*veg[:8]`, `*veg[8:]`. Both sides
  still run `_shday_statics` and `_shday_from_statics`, on the same
  four days, and the calls are still written by hand in the test.
  The line numbers of `coverage_serial.txt:95` hold.
- 2026-11-27, by the coverage run of step 0b: confirmed. The row
  of `prms_stream_shade.py` in `coverage_serial_055b38c.txt` is the
  same as in `coverage_serial.txt:95`, number for number (46
  statements missed, 81%). The row also holds lines the list above
  does not name: `:193`, `:390` (`coso == 0.0`, a latitude of 90
  degrees), `:210`, `:212`, `:258`, `:260` (the clamps of `temp` to
  1.0 and -1.0), `:242` (`total_shade < 0.0`), and the branches
  `547->570`, `622->681`.

### 21.4 The full chain allows 0.5% of segment-days outside 5e-3 for all six variables, by any amount; three of the six measure exactly zero

- Where: `tests/test_prms_stream_temp_full_chain.py:74-82`,
  `:335-344`; `tests/test_prms_stream_temp_full_chain_mpi.py:70-71`,
  `:368-375`; `docs/PORTS.md:89`, `:395-399`
- Code:

      # ... Measured (Jul 2026, first run): seg_tave_water
      # 0.16%, seg_tave_upstream 0.14%, seg_tave_lat 0.025%,
      # seg_tave_gw / seg_tave_ss / seg_shade 0.0 ...
      # Threshold = ~3x the worst measured.
      MAX_OUTLIER_FRAC = 5.0e-3
      ...
      for nn, frac in fractions.items():
          assert frac <= MAX_OUTLIER_FRAC, (

- Consequence:
  - This session's run printed 0.158%, 0.142%, 0.025%, 0.0, 0.0,
    0.0: the comment still holds.
  - `seg_tave_gw`, `seg_tave_ss` and `seg_shade` measure zero, and
    may put 0.5% of segment-days (about 1,667 of 731 x 456 =
    333,336) outside the tolerance. `seg_tave_lat` has 20 times its measured fraction.
    A fault in the silos or in the live aggregation Maps that
    touches a few segments passes, serial and MPI.
  - An outlier has no bound: a segment-day that is 50 degC off
    counts the same as one that is 6e-3 off.
  - The fraction is taken over the port's finite values (21.1).
  - The MPI file does not print the fractions, so a drift there is
    seen only when it crosses 0.5%.
  - A dict of allowances per variable (zero for the three, about
    twice the measured value for the others) and a second, loose
    tolerance that every finite point must meet would close this.
- Source: /code-review, with this session's run
- Outcome: open
- At 055b38c: still present at the same lines of both test files
  (unchanged); `docs/PORTS.md:89` holds, old `:395-399` is
  `:405-409`.

### 21.5 The humidity leaf is given a `seg_humidity` built from the answers it is then compared with, at 5e-3

- Where: `tests/test_prms_stream_temp_seg_humidity.py:11-13`,
  `:101-113`, `:176-182`;
  `pws_phoenix/hydrology/prms_stream_temp.py:1552`;
  `docs/PORTS.md:86`; `test_data/drb_2yr/` (file list)
- Code:

      # ... reconstruct the monthly parameter EXACTLY
      # from the seg_humid answers (constant within each month)
      seg_humid_ans = xr.load_dataarray(gen_dir / "seg_humid.nc")
      months = seg_humid_ans["time"].dt.month.values
      for mm in range(1, 13):
          seg_humidity[mm - 1, :] = seg_humid_ans.values[
              np.where(months == mm)[0][0], :
          ]

      refs["seg_humid"][:] = refs["seg_humidity"][time.month - 1, :]

- Consequence:
  - The parameter is the answer on the first day of each month. The
    comparison of `seg_humid` then tests one thing: that the leaf
    picks the row of the current month, on the 719 other days. It
    does so at `rtol = atol = 5e-3`, about 0.008 on a humidity of
    0.6, where the docstring says "exact modulo storage".
  - In the "scalar" configuration the value is uniform, so a wrong
    month or a wrong segment cannot show. In the "matrix"
    configuration a wrong month shows only where two months differ
    by more than 0.008 on some segment; whether they do was not
    read.
  - The reason for the reconstruction is that
    `parameters_PRMSStreamTemp.nc` holds a uniform `seg_humidity`
    (`docs/PORTS.md:86`). The domain directory now also holds
    `parameters_PRMSStreamTempSegHumidMatrix.nc` and
    `myparam_seg_humid_matrix.param`. If the first carries the
    matrix, the test can take the parameter from a source other
    than its own answers. Its contents were not read.
  - Comparing `seg_humid` at 1e-6, and asserting in the fixture
    that the matrix differs between adjacent months, makes the
    lookup test able to fail.
- Source: /code-review, extended by the file list
- Outcome: open
- At 055b38c: still present at the same lines of
  `tests/test_prms_stream_temp_seg_humidity.py` (unchanged); the
  lookup is at `prms_stream_temp.py:1574`; `docs/PORTS.md:86`
  holds.

### 21.6 Comparisons of only some steps, variables or classes

- Where: `tests/test_prms_stream_temp_chain.py:59`, `:286-300`;
  `tests/test_prms_stream_temp_mpi.py:63`;
  `tests/test_prms_stream_temp_full_chain_mpi.py:61`, `:324`,
  `:339-351`, `:378-382`;
  `tests/test_prms_stream_temp_const_shade.py:49`;
  `tests/test_prms_stream_temp.py:167-179`
- Code:

      def test_final_step_aggregates(self, model_run, answers):
          """The mapped aggregates are segment-grid INPUTS (Map target
          buffers; not Output-writable) -- checked at the final step
          ...
          seg_ds = model_run["model"].discretizations["nsegment"].dataset
          for nn in AGG_NAMES:
              np.testing.assert_allclose(
                  seg_ds[nn].values, answers[nn].values[-1, :],

- Consequence:
  - The ten aggregates that the live Maps deliver are compared on
    one day of 731, 1980-12-31, in the Maps chain, and on no day in
    the full chain (serial or MPI). The every-day comparison in
    `tests/test_prms_stream_temp_aggregates.py` runs the kernels on
    HRU inputs from the answers, not the Maps on live atmosphere
    output. Whether `seg_melt` and `seg_rain` are nonzero on that
    one day was not read; where they are zero the comparison is
    zero against zero.
  - Hydraulic geometry is compared on `seg_flow_width` and
    `seg_res_time` in the Maps chain and under MPI; the answers
    hold `seg_flow_area`, `seg_flow_depth` and `seg_flow_velocity`
    too (19.8).
  - Full chain under MPI: `gwres_flow` is streamed to the NetCDF
    file (`STREAMED_NAME`) and never read back; `mpi_run` does not
    return the file's path. The replication test compares three of
    the six variables, at the last step.
  - PRMSStreamTempConstantShade: `seg_shade` is compared exactly
    with the parameters, and `seg_tave_water` only for where it is
    nan. No temperature of this class is compared with anything
    (`docs/PORTS.md:85` says so: "behavioral pin only").
  - `test_final_state` (`tests/test_prms_stream_temp.py:167-179`)
    compares three variables in memory with the last answer row,
    which the every-step test above it has just compared from the
    file; it adds only that the in-memory state after the run
    matches that row, through the same mask (21.1).
  - Answer files in `output_stream_temp/` that no test reads and
    the port does not declare: `seg_tave_sroff.nc` (the `troff` of
    `_lat_inflow`, `prms_stream_temp.py:423-429`) and
    `seg_daylight.nc` (commented out at
    `prms_stream_shade.py:346`). Each would compare an intermediate
    value that is now seen only through the temperatures.
  - No MPI test for PRMSStreamTempSegHumidity,
    PRMSStreamTempConstantShade or the Maps chain. The segment grid
    is replicated, so their code is the serial code; a
    `("nmonth", "nsegment")` parameter on a replicated grid is
    exercised by `lat_temp_adj` in both MPI files.
- Source: checklist T (only some variables, steps or elements)
- Outcome: open
- At 055b38c: still present at the same lines of the five test
  files (`tests/test_prms_stream_temp_const_shade.py:49` holds; the
  other four are unchanged). `docs/PORTS.md:85` holds; `troff` is
  at `prms_stream_temp.py:424-430`; `prms_stream_shade.py:346`
  holds. New since the merge: `test_drb_stream_temp_kit_replays`
  (`tests/test_init_replay.py:716`) runs the full chain built from
  `nhm_stream_temp.control`, and compares the state after a replay
  with the state after the build: no aggregate and no temperature
  is compared with an answer there. None of the new `*_mpi.py`
  files names a stream-temperature class (text search).

### 21.7 In the two MPI files a raise on rank 0 while it writes the input file leaves ranks 1-3 in `comm.Barrier()`

- Where: `tests/test_prms_stream_temp_mpi.py:114-138`;
  `tests/test_prms_stream_temp_full_chain_mpi.py:140-185`, `:205-249`
- Code:

      if comm.rank == 0:
          ...
          combined = xr.merge([...], compat="no_conflicts")
          ...
          combined.to_netcdf(paths["input_file"])
      comm.Barrier()

- Consequence: 19.9 and 20.11, in two more files; `mpirun -n 4
  pytest` hangs with no report (15.13). In the full-chain file the
  rank-0 block also runs `compute_soltabs`. Its `mpi_run` fixture
  then reads five files and derives the weights on every rank
  before `ModelMPI(...)`: a raise there on one rank alone leaves the
  others at the first collective call of the build.
- Source: /code-review (as 19.9)
- Outcome: open
- At 055b38c: still present at the same lines (both files are
  unchanged).

### 21.8 Guards and branches with no test

- Where: `coverage_serial.txt:73`, `:96`;
  `pws_phoenix/hydrology/prms_stream_temp.py:1182`, `:1369`,
  `:1937`, `:1943-1953`, `:2103`, `:1731-1735`, `:1794-1819`
- Code:

      prms_stream_temp.py  89%  123->141, 254, 318-322, 340, 343, 353,
        418, 420, 460, 520, 542, 570, 629, 785-786, 790-791, 798-799,
        810-811, 837-844, 1182, 1232->1248, 1369, 1733, 1735,
        1759->1790, 1774, 1794->1818, 1802, 1807->1794, 1819,
        1937-1953, 2103

- Consequence:
  - Guards no test shows raising: `seg_length` too small (`:1182`);
    `_compute_shade` on the abstract base (`:1369`); the automatic
    `seg_close` with no earlier segment in the order (`:1937`); an
    explicit `seg_close` of 0 on a segment without HRUs (`:1952`);
    the `NotImplementedError` of `derive_aggregation_weights` for
    the -99.9 marker (`:2103`). The docstring of
    `test_weights_reproduce_kernels` says it "pins that drb has no
    -99.9 marker segments (derive raises otherwise)": it shows that
    drb does not raise, not that the guard works.
  - The explicit `seg_close` branch (`:1943-1953`) runs in no test,
    which is why 13.1 was not caught.
  - The `seginc_swrad` search for a segment without HRUs: the
    downstream search is entered and always succeeds at the first
    hop (`1802`, `1807->1794`, `1794->1818` never); the marker line
    (`1819`) is never reached (21.2).
  - The cloud-cover clamps of the aggregation kernel (`:1733`,
    `:1735`) are never taken on drb, and the upper clamp of the
    relocated kernel (`prms_atmosphere.py:703`,
    `coverage_serial.txt:73`) is never taken either. The 1e-12
    equality of the relocated `ccov_hru` with the in-loop block
    (`tests/test_prms_stream_temp_aggregates.py:257-282`) is
    therefore an equality of unclamped values.
  - Lines no input can reach, which a kernel units test will need
    marked: `318-322` (13.6), `340`, `343`. Not reached on drb:
    `418`, `420` (the clamps of `melt_wt`), `353`, `254`,
    `123->141` (`_teak1` never uses all its iterations).
  - No test in the slice has: a domain other than drb_2yr; an
    explicit `seg_close` (13.1); a segment without HRUs at a
    confluence of a headwater without HRUs and a tributary with
    HRUs (13.2; not determined for drb); a supplied
    `seg_tave_water` (13.3); `gw_tau` or `ss_tau` of 0 or above 366
    (13.4); a latitude above 66.5 degrees (13.6); a segment-day
    without flow (21.2); a stream-temperature process on the
    distributed grid (13.10; there is no guard to test).
- Source: coverage; checklist T (a guard with no test)
- Outcome: open
- At 055b38c: still present. The guards: `seg_length` too small at
  `prms_stream_temp.py:1196` (now in `init_from_params()`);
  `_compute_shade` on the base at `:1387`; the automatic
  `seg_close` at `:1959`; the explicit `seg_close` branch at
  `:1965-1975` (its raise at `:1974`); `derive_aggregation_weights`
  at `:2125`. The `seginc_swrad` search is at `:1816-1841` (old
  `1802`, `1807->1794`, `1794->1818`, `1819` are `1824`,
  `1829->1816`, `1816->1840`, `1841`); the cloud-cover clamps at
  `:1755`, `:1757`, and `prms_atmosphere.py:708`. Old `318-322`,
  `340`, `343`, `418`, `420`, `353`, `254`, `123->141` are
  `319-323`, `341`, `344`, `419`, `421`, `354`, `255`, `124->142`.
  The coverage line quoted above is of the code before the merge.
  A text search of `tests/` for `seg_close` in the twenty new test
  files, and for "too small" in all of `tests/`, finds no test of
  a raise. The last item holds: no new test has a domain other
  than drb_2yr for stream temperature.
- 2026-11-27, by the coverage run of step 0b: confirmed. The row
  of `prms_stream_temp.py` in `coverage_serial_055b38c.txt` is the
  row quoted above with every number moved as the re-check worked
  out (49 statements missed, now 90% of 636), and
  `prms_atmosphere.py:708` is missed. There is no units test of
  these kernels, so `coverage_run1_055b38c.txt` has the same two
  rows. In the row and not discussed above: `:834-841`, the block
  under `if track_energy_fluxes:`, is run by no test; `1248->1264`
  and `1781->1812`, `:1796` (two searches that never end by their
  limit or at segment 0).

### 21.9 Comments and docstrings that do not match the code, conventions, side effects

- Where and code, item by item:
  1. `tests/test_prms_stream_temp_aggregates.py:24-29`: "If that
     segment's copied met values mismatch under our dis ordering, it
     is excluded with a documented mask (checked and reported by the
     test)." There is no mask and no report;
     `test_segment_aggregates_all_days` compares every segment.
  2. `tests/test_prms_stream_temp_full_chain.py:62`:
     `GEN_DIR = DOMAIN_DIR / "output"  # the chain answers
     (skip-check only)` is used nowhere, the skip check included.
  3. `tests/test_prms_stream_temp_full_chain.py:26-29`: the outlier
     allowance is explained by flips to sentinels that the port
     never produces (21.2).
  4. `tests/test_prms_stream_temp_mpi.py:9-13`: "the first live
     pairing of those two processes (the serial test feeds width
     from disk)" and "the hru->segment aggregation is the pending
     chain-stage design". The Maps chain pairs them serially, and
     the full-chain MPI file runs the aggregation.
     `tests/test_prms_stream_temp.py:5-7` has the same "the
     aggregation itself is the chain stage".
  5. `tests/test_prms_stream_temp_full_chain_mpi.py:61`:
     `# the one to_netcdf var (mpixarray limit)`; 19.11 item 6.
     `:237-241` builds a second `Discretization` to read
     `segment_order`, which `discretizations["nsegment"]` at
     `:221-227` already holds (the serial file reuses it).
  6. `tests/test_prms_stream_temp_seg_humidity.py:12-13`:
     "including seg_humid itself (exact modulo storage)", compared
     at 5e-3 (21.5).
  7. `tests/test_prms_stream_shade.py:3`, `:135`: "verbatim" for a
     `_shday_vectorized` that now calls the split functions (21.3).
     `:12-13`: "Observed here: max |diff| ~2.4e-3, ~93% of points
     within 1e-5" is asserted by nothing and was not measured again
     after the Oct 2026 rewrite of `_rprnvg`.
  8. `dt` is 1.0 where `CLAUDE.md` says "`dt` is SECONDS (86400.0)
     for real models": `tests/test_prms_stream_temp.py:134`,
     `tests/test_prms_stream_temp_chain.py:256`,
     `tests/test_prms_stream_temp_const_shade.py:122`,
     `tests/test_prms_stream_temp_seg_humidity.py:158`,
     `tests/test_prms_stream_temp_mpi.py:228`. The two full-chain
     files pass 86400.0. No `calculate()` of these models reads `dt`
     (as 19.11 item 1).
  9. The cloud-cover formula is written out in numpy in
     `tests/test_prms_stream_temp_aggregates.py:262-267` and in
     `tests/test_prms_atmosphere.py:169-174`. The equivalence
     "shipped kernel == in-loop block" holds through both copies
     being the same text.
  10. Float fields without units: `_carrier_meta`
      (`tests/test_prms_stream_temp_chain.py:104-110`, five fields)
      and `HumidityCarrier.humidity_hru`
      (`tests/test_prms_stream_temp_full_chain.py:124-129`,
      `tests/test_prms_stream_temp_full_chain_mpi.py:112-117`).
      `CLAUDE.md`: "Every float `DataArrayMeta` declares `units=`";
      "A `_meta` helper takes `units` as a REQUIRED argument."
      `tests/test_units.py:149` skips classes outside the package.
  11. `class HumidityCarrier(Process)` in the two full-chain files
      makes four definitions of the name in the package and its
      tests (`pws_phoenix/prms_translate/assemble.py:71`, with
      `units="percent"`; `tests/test_restart_processes.py:282`;
      16.12, 17.11 item 5). Each replaces the package class in
      `Process._registry` for the session. Importing the package
      class removes both.
  12. "skips with a clear reason if absent" in three docstrings
      (`tests/test_prms_stream_temp.py:18-19`,
      `tests/test_prms_stream_shade.py:24-25`,
      `tests/test_prms_stream_temp_seg_humidity.py:15-16`), a
      `skipif` mark in all nine files, and a `pytest.skip` per
      parametrization in
      `tests/test_prms_stream_temp_seg_humidity.py:84-88`:
      `tests/run_tests.sh` turns a skip into an error.
  13. `tests/test_prms_stream_temp_full_chain_mpi.py:360`:
      `xr.open_zarr(...)` is not closed before the fixture removes
      the directory; the other files use `xr.load_dataset(...,
      engine="zarr")`. `CLAUDE.md`: "Tests load and close".
- Consequence: a reader is misled about what is compared (items 1,
  3, 6, 7) and about what exists (2, 4, 5). Items 10 and 11 are
  breaks of written rules that the units test cannot see.
- Source: /code-review (items 1, 2, 5, 8, 10, 11); the read (the
  rest)
- Outcome: open
- At 055b38c: still present, all 13 items, at the same lines of the
  test files (items 7 and 12: `tests/test_prms_stream_shade.py:3`,
  `:12-13`, `:24-25`, `:135` hold). Outside the slice: item 10,
  `tests/test_units.py:149` holds; item 11,
  `pws_phoenix/prms_translate/assemble.py:83` (was `:71`), and the
  name still has four definitions. Item 5: the mpixarray fix for
  more than one streamed output is upstream, so "(mpixarray limit)"
  at `tests/test_prms_stream_temp_full_chain_mpi.py:61` is now
  wrong (as 19.11 item 6). Item 12: the serial suite now runs on
  pytest-xdist; whether `--error-for-skips` acts in a worker is a
  run of step 0b (15.12). New since the merge, one more of the
  same kind: `tests/test_prms_stream_temp_const_shade.py:13-14`
  says `_seg_svi` "stays at its init_from_params() zeros"; the
  zeros are written by `allocate()`
  (`prms_stream_temp.py:1186`), and the class docstring says so
  (`:1521-1522`).

## Code findings of slice 13: why did no test catch this?

"No test" means no test in the 9 files, by reading.

- 13.1: drb's `seg_close` is automatic (`seg_close[0] == -1`); the
  explicit branch runs in no test (21.8). A parity test with
  pywatershed could not show it: pywatershed has the same lines.
- 13.2: the port's nan set equals the answers' constant sentinel
  columns on drb (`test_never_flow_structure_unchanged`, which
  passed in this session). So on drb the walk agrees with PRMS.
  Whether drb has the confluence of 13.2 was not determined; if it
  has, PRMS marks it the same way.
- 13.3: no test supplies `seg_tave_water`. A nan that appears after
  the first step is caught (the nan set must be the same on every
  step); one present from the first step is masked (21.1). No test
  feeds a nan or a -99.9 input.
- 13.4: `gw_tau` and `ss_tau` of drb were not read; no test sets
  them.
- 13.5: restart is slice 17 (17.1 for the silos).
- 13.6: item 1 cannot run; items 2 and 3 need an explicit
  `seg_close` or segment 0 as a tributary; item 4 needs a latitude
  drb does not have.
- 13.7: the rewritten `_rprnvg` is on both sides of the exact test
  and is otherwise compared at 5e-3 (21.3).
- 13.8, 13.9: scale. Every test is drb (765 HRUs, 456 segments).
- 13.10: no guard exists, and no test puts the process on the
  distributed grid.
- 13.11-13.13: speed, text and cleanup.

## Questions handed to this slice

- Slice 13 note, the list from `coverage_serial.txt:95-96`: 21.2
  (the no-flow exits and the `seginc_swrad` branches), 21.3 (the
  shade module), 21.8 (the raises and the explicit `seg_close`).
  "The constant-shade leaf has no parity test": confirmed, and no
  temperature of that class is compared at all (21.6).
- Slice 17 note (are `seg_tave_gw` / `seg_tave_ss` compared on the
  first `tau` days, when the silos are part full?): yes. Six files
  compare both from the first step of a cold start, at 5e-3 on
  every segment; the full chain measures zero outliers for both.
  The values of `gw_tau` and `ss_tau` were not read, so how many
  days that is on drb is not known.
- Slice 19 note (hydraulic geometry under MPI on two of five
  variables): confirmed, and the serial Maps chain compares the
  same two (21.6).

## Checklist T, item by item

- A raise or a branch that no test reaches: 21.2, 21.3, 21.8.
- A test that cannot fail: `test_tabulated_shade_is_exact` for the
  split (21.3; it can fail for the table lookup); the `seg_humid`
  comparison of the "scalar" configuration (21.5); every comparison
  for a value the mask drops (21.1). Expected values from the code
  under test: 21.3, 21.5. The constant-shade expectations are
  written independently in the test.
- A tolerance looser than the standard in `docs/PORTS.md`: none.
  5e-3 is pywatershed's own for the family
  (`autotest/test_prms_stream_temp.py:36`); its comment says every
  variable but `seg_tave_water` matches better than 1e-3, and the
  port uses 5e-3 for all six, as pywatershed does. Aggregates 1e-5,
  weights 1e-12, hydraulic geometry 1e-5, `gwres_flow` under MPI
  1e-13, as in `docs/PORTS.md:82-89`. The outlier allowance of the
  full chain is in `docs/PORTS.md:89`; 21.4 is about its shape.
- A comparison where nan on both sides passes: 21.1 goes further
  (nan on the port's side alone passes). `assert_allclose` in the
  shade and aggregates files, and both `assert_array_equal` of
  `test_tabulated_shade_is_exact`, treat nan on both sides as
  equal; in the last, both sides share the code that would produce
  it (21.3, 13.6 item 4). `test_replication_bit_identical` passes
  `equal_nan=True` on purpose.
- A comparison of only some output variables, time steps or
  elements: 21.6; 21.3 (4 of 366 days).
- A serial test with no MPI counterpart where the MPI code differs:
  none found (21.6, last item).
- A guard with no test showing that it raises: 21.8.

## Notes for later slices

- Slice 22: the package's `HumidityCarrier` and
  `derive_aggregation_weights` are run by the translation tests
  (`pws_phoenix/prms_translate/assemble.py:263-267`). Do those
  tests compare stream temperature, and do they use the mask of
  21.1? Does any pass an explicit `seg_close` (13.1)?
- Fix phase, runs that settle what this slice did not read:
  - Add `refs["seg_tave_gw"][:] = np.nan` at the end of
    `PRMSStreamTempBase.calculate` and run
    `tests/test_prms_stream_temp.py`: 21.1 predicts that both tests
    pass.
  - On the answers in `output_stream_temp/`: the count of -98.9 in
    `seg_tave_water` and the minimum of `seg_outflow` (21.2);
    whether `seg_melt` and `seg_rain` are nonzero on 1980-12-31
    (21.6).
  - On the drb parameters: `gw_tau`, `ss_tau` (13.4, the slice 17
    note); the signs of `azrh` and the count of segments with
    `alte == altw == 0` (21.3); `seg_close[0]` (13.1); whether
    `parameters_PRMSStreamTempSegHumidMatrix.nc` holds a
    `seg_humidity` that differs by month (21.5).
  - `test_tabulated_shade_is_exact` over all 366 days of the year,
    and the port's `_shday` and `_rprnvg` against pywatershed's on
    made-up inputs with a negative `azrh`, level banks and a zero
    width (21.3).
  - The full chain with the outliers listed by segment and day, to
    see what the 0.16% are (21.2, 21.4).
  - Add `assert rank != 0` inside the rank-0 block of one
    `mpi_paths`, under `timeout` (21.7, with 19.9 and 20.11).
