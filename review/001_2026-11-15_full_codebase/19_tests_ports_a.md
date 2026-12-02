<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->
**Table of Contents**  *generated with [DocToc](https://github.com/thlorenz/doctoc)*

- [Slice 19: the port tests, part A](#slice-19-the-port-tests-part-a)
  - [Findings](#findings)
    - [19.1 PRMSChannel is tested only at the end of a process chain; `docs/PORTS.md` gives its standard as 1e-13 "upstream's own", where pywatershed's is 1e-7 on the channel alone](#191-prmschannel-is-tested-only-at-the-end-of-a-process-chain-docsportsmd-gives-its-standard-as-1e-13-upstreams-own-where-pywatersheds-is-1e-7-on-the-channel-alone)
    - [19.2 `test_segment_order_is_dis_derived` does not check that the order is a permutation](#192-test_segment_order_is_dis_derived-does-not-check-that-the-order-is-a-permutation)
    - [19.3 Under MPI the channel side is compared at (1e-2, 1e-2) with outliers; the "replication-consistency check" compares each rank with the answers, not the ranks with each other](#193-under-mpi-the-channel-side-is-compared-at-1e-2-1e-2-with-outliers-the-replication-consistency-check-compares-each-rank-with-the-answers-not-the-ranks-with-each-other)
    - [19.4 Snow: 22 of 36 variables, 14 of them restart variables, are compared nowhere; the bit-for-bit comparison covers the first 120 of 731 days](#194-snow-22-of-36-variables-14-of-them-restart-variables-are-compared-nowhere-the-bit-for-bit-comparison-covers-the-first-120-of-731-days)
    - [19.5 Canopy: `intcp_transp_on` is compared nowhere; `pptmix` only at the last step, on a domain where its edit does not fire, and not under MPI](#195-canopy-intcp_transp_on-is-compared-nowhere-pptmix-only-at-the-last-step-on-a-domain-where-its-edit-does-not-fire-and-not-under-mpi)
    - [19.6 Atmosphere: the tindex state is compared nowhere; under MPI nine of ten variables at the last step only, and `ccov_hru` and the frost leaf do not run](#196-atmosphere-the-tindex-state-is-compared-nowhere-under-mpi-nine-of-ten-variables-at-the-last-step-only-and-ccov_hru-and-the-frost-leaf-do-not-run)
    - [19.7 Groundwater: every test supplies `gwres_stor`, so the cold-start default reaches no answer](#197-groundwater-every-test-supplies-gwres_stor-so-the-cold-start-default-reaches-no-answer)
    - [19.8 Hydraulic geometry: `PRMSHydraulicGeometryFull` is tested only with WidthOnly's default values](#198-hydraulic-geometry-prmshydraulicgeometryfull-is-tested-only-with-widthonlys-default-values)
    - [19.9 In the five MPI files a raise on rank 0 while it writes the input file leaves ranks 1-3 in `comm.Barrier()`](#199-in-the-five-mpi-files-a-raise-on-rank-0-while-it-writes-the-input-file-leaves-ranks-1-3-in-commbarrier)
    - [19.10 Guards and branches with no test](#1910-guards-and-branches-with-no-test)
    - [19.11 Comments and docstrings that do not match the code, conventions, side effects](#1911-comments-and-docstrings-that-do-not-match-the-code-conventions-side-effects)
  - [Code findings of slices 7, 11 and 12: why did no test catch this?](#code-findings-of-slices-7-11-and-12-why-did-no-test-catch-this)
  - [Questions handed to this slice](#questions-handed-to-this-slice)
  - [Checklist T, item by item](#checklist-t-item-by-item)
  - [Notes for later slices](#notes-for-later-slices)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->

# Slice 19: the port tests, part A

- pws_phoenix commit: a863420 (branch `review_001`; read from
  `.git/HEAD` and `.git/refs/heads/review_001` as text). The commits
  since e33e217 are review commits, so the code lines of
  `coverage_serial.txt` still apply. The 14 files total 2,873 lines,
  as in the plan.
- pywatershed commit: ba3974b (`develop`), confirmed by reading
  `.git/HEAD` and `.git/refs/heads/develop` as text. Checklist T does
  not require it; its autotests and the start dates of two control
  files were read for comparison.
- Paths (under `tests/`): `test_prms_groundwater.py` (166),
  `test_prms_groundwater_mpi.py` (202), `test_prms_canopy.py` (169),
  `test_prms_canopy_mpi.py` (184), `test_prms_channel.py` (400),
  `test_prms_channel_mpi.py` (374), `test_prms_hydraulic_geometry.py`
  (143), `test_prms_atmosphere.py` (185),
  `test_prms_atmosphere_mpi.py` (184),
  `test_prms_atmosphere_transp_frost.py` (188),
  `test_prms_solar_geometry.py` (54), `test_prms_snow.py` (208),
  `test_prms_snow_ab_numpy.py` (216), `test_prms_snow_mpi.py` (200)
- Checklist: T. Covers code slices 7, 11, 12. Reviewed 2026-11-19.
- Method: `/code-review high` on the 14 files (10 candidates, all
  kept: the permutation as 19.2, `pk_def_prev[0]` in 19.4, the other
  eight in 19.11). Added by the read: 19.1, 19.3-19.10, and the
  `docs/PORTS.md` row in 19.1. Then every file of the slice, whole,
  against checklist T.
  - Outside the slice, through CodeGraph and direct reads:
    `pws_phoenix/process.py:157-211`, `:429-479`;
    `pws_phoenix/hydrology/prms_groundwater.py:170-320`;
    `pws_phoenix/hydrology/prms_canopy.py:260-330`, `:415-480`;
    `pws_phoenix/hydrology/prms_hydraulic_geometry.py:150-170`,
    `:225-246`; `pws_phoenix/atmosphere/prms_atmosphere.py:770-850`;
    the variable declarations of `prms_snow.py`, `prms_channel.py`
    (text scans); `docs/PORTS.md:60-130`, `:285`;
    `tests/test_prms_translate_ag.py:240-342`;
    `tests/test_prms_stream_temp_mpi.py:60-80`.
  - pywatershed: `autotest/test_prms_channel.py:15`, `:46-82`, and
    the tolerance lines of `test_prms_canopy.py`,
    `test_prms_groundwater.py`, `test_prms_atmosphere.py`,
    `test_prms_snow.py`; `test_data/{drb_2yr,ucb_2yr}/nhm.control:6-8`
    (both start 1979-01-01).
  - Before the review: `coverage_serial.txt` (header and the rows of
    the slice's code); the findings files of slices 7, 11, 12
    (headings, header, the questions and notes); 1.6, 16.11, 16.13,
    16.16, 17.5, 17.10 and the notes for slice 19 at the end of the
    files of slices 15-18.
- Run: the nine serial files in env pwpx2, with `--error-for-skips`:
  28 passed in 12.8 s. The five MPI files were not run. No test was
  changed to see whether it then fails, and no data file was read
  beyond the two control-file dates: a finding that depends on a data
  value says so and names the run that would settle it (the last
  section).
- Re-checked 2026-11-24 against 055b38c (step 0a of `FIX_PLAN.md`):
  each finding has an `At 055b38c:` line under its `Outcome:` line.
  Every other line number in this file is from before the merge
  (e33e217). Read-only git commands (`git diff e33e217 055b38c`,
  `git log`, `git grep`) and direct reads. Nothing was run.
  - None of the 14 test files changed: every test line of the
    findings holds. `tests/test_prms_stream_temp_mpi.py` and
    `tests/test_prms_translate_ag.py` are unchanged too.
  - The package files cited (2d58f37, 0a94062: `initialize()` is now
    `init_from_params()` and `init_state(time)`; 60d4c90:
    `parallel=True`):
    - `prms_groundwater.py` and `prms_canopy.py`: every changed line
      replaces one line, so the numbers hold;
      `prms_solar_geometry.py` is unchanged.
    - `prms_hydraulic_geometry.py`: old `:153` to old `:161` add 3;
      from old `:163` on add 2.
    - `prms_atmosphere.py`: old `:449` is `:433`, old `:703` is
      `:708`, old `:779` is `:782`; the first-step block (old
      `:803-818`) is the kernel `_transp_time_zero`, `:805-833`,
      called from `init_state`; old `:825-827` is
      `:857-859`.
    - `prms_snow.py`: the two guards (old `:1980`, `:1985`) are in
      `init_from_params`, `:1939` and `:1944`; old `:2102` is
      `:2106`.
  - `docs/PORTS.md`: `:69` holds, old `:128` is `:130`, old `:285`
    is `:287`.
  - New since the review and read by no slice: four test files name
    drb_2yr's `nhm.control` and build the NHM from it or from its
    translation (`tests/test_model_from_translation.py`,
    `test_hru_block_from_translation.py`,
    `test_mpi_model_from_translation_mpi.py`,
    `test_no_output_mpi.py`), and `tests/test_init_replay.py`
    replays ports. Two of them start on 1979-03-01
    (`tests/test_mpi_model_from_translation_mpi.py:74`,
    `tests/test_no_output_mpi.py:96`). Read here by `git grep`
    only; by those lines they compare runs with each other, not
    with pywatershed's answers.
  - Result: 11 still present as written (lines moved in 19.6, 19.8,
    19.10 and in the `docs/PORTS.md` lines of 19.1 and 19.3), none
    fixed, none changed in part.
- Confirmation run 2026-12-01 (step 0b of `FIX_PLAN.md`,
  `confirm_19_tests_ports_a.py`, env pwpx2): the dated line at the
  end of each finding gives the result. A change to the package is
  made in the probe's process only (an attribute of a class is
  replaced; no file is edited), the test files are run by pytest in
  that process, and each change has a check that it ran. Confirmed:
  19.2, 19.7, the counts of 19.4, and of 19.1 that another valid
  order passes. Not as written: the example of 19.8 (the test does
  not pass with Full's override removed); in 19.1, "1e-13 is held by
  no test" (the runs meet 1e-14, the tests assert 1e-10) and
  "changes the sums at the level of rounding" (no bit changed).
  Answered from data: the run 19.4 asks for (all 36 snow variables
  are bit for bit with pywatershed's numpy path on all 731 days,
  outside the 9 excused HRUs), the "not read" of 19.6 and of the
  checklist's nan item, the "not checked" of 19.7 and 19.8. No
  finding is refuted. Not probed: 19.3, 19.9 and the MPI items of
  19.5 and 19.6 (the MPI script); 19.10 and the canopy edit of 19.5
  (the coverage comparison); 19.11 (reading).
  - Every run of the script loads each grid file and closes it (a
    `Discretization.__init__` in the probe's process that calls
    `xr.load_dataset` on a `Path`). As the package is, the first run
    of the script stopped at the open of `parameters_dis_seg.nc` and
    the second stopped in the probe of 19.8 (the 2026-12-01 line of
    2.10). No finding of the slice depends on a grid file left open.

Each of the slice's processes is compared with pywatershed's answers
at every step, at or tighter than pywatershed's own tolerance, except
the channel (19.1). Snow has a bit-for-bit comparison with
pywatershed's numpy path, with the one logged departure excused by a
rule computed from the data. The findings are ordered by
consequence: first the channel, which no test isolates (19.1-19.3);
then the variables and days each process's tests leave out
(19.4-19.8); then a hang (19.9), the untested guards (19.10) and the
text (19.11).

## Findings

### 19.1 PRMSChannel is tested only at the end of a process chain; `docs/PORTS.md` gives its standard as 1e-13 "upstream's own", where pywatershed's is 1e-7 on the channel alone

- Where: `docs/PORTS.md:69`, `:128`; `tests/test_prms_channel.py:99-114`;
  `tests/test_prms_channel_mpi.py:77-82`; pywatershed
  `autotest/test_prms_channel.py:15`, `:73-82`
- Code:

      | PRMSChannel | `hydrology/prms_channel.py` | 1e-13; `seg_stor_change` (1e-7, 1e-4) cancellation carve-out | ...

      MODE_TOL = {
          "snow_disk": (1.0e-10, 0.0),
          "snow_live": (1.0e-2, 1.0e-3),  # observed outliers: 0.014%
      }

      default_rtol = default_atol = 1.0e-7        # pywatershed

- Consequence:
  - pywatershed tests its channel alone: the three lateral volumes
    come from its answer files, and the outputs are compared at
    1e-7. No pws_phoenix test runs PRMSChannel alone. The strictest
    comparison is the `snow_disk` mode, where the lateral volumes
    come from live runoff, soil zone and groundwater, at the chain's
    1e-10. So a channel error cannot be told from an error upstream
    of it, and 1e-13 is held by no test.
  - The `docs/PORTS.md` row and `:128` ("1e-13 gw/channel") give a
    standard that is neither pywatershed's (1e-7) nor the test's
    (1e-10). `CLAUDE.md` says the tolerance is "pywatershed's OWN
    autotest standard for that process"; the test is tighter than
    that, the document is wrong.
  - Answer to 16.16: no test holds `segment_order` to pywatershed's
    exact order. Another valid order changes the sums in
    `seg_upstream_inflow` at the level of rounding, far below 1e-10;
    the one test of the order accepts any valid order (19.2).
- Source: checklist T (a tolerance against `docs/PORTS.md`); the
  pywatershed autotest read
- Outcome: open
- At 055b38c: still present at `docs/PORTS.md:69` and `:130` (was
  `:128`), `tests/test_prms_channel.py:99-114`,
  `tests/test_prms_channel_mpi.py:77-82` (both files unchanged). A
  text search of `tests/` for `PRMSChannel` finds no new file that
  runs it. New since the merge:
  `tests/test_mpi_model_from_translation_mpi.py` (the header) runs
  the channel at the end of the same chain and compares
  `seg_outflow` with another run of the chain (19.3).
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_19_tests_ports_a.py`, env pwpx2): that the tests do not
  hold the channel to its standard is confirmed; two statements are
  not as written. Tolerances below are rtol = atol, the closest of
  1e-7, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14 and 0 at which every
  segment-day of the 731 days agrees with pywatershed's answers.
  - The channel alone (a run no test makes): PRMSChannel as the one
    process of a Model, fed pywatershed's `sroff_vol`,
    `ssres_flow_vol` and `gwres_flow_vol` summed onto the segments
    by `hru_segment`, with `seg_inflow` from `segment_flow_init`.
    Met: 1e-14 for `seg_lateral_inflow`, `seg_upstream_inflow`,
    `seg_inflow`, `seg_outflow` and `channel_outflow_vol`; 1e-7 for
    `seg_stor_change`.
  - The `snow_disk` chain as it is (4 passed) meets the same: 1e-14
    for the five, 1e-7 for `seg_stor_change`.
  - Not as written, "1e-13 is held by no test": true of the
    tolerance the tests assert (1e-10), but both runs meet the
    document's 1e-13 and its carve-out for `seg_stor_change`. What
    the document has wrong is "upstream's own" (pywatershed's is
    1e-7); the fix can assert 1e-13 on the channel alone rather than
    change the number.
  - Answer to 16.16, CONFIRMED, and not as written in one word:
    another valid order (the segments farthest from an outlet first;
    453 of 456 positions differ from the package's; the model's
    `segment_order` was checked to be it) passes the four
    `snow_disk` tests, and all six outputs are bit for bit the same
    as with the package's order, on every segment-day. "Changes the
    sums at the level of rounding" was not seen for this order on
    drb_2yr. One order was tried.

### 19.2 `test_segment_order_is_dis_derived` does not check that the order is a permutation

- Where: `tests/test_prms_channel.py:389-400`
- Code:

      """... read-only, and is a valid ordering."""
      position = np.empty_like(order)
      position[order] = np.arange(order.shape[0])
      for iseg in range(order.shape[0]):
          if to_seg[iseg] >= 0:
              assert position[iseg] < position[to_seg[iseg]]

- Consequence: if `order` repeats one segment and leaves out
  another, `position` of the left-out segment is whatever
  `np.empty_like` left there, and the assertion compares that. The
  test can pass on an order that is not valid. In this file the
  `snow_disk` comparison would still fail, since the left-out
  segment is never routed (7.5), so the gap is in this test, not in
  the suite. `np.array_equal(np.sort(order), np.arange(n))` first
  would close it.
- Source: /code-review, confirmed by reading
- Outcome: open
- At 055b38c: still present at `tests/test_prms_channel.py:389-400`
  (the file is unchanged).
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_19_tests_ports_a.py`, env pwpx2): CONFIRMED, both parts.
  - The order: the package's order of drb_2yr's 456 segments with
    the headwater segment at 0-based index 27 written in the place
    of the headwater segment 18, so 27 is there twice and 18 is left
    out. The test method was called directly on stand-ins that hold
    this order and `tosegment0`.
  - With `np.empty_like` replaced by `np.zeros_like` the test
    passes. With `np.empty_like` as it is, it passed in 54 of 200
    calls in this run and in 200 of 200 in the run before (the same
    probe): the result depends on what the memory held.
  - "The gap is in this test, not in the suite": with this order
    returned by `Discretization.topological_order` (replaced in the
    probe's process), the `snow_disk` tests give 2 failed, 2 passed:
    `test_all_variables_all_timesteps` (`seg_upstream_inflow`: 1.096%
    of segment-days outside tolerance) and `test_final_state`
    (`seg_outflow`). `test_segment_order_is_dis_derived` passed
    there; in the run before it did not (3 failed, 1 passed).

### 19.3 Under MPI the channel side is compared at (1e-2, 1e-2) with outliers; the "replication-consistency check" compares each rank with the answers, not the ranks with each other

- Where: `tests/test_prms_channel_mpi.py:23-25`, `:77-82`, `:333-368`
- Code:

      Every rank builds the segment side identically (same files, same
      topo_order) -- that IS the replication; the final-state test asserting
      on EVERY rank doubles as a replication-consistency check.

      bad = ~np.isclose(
          vals, answers[nn].values[-1, :], rtol=RTOL, atol=ATOL
      )
      assert bad.mean() <= 0.01, f"'{nn}' final state differs"

- Consequence:
  - The MPI path differs from serial on the channel side in two
    places: `MapMPI` (each rank's partial product, then
    `Allreduce(SUM)`) and the replicated serial grid. The one test
    that runs them uses the full chain's fastmath ceiling: 0.1% of
    segment-days may fall outside rtol = atol = 1e-2 (333 of
    456 x 731, `docs/PORTS.md:285`). An error confined to one
    segment on fewer than 333 days, or one inside that tolerance
    everywhere, passes.
  - At the last step each rank may differ from the answers on 1% of
    the segments (4 of 456) by more than 1e-2. Two ranks that
    disagree with each other on those segments both pass, so the
    test does not check replication. An `allgather` of the final
    state and `assert_array_equal` across ranks would.
  - No test compares this MPI run with the serial `snow_live` run of
    `tests/test_prms_channel.py`, which differ only by the order of
    the `Allreduce` sums.
- Source: checklist T (a serial test with no MPI counterpart where
  the MPI code differs)
- Outcome: open
- At 055b38c: still present at `tests/test_prms_channel_mpi.py:23-25`,
  `:77-82`, `:333-368` (the file is unchanged); "456 segments × 731
  daily steps" is now at `docs/PORTS.md:287`. New since the merge:
  `test_serial_zarr_bit_identical`
  (`tests/test_mpi_model_from_translation_mpi.py:377-398`) compares
  every step of `seg_outflow` in the rank-0 zarr store bit for bit
  between two MPI runs (another input file or window depth against
  the combined file at depth 1, `:202`). It compares neither the
  ranks with each other nor an MPI run with a serial one, so the
  three items stand.
- 2026-12-01: not run; it needs MPI (the MPI script of step 0b).

### 19.4 Snow: 22 of 36 variables, 14 of them restart variables, are compared nowhere; the bit-for-bit comparison covers the first 120 of 731 days

- Where: `tests/test_prms_snow.py:56-66`;
  `tests/test_prms_snow_ab_numpy.py:9-10`, `:51-69`, `:197-204`;
  `tests/test_prms_snow_mpi.py:52-53`
- Code:

      ANSWER_NAMES = ("iso", "pkwater_equiv", "snow_evap")
      FRACTION_ANSWER_NAMES = ("tcal", "through_rain")

      for the first N_STEPS days (a full snow season)
      N_STEPS = 120

      pk_def_prev = np.zeros_like(our_states["pk_def"])
      pk_def_prev[1:] = our_states["pk_def"][:-1]

- Consequence:
  - PRMSSnow declares 36 variables. The A/B test compares 14
    (`CHECK`, which holds all five of `tests/test_prms_snow.py`). The
    other 22 are compared by no test of the slice: the restart
    variables `ai`, `iasw`, `int_alb`, `lso`, `lst`, `mso`, `pksv`,
    `pss`, `pst`, `salb`, `scrv`, `slst`, `snowcov_areasv`, `snsv`;
    and `frac_swe`, `newsnow`, `pk_precip`, `pptmix_nopack`, the
    copies `freeh2o_prev`, `pk_ice_prev`, and the budget terms
    `freeh2o_change`, `pk_ice_change` (these two only as part of a
    residual). `pptmix_nopack` is read by PRMSRunoff; it reaches an
    answer only through the `snow_live` chain at 1e-2.
  - The bit-for-bit window is 1979-01-01 to 1979-04-30 from a cold
    start with no pack. After that, two autumns of pack onset and a
    pack carried across 1980-01-01 are compared for five variables:
    three at 1e-3, two by outlier fraction. The docstring calls the
    window "a full snow season".
  - Under MPI: `pkwater_equiv` at every step; `iso` and `snow_evap`
    at the last step (1980-12-31) only.
  - `pk_def_prev[0]` is zero, not the state before the first step.
    On a cold start `freeh2o_prev[0]` is also zero, so the trigger
    cannot fire on day 1 and the rule is right for this run; with a
    supplied pack holding free water and a heat deficit, rain on day
    1 would take the departure on an HRU the rule does not excuse,
    and the test would fail on an HRU it means to excuse.
- Source: checklist T (only some variables, time steps); the last
  item from /code-review
- Outcome: open
- At 055b38c: still present at `tests/test_prms_snow.py:56-66`,
  `tests/test_prms_snow_ab_numpy.py:9-10`, `:51-69`, `:197-204`,
  `tests/test_prms_snow_mpi.py:52-53` (the three files are
  unchanged). The declarations of PRMSSnow were not counted again;
  develop's commits to `prms_snow.py` are the hook split and
  `parallel=True` (the header of `11_snow.md`).
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_19_tests_ports_a.py`, env pwpx2): the counts are
  CONFIRMED, and the run the finding asks for is made: every
  variable is bit for bit over the whole record.
  - The counts, from `PRMSSnow.get_variables()`,
    `get_restart_variables()` and the tests' lists: 36 variables;
    `CHECK` names 14; 22 are in no list, the 14 restart variables
    and the 8 others the finding names; `N_STEPS` is 120.
  - The run: the bodies of the A/B test's two fixtures (pywatershed's
    PRMSSnow with `calc_method="numpy"`, run and finalized first,
    then ours), over all 731 days, keeping every one of our 36
    variables after each `calculate`. All 36 are `(nhru,)`
    attributes of pywatershed's class. The test's own rule excuses 9
    HRUs, in the first 120 days and over 731 days alike
    (`MAX_AFFECTED_HRUS` is 12). On the other 756 HRUs all 36
    variables are bit for bit on every one of the 731 days.
  - So the 22 variables and the 611 days the tests leave out hold no
    difference from pywatershed's numpy path on a cold start of
    drb_2yr. `N_STEPS = 731` and `CHECK` = all 36 would pass as the
    test is; the two runs took 2 s and under 1 s.
  - Not run: a supplied pack on day 1 (the `pk_def_prev[0]` item),
    and the MPI item.

### 19.5 Canopy: `intcp_transp_on` is compared nowhere; `pptmix` only at the last step, on a domain where its edit does not fire, and not under MPI

- Where: `tests/test_prms_canopy.py:11-12`, `:43-55`, `:144`;
  `tests/test_prms_canopy_mpi.py:44-53`;
  `tests/test_prms_atmosphere.py:14-16`
- Code:

      intcp_transp_on has no generated answer file (excluded); pptmix is
      compared as an output (input + recomputed edits).

      for nn in ("intcp_stor", "hru_intcpstor", "net_rain", "pptmix"):

      compared as-is (the file may carry canopy's in-place edits, which do
      not fire on drb -- see test_prms_canopy.py).

- Consequence:
  - `intcp_transp_on` is a restart variable (int64; float64 under
    MPI, 3.9) that chooses which changeover branch runs. Only its
    effect on `intcp_changeover` and `intcp_stor` is compared.
  - `pptmix` is not in `ANSWER_NAMES`; it is compared at the last
    step only, though the docstring says "compared as an output". By
    the atmosphere test's docstring the edit does not fire on drb,
    so the `pptmix` that comes out equals the file that went in and
    the comparison cannot fail on the edit. Under MPI, where a
    mutable input lives in a per-step buffer refilled from
    `step.mpi.src`, `pptmix` is compared at no step.
  - The MPI final state leaves out `intcp_form`,
    `hru_intcpstor_change`, `hru_intcpstor_old`.
- Source: checklist T (only some variables, time steps; a serial
  test with no MPI counterpart where the MPI code differs)
- Outcome: open
- At 055b38c: still present at `tests/test_prms_canopy.py:11-12`,
  `:43-55`, `:144`, `tests/test_prms_canopy_mpi.py:44-53`,
  `tests/test_prms_atmosphere.py:14-16` (the three files are
  unchanged).
- 2026-12-01: not probed. That the edit of `pptmix` does not fire on
  drb stands on the coverage comparison (the 2026-11-27 line of
  19.10: `prms_canopy.py:487-489` are run by the units test only).
  The MPI items need MPI (the MPI script of step 0b).

### 19.6 Atmosphere: the tindex state is compared nowhere; under MPI nine of ten variables at the last step only, and `ccov_hru` and the frost leaf do not run

- Where: `tests/test_prms_atmosphere.py:14`, `:147-173`;
  `tests/test_prms_atmosphere_mpi.py:38-49`, `:149-154`;
  `pws_phoenix/atmosphere/prms_atmosphere.py:800-842`
- Code:

      STREAMED_NAME = "swrad"  # the one to_netcdf var (mpixarray limit)
      FINAL_STATE_NAMES = (
          "tmaxf", "tavgc", "prmx", "hru_ppt", "hru_rain", "hru_snow",
          "orad_hru", "potet", "transp_on",
      )

- Consequence:
  - `tmax_sum` and `transp_check` (restart variables) have no answer
    file. `transp_on` is compared at every step serially, on drb for
    the tindex leaf and on ucb_2yr for the frost leaf.
  - Under MPI, `swrad` is compared at every step and nine variables
    on 1980-12-31 only; `transp_check` (int, float64 under MPI) is
    seen only through `transp_on` on that day. Whether any HRU has
    `transp_on == 1` on Dec 31 was not read.
  - `ccov_hru` is pinned serially only. PRMSAtmosphereTranspFrost
    has no MPI test (`tests/test_prms_atmosphere_mpi.py` runs
    PRMSAtmosphere).
  - `test_ccov_hru_pin` restates the kernel's formula in numpy on the
    model's own `swrad`: an independent second form, the right check
    when no answer file exists.
- Source: checklist T (only some variables, time steps)
- Outcome: open
- At 055b38c: still present at `tests/test_prms_atmosphere.py:14`,
  `:147-173` and `tests/test_prms_atmosphere_mpi.py:38-49`,
  `:149-154` (both files unchanged). The code of the tindex state
  (was `pws_phoenix/atmosphere/prms_atmosphere.py:800-842`) is now
  `init_state` `:786-801`, `_transp_time_zero` `:805-833` and
  `_transp_tindex` from `:837`. `git grep -l -e TranspFrost 055b38c
  -- "tests/*_mpi.py"` still finds no file.
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_19_tests_ports_a.py`, env pwpx2): the "not read" is
  answered. In `test_data/drb_2yr/output/transp_on.nc`, 765 of 765
  HRUs have `transp_on == 1` on 1980-12-31 (the 2026-11-27 line of
  19.10: it is 1 on every day), so the MPI comparison of `transp_on`
  on that day cannot tell a `transp_check` that works from one that
  never turns it off. The MPI items are not run; they need MPI (the
  MPI script of step 0b).

### 19.7 Groundwater: every test supplies `gwres_stor`, so the cold-start default reaches no answer

- Where: `pws_phoenix/hydrology/prms_groundwater.py:194`;
  `tests/test_prms_groundwater.py:84`, `:153-166`;
  `tests/test_prms_groundwater_mpi.py:135-139`;
  `tests/test_prms_channel.py:273`; `tests/test_prms_channel_mpi.py:244-246`
- Code:

      self._refs["gwres_stor"][:] = 2.0

      "gwres_stor": parameters["gwstor_init"],

- Consequence:
  - The line runs in every test (it counts as covered) and is
    overwritten by the supplied state before the first step. A
    wrong default passes every test of the slice; 17.10 lists the
    same for the restart tests.
  - `test_answers_close_with_sink` sums pywatershed's own answer
    files; no change to the port can fail it. Its docstring says so;
    it documents why `gwres_sink` is an output term.
  - PRMSGroundwaterNoDprst is not run in this slice; it is in
    `tests/test_prms_no_dprst*.py` (slice 20).
- Source: checklist T (a test that cannot fail); coverage
- Outcome: open
- At 055b38c: still present at
  `pws_phoenix/hydrology/prms_groundwater.py:194` (now in
  `init_state`, `:188`), `tests/test_prms_groundwater.py:84`,
  `:153-166`, `tests/test_prms_groundwater_mpi.py:135-139`,
  `tests/test_prms_channel.py:273`,
  `tests/test_prms_channel_mpi.py:244-246` (the four test files are
  unchanged). Not checked: whether a new test file (the header)
  runs groundwater without a supplied `gwres_stor` and compares it
  with an answer.
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_19_tests_ports_a.py`, env pwpx2): CONFIRMED, and the
  "not checked" is answered: no serial test runs on the default.
  - The change, in the probe's process (no file edited): an
    `init_state` on `PRMSGroundwaterNoDprst` (the base that holds
    it; `PRMSGroundwater` inherits it) that calls the original, then
    writes `gwres_stor[:] = 0.0`. A `Model.__init__` in the probe's
    process notes, for each model built with a groundwater process,
    whether `gwres_stor` was supplied or restarted and whether 0.0
    is still in it after the build.
  - The nine serial files of the slice: 28 passed. The changed
    `init_state` ran 3 times; 3 models hold a groundwater process,
    all 3 with `gwres_stor` supplied.
  - 15 more serial files, those that name a groundwater class or
    build a model from a control file, a translation or a yaml (the
    list `WIDER` of the script; slices 16, 17, 20, 21, 22 and the
    files new since the merge): 139 passed. The changed `init_state`
    ran 56 times; 50 models hold a groundwater process, all 50 with
    `gwres_stor` supplied or restarted, none with the changed
    default still in it after the build.
  - Not run: the MPI files.

### 19.8 Hydraulic geometry: `PRMSHydraulicGeometryFull` is tested only with WidthOnly's default values

- Where: `tests/test_prms_hydraulic_geometry.py:119-143`;
  `pws_phoenix/hydrology/prms_hydraulic_geometry.py:164-168`, `:245-246`
- Code:

      parameters["depth_alpha"] = (("nsegment",), np.full(nseg, 0.27, ...))
      parameters["depth_m"] = (("nsegment",), np.full(nseg, 0.39, ...))
      ...
      np.testing.assert_array_equal(full_run[nn].values, width_only_run[nn].values, ...)

      def _set_depth_params(self) -> None:
          pass  # supplied parameters; nothing to fill

- Consequence: the one test of Full cannot tell supplied values from
  the defaults. Anything that ends with 0.27 / 0.39 in the arrays
  passes: for example Full's `_set_depth_params` override removed,
  if a supplied parameter is still writable when `initialize()` runs
  (not checked). A second run with other values, compared with the
  power law by hand on a few segments, would show that the supplied
  values are used. The WidthOnly comparison (five variables, every
  step, 1e-5) is tighter than pywatershed's own test, which checks
  `seg_res_time` only. No test feeds a nan or negative `seg_outflow`
  (7.9) or reaches an area at or below 1e-6 (`coverage_serial.txt`:
  `202->204`). Under MPI, hydraulic geometry runs only in
  `tests/test_prms_stream_temp_mpi.py` (`seg_flow_width`,
  `seg_res_time`; slice 21).
- Source: checklist T (a test that cannot fail)
- Outcome: open
- At 055b38c: still present at
  `tests/test_prms_hydraulic_geometry.py:119-143` (unchanged) and
  `pws_phoenix/hydrology/prms_hydraulic_geometry.py:166-170`,
  `:247-248` (was `:164-168`, `:245-246`); the branch
  `202->204` is now `204->206`. `_set_depth_params` is now called
  from `init_from_params` (`:152-153`, 2d58f37), not from
  `initialize()`; whether a supplied parameter is writable there is
  still not checked. `PRMSHydraulicGeometryFull` is still named in
  this one test file.
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_19_tests_ports_a.py`, env pwpx2): the example is not as
  written; the gap it stood for is narrower than the finding says.
  - Not as written: "Full's `_set_depth_params` override removed"
    does not pass. With `PRMSHydraulicGeometryFull._set_depth_params`
    replaced by WidthOnly's (in the probe's process, no file edited),
    `tests/test_prms_hydraulic_geometry.py` gives 1 failed, 1 passed:
    `test_full_with_default_depth_params_identical` stops with
    `ValueError: assignment destination is read-only`. That answers
    the "not checked": a supplied parameter is read-only when
    `init_from_params` runs, so the framework itself refuses a write
    of the defaults over supplied values.
  - The run the finding asks for: Full as it is, given `depth_alpha`
    0.5 and `depth_m` 0.2 on every segment. `seg_flow_depth` equals
    `np.where(flow_cms > 0.0, 0.5 * flow_cms**0.2, 0.0)` bit for bit
    on every segment-day (`flow_cms` = pywatershed's `seg_outflow`
    times `_CFS_TO_CMS`), and differs from WidthOnly's on 99.8% of
    them. The supplied values are used.
  - What stands: no test in `tests/` makes that run, so a kernel
    that read 0.27 / 0.39 from somewhere other than the supplied
    arrays, without writing them, would pass.
  - `test_data/drb_2yr/parameters_PRMSHydraulicGeometryFull.nc`
    (read by no test) holds no variable named `depth_alpha` or
    `depth_m`.

### 19.9 In the five MPI files a raise on rank 0 while it writes the input file leaves ranks 1-3 in `comm.Barrier()`

- Where: `tests/test_prms_groundwater_mpi.py:86-112`,
  `tests/test_prms_canopy_mpi.py:90-105`,
  `tests/test_prms_channel_mpi.py:126-183`,
  `tests/test_prms_atmosphere_mpi.py:84-115`,
  `tests/test_prms_snow_mpi.py:93-117`
- Code:

      if comm.rank == 0:
          ...
          combined = xr.merge([...], compat="no_conflicts")
          ...
          combined.to_netcdf(input_file)
      comm.Barrier()

- Consequence: the same pattern as 17.5. If rank 0 raises inside the
  block (a merge conflict, a missing variable, a full disk), ranks
  1-3 wait in the `Barrier` and `mpirun -n 4 pytest` hangs with no
  report (15.13). The test methods themselves hold no collective
  calls; the rank-0-only methods return early on the other ranks,
  so a failure there reports normally. In the `mpi_run` fixtures the
  Model's own raises are collective (the ranks agree first); none of
  these files expects a raise (16.2).
- Source: checklist T, with the note of slice 15 ("what one rank
  failing alone would do")
- Outcome: open
- At 055b38c: still present at
  `tests/test_prms_groundwater_mpi.py:86-112`,
  `tests/test_prms_canopy_mpi.py:90-105`,
  `tests/test_prms_channel_mpi.py:126-183`,
  `tests/test_prms_atmosphere_mpi.py:84-115`,
  `tests/test_prms_snow_mpi.py:93-117` (the five files are
  unchanged).
- 2026-12-01: not run; it needs MPI (the MPI script of step 0b).

### 19.10 Guards and branches with no test

- Where: the rows of `coverage_serial.txt` for the slice's code, and
  the notes of slices 7, 11 and 12
- Code:

      prms_atmosphere.py   92%   449, 703, 779, 806, 809-818, 825-827
      prms_solar_geometry.py 85% 141, 157->160, 162->165, 169-170, 178-182, 186-190, 204-205
      prms_canopy.py       99%   426->450, 461->476
      prms_hydraulic_geometry.py 98%  202->204
      prms_snow.py         92%   100, 107, 163, 202-203, ... 1980, 1985, ... 2318, 2325-2326

- Consequence:
  - Guards that no test shows raising: the `hru_lat` hemisphere
    guard (`prms_atmosphere.py:449`, the one raise in the package's
    atmosphere; per rank under MPI, 3.7) and the two guards of
    `PRMSSnow.initialize` (`:1980`, `:1985`). The negative-radiation
    warning of `compute_soltab` (`:204-205`) is not shown to warn.
  - Branches no test takes, as the notes of slices 7, 11, 12 list:
    the end of the tindex season (`:825-827`) and the `elif` /
    `else` of the first-step block (`:809-818`); the dead blocks of
    `compute_soltab` (12.4); a lake HRU in snow (`:2102`); the
    `calc_snowevap` corrections; a negative `pkwater_equiv`.
  - Canopy `426->450`: the winter-to-summer changeover never comes
    with an empty store on drb. `461->476` cannot be taken for a
    `cov_type` in 0-4: the `elif cov_type[ii] == _GRASSES` follows
    `> _GRASSES` inside `!= _BARESOIL`.
  - No test in the slice has a lake or inactive HRU (7.1, 7.2), a
    `segment_order` that does not come from `topo_order=` (7.5), a
    `seg_slope` at or below 1e-7 (7.7), a nan `seg_outflow` (7.9),
    a zero row in `soltab_horad_potsw` (11.2), a start date other
    than Jan 1 (12.1), or an HRU south of the equator (12.5).
  - Answer to 15.3: snow, atmosphere, solar geometry and hydraulic
    geometry have no kernel units test, so their rows of
    `coverage_serial.txt` are what the regression tests run. For
    groundwater the one line only the units test runs is known
    (`if sink > stor:`, PLAN). For canopy and channel the table
    cannot tell; the run of 15.3 (run 1 alone) settles it.
- Source: coverage; checklist T (a guard with no test)
- Outcome: open
- At 055b38c: still present, by reading and text searches; the rows
  quoted are of `coverage_serial.txt`, which is of the code before
  the merge. The lines now:
  - `prms_atmosphere.py`: the hemisphere guard `:433` (was `:449`,
    now in `init_from_params`); `:708` (was `:703`); `:782` (was
    `:779`); the first-step block's lines `:821`, `:824-833` (were
    `:806`, `:809-818`, now in `_transp_time_zero`); the end of the
    tindex season `:857-859` (was `:825-827`).
  - `prms_snow.py`: the two guards `:1939`, `:1944` (were `:1980`,
    `:1985`, now in `init_from_params`); the lake HRU `:2106` (was
    `:2102`).
  - `prms_hydraulic_geometry.py`: `204->206` (was `202->204`).
  - `prms_canopy.py` `426->450`, `461->476` and the lines of
    `prms_solar_geometry.py` hold.
  - A text search of `tests/` for a phrase of each guard
    ("multiple of 11", "hemisphere", "Southern") finds no test.
  - New since the merge: two MPI test files start a run of the NHM
    on 1979-03-01 (the header), a start date other than Jan 1. That
    may take the `elif` of `_transp_time_zero` (`:824-828`) and the
    case of 12.1; they compare runs with each other, so a wrong
    value there still passes. Which lines they run is for the new
    coverage report (step 0b of `FIX_PLAN.md`, run 1).
- At 055b38c, by the coverage runs of step 0b (compared 2026-11-27
  with `coverage_serial_055b38c.txt`, the sum of both runs, and
  `coverage_run1_055b38c.txt`, the serial tests without the units
  tests):
  - Confirmed line by line: `prms_atmosphere.py:433`, `:708`,
    `:782`, `:857-859`; `prms_snow.py:1939`, `:1944`, `:2106` and
    the rest of its row (33 missed, the same lines as at the review
    after the shift); `prms_solar_geometry.py` (the same row);
    `prms_hydraulic_geometry.py:204->206`.
  - The first-step block of the atmosphere, corrected: a SERIAL
    test now takes the `elif` (`:824-829` are run). Missed are
    `:821` (`transp_check[ii] = 1`), the branch `825->817` and the
    `else` (`:830-833`). The MPI files named above are not in this
    report.
  - Answer to 15.3 for this slice. `prms_channel.py`: 100% in run 1
    alone, so the units test adds no line. `prms_groundwater.py`:
    `:225` and `:309`, as known. `prms_canopy.py`: 25 statements are
    run by the units test only, `:420`, `:425-434`, `:447`,
    `:487-489`, `:500-506`, `:517-522`.
  - New, and more than the finding says of canopy: the whole
    summer-to-winter changeover (`prms_canopy.py:425-434`) is run by
    no regression test. The finding's `426->450` is the false branch
    of `if intcpstor > 0.0:` in THAT block (the text above calls it
    winter-to-summer); in the sum of both runs it reads as one
    missed branch because the units test runs the block.

        if transp_on[ii] == _OFF and intcp_transp_on[ii] == _ACTIVE:
            intcp_transp_on[ii] = _OFF
            if intcpstor > 0.0:

    The cause is the data, shown by a probe of the answer files
    (2026-11-27, environment `pwpx2`):
    `test_data/drb_2yr/output/transp_on.nc`, which
    `tests/test_prms_canopy.py` feeds, is 1.0 on every one of 731
    days at every one of 765 HRUs. The three domains have
    `transp_beg == 1`, `transp_end == 13`, `transp_tmax == 1.0` on
    every HRU. In `ucb_2yr/output` `transp_on` is 0 on 2.8% of the
    values (0 on the first day at every HRU) and in
    `fgr_ag_2yr/output_analysis` it is 1 on 23%; only
    `drb_2yr/output_transp_frost` and `ucb_2yr/output_transp_frost`
    turn it off and on within a year (55% and 33% on). Which test
    feeds canopy from another directory than `drb_2yr/output` was
    not read; none reaches `:425-434`, by the report.
  - Also run by the units test alone in canopy: `:420` (bare soil
    with water in the store), `:447` (winter-to-summer with
    `cov <= 0`), `:487-489` (trace `netsnow` turned into rain, the
    one place `pptmix` is edited: 19.5 says the edit does not fire
    on drb, now shown), `:500-506` (evaporation of intercepted
    snow), `:517-522` (`intcpevap * cov > potet`).
  - The same data explain two atmosphere lines: with `transp_on`
    never turned off in drb, the end of the tindex season
    (`prms_atmosphere.py:857-859`) cannot run there.
- 2026-12-01: not probed; it stands on the coverage comparison
  above.

### 19.11 Comments and docstrings that do not match the code, conventions, side effects

- Where and code, item by item:
  1. `dt` is 1.0 where `CLAUDE.md` says "`dt` is SECONDS (86400.0)
     for real models": `model.run(np.float64(1.0), ...)` at
     `tests/test_prms_atmosphere.py:126`,
     `test_prms_atmosphere_transp_frost.py:147`,
     `test_prms_canopy.py:119`, `test_prms_groundwater.py:103`,
     `test_prms_snow.py:143`, `test_prms_snow_ab_numpy.py:188`,
     `test_prms_hydraulic_geometry.py:89`, and
     `model.run(np.float64(1.0))` in the four MPI files other than
     the channel's. No process of these tests reads `dt` (the
     channel's docstring: "only the channel reads dt"), so no answer
     changes; a process that starts reading it would get 1 second per
     day here. `tests/test_prms_channel*.py` pass `S_PER_TIME`.
  2. `tests/test_prms_channel_mpi.py:112-115`: "runoff + soilzone
     params + gw params + dis_hru vars + IC + the 13 disk forcings".
     The file holds the parameters of all six hru processes and the
     solar tables, no initial state, and three CBH forcings.
     `tests/test_prms_groundwater_mpi.py:75-76`: "params + dis vars +
     IC + forcings"; `gwres_stor` is supplied in `process_dict`
     (`CLAUDE.md`: "Under MPI the initial state is NOT in the input
     file").
  3. `tests/test_prms_snow.py:151`: "Upstream's own five compared
     variables" over a loop of three; `:11-12`: "ONE deviation: tcal
     gets an outlier-FRACTION criterion" where
     `FRACTION_ANSWER_NAMES = ("tcal", "through_rain")`.
  4. `tests/test_prms_atmosphere_transp_frost.py:181-188`:
     `test_final_state` compares `transp_on` with `assert_allclose`
     at 1e-5, though `EXACT_NAMES = ("transp_on",)` and the module
     says it is "compared EXACTLY". Harmless for 0/1 values.
  5. `tests/test_prms_atmosphere_transp_frost.py:17-18`: "and the
     pywatershed repo importable at the mpix root"; the file imports
     no pywatershed and its `skipif` checks data files only.
  6. `tests/test_prms_atmosphere_mpi.py:38` (`# the one to_netcdf
     var (mpixarray limit)`) and `tests/test_prms_snow_mpi.py:52`
     (`# the one to_netcdf var`); `tests/test_prms_groundwater_mpi.py:43`
     streams two with the patched mpixarray. One is a choice, not the
     limit.
  7. `tests/test_prms_snow_ab_numpy.py:166`: `pl.Path(tempfile.mkdtemp())
     / "ab.zarr"` is never removed, so each run leaves a store in the
     system temporary directory; `:47` `sys.path.insert(0,
     str(PYWS_ROOT))` runs at import and stays for the session.
     `tmp_path_factory` and a fixture-scoped path change would not.
  8. `tests/test_prms_groundwater_mpi.py:201-202`: `< 731 *
     BUDGET_TOL` holds the record length as a literal; the canopy and
     snow MPI files use a flat `1.0e-9` for the same check.
  9. `tests/test_prms_canopy.py:11-12`: "pptmix is compared as an
     output" (19.5). `tests/test_prms_snow_ab_numpy.py:10`: "a full
     snow season" (19.4).
  10. `tests/test_prms_atmosphere_mpi.py:166` opens the output with
     `xr.open_dataset` inside `with`, where the other MPI files use
     `xr.load_dataset` (`CLAUDE.md`: tests load and close). Closed
     either way.
- Consequence: a reader is misled about what is compared, what the
  MPI input file holds, and what mpixarray allows; item 7 leaves
  files behind and changes `sys.path` for later modules.
- Source: /code-review (items 1-8); the read (9, 10)
- Outcome: open
- At 055b38c: still present: every item is in an unchanged test
  file, at the line given. Item 6: the mpixarray fix for more than
  one streamed output variable is upstream since Nov 20, 2026
  (`CLAUDE.md`, "Known mpixarray limits"), so "mpixarray limit" in
  the two comments is now wrong, not only a choice.
- 2026-12-01: not probed (reading). Item 7's store in the system
  temporary directory was not looked for (outside the repository).

## Code findings of slices 7, 11 and 12: why did no test catch this?

"No test" means no test in the 14 files, by reading.

- 7.1, 7.2: every HRU of drb_2yr and ucb_2yr is land (the table of
  slice 7).
- 7.3, 11.3: the canopy test reads `pk_ice_prev` and `freeh2o_prev`
  from pywatershed's answer files, and the two tests of the pack
  differ only around 2.23e-16. In the chains snow is live but
  compared through the channel only.
- 7.4, 11.1: no test supplies part of a pack or of the interception
  state (17.10).
- 7.5: every `segment_order` comes from `topo_order=` (19.2).
- 7.6: the MPI test puts the channel on a replicated serial grid.
- 7.7: no slope at or below 1e-7 and no nan `mann_n` on drb (values
  not read; the run completes at 1e-10).
- 7.8, 11.6, 12.4: the quirk is pywatershed's; a comparison with it
  cannot catch it.
- 7.9: the hydraulic-geometry test is fed pywatershed's
  `seg_outflow`.
- 7.10, 7.11, 7.12, 11.7, 11.8, 12.9, 12.10: text and style.
- 11.2: drb is at mid-latitudes; a zero row of the solar table needs
  polar night (slice 12).
- 11.4: no test reads `ai` across a restart (17.9).
- 11.5, 12.7: every parameter comes from pywatershed's files, with
  valid values and sizes.
- 12.1: both domains start on 1979-01-01, where day of month and day
  of year are both 1.
- 12.2, 12.3: no kernel units test for the atmosphere (15.8).
- 12.5: every HRU of both domains is north of the equator.
- 12.6: not reached in this slice; no restart test of the frost
  leaves (17.9).
- 12.8: a test of values cannot see it.

## Questions handed to this slice

- 15.3: 19.10, last item.
- 16.11 and 1.6 (two or more terms in one budget component, a mix
  of read-only and writable arrays): groundwater has three inputs
  and two outputs, canopy two inputs and four outputs, snow two
  inputs, three outputs and two storage changes. No test in the
  slice mixes: the single-process tests feed every input from files
  (all read-only), and the chains make every input live (all
  writable). So the `TypingError` of 1.6 is reached by no
  configuration here; it needs a partial chain, such as groundwater
  with runoff live and soil zone from files.
- 16.13 and 3.9 (uneven blocks, int and bool state under MPI): all
  five MPI files run 765 HRUs on 4 ranks. The int and bool state
  that is float64 under MPI (snow's flags, `transp_check`,
  `intcp_transp_on`) is compared only through float outputs:
  `pkwater_equiv` at every step, `iso` and `transp_on` at the last
  step, `intcp_transp_on` not at all. `tests/test_prms_channel_mpi.py:323`
  remains the one MPI check of a write flag (`c0`).
- 16.16: 19.1, last item.
- 17.10, 17.2, 17.9: the slice supplies `gwres_stor` and
  `seg_inflow`, each whole; no state group of a port. No test pins
  the restart flag set of a class.
- 18.4 item 1: 19.1 (all three compared at every step and segment,
  in both modes).

## Checklist T, item by item

- A raise or a branch that no test reaches: 19.10.
- A test that cannot fail: 19.7 (the default, the answers-only
  test), 19.8, 19.5 (`pptmix` on drb), 19.2 in part. Expected values
  from the code under test: none; `test_ccov_hru_pin` restates the
  formula independently (19.6).
- A tolerance looser than the standard in `docs/PORTS.md`: the
  channel (19.1), where the document is wrong. Otherwise the tests
  hold pywatershed's own standard or tighter: 1e-13 groundwater,
  1e-12 canopy, 1e-10 solar tables, 1e-5 atmosphere and hydraulic
  geometry, 1e-3 snow plus the bit-for-bit window, budgets at 1e-12.
- A comparison where nan on both sides passes: every
  `np.testing.assert_allclose` of the slice (its `equal_nan` is True
  by default). The channel and outlier-fraction checks use
  `np.isclose`, which counts nan as a difference; the residual checks
  use `<`, which fails on nan. No test asserts that a compared
  answer is finite; whether any answer file of the slice holds a nan
  was not read.
  - 2026-12-01, by the confirmation run of step 0b
    (`confirm_19_tests_ports_a.py`, env pwpx2): read. The 63 answer
    files named by the answer lists of the 8 files that read answers
    hold no nan and no infinity.
- A comparison of only some output variables, time steps or
  elements: 19.4, 19.5, 19.6; under MPI the last step for most
  variables of every file.
- A serial test with no MPI counterpart where the MPI code differs:
  19.3, 19.5 (`pptmix`), 19.6 (the frost leaf, `ccov_hru`).
- A guard with no test showing that it raises: 19.10.

## Notes for later slices

- Slice 20: 1.6 is reached by a partial chain only (above); do the
  runoff or soil-zone tests feed groundwater or soil zone a mix of
  file and live terms? `tests/test_prms_no_dprst*.py` is where
  PRMSGroundwaterNoDprst is run (19.7).
- Slice 21: hydraulic geometry under MPI is compared on two of five
  variables (`tests/test_prms_stream_temp_mpi.py:59`, 19.8).
- Slice 22: PRMSAtmosphereTranspFrostDyn is run only in
  `tests/test_prms_translate_ag.py:290-342` (atmosphere alone,
  `transp_on` against the oracle); no MPI run.
- Fix phase, runs that settle what this slice did not read:
  - Run `tests/test_prms_snow_ab_numpy.py` with `N_STEPS = 731` and
    see whether bit identity holds through both autumns (19.4).
  - Change `2.0` to `0.0` at `prms_groundwater.py:194` and run the
    slice; expect every test to pass (19.7).
  - Run `tests/test_prms_hydraulic_geometry.py` with Full's
    `_set_depth_params` override removed (19.8).
  - In `tests/test_prms_channel.py`, `snow_disk` mode, pass another
    valid topological order of drb's segments; expect a pass at
    1e-10 (19.1).
  - In `tests/test_prms_channel_mpi.py`, `allgather` the final
    `seg_outflow` and compare the ranks exactly, and compare the
    rank-0 zarr with the serial `snow_live` zarr (19.3).
  - `np.isfinite(...).all()` over the answer files the slice reads
    (checklist item on nan); whether any HRU has `transp_on == 1` on
    1980-12-31 in drb (19.6).
  - Add `assert rank != 0` inside the rank-0 block of one
    `mpi_paths`, under `timeout` (19.9, with 15.13).
