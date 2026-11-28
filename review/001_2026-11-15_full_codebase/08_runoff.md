<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->
**Table of Contents**  *generated with [DocToc](https://github.com/thlorenz/doctoc)*

- [Slice 8: runoff (PRMSRunoffNoDprst, PRMSRunoff, PRMSRunoffAg)](#slice-8-runoff-prmsrunoffnodprst-prmsrunoff-prmsrunoffag)
  - [Findings](#findings)
    - [8.1 A live PRMSCanopy -> PRMSRunoffAg model drops the canopy changeover water](#81-a-live-prmscanopy---prmsrunoffag-model-drops-the-canopy-changeover-water)
    - [8.2 `dprst_comp_ag` lacks the changeover inflow that pywatershed at ba3974b has; its docstring calls the old form verbatim](#82-dprst_comp_ag-lacks-the-changeover-inflow-that-pywatershed-at-ba3974b-has-its-docstring-calls-the-old-form-verbatim)
    - [8.3 PRMSRunoffAg's first-step block is applied on top of supplied `hru_perv`, `hru_frac_perv` and `ag_area`](#83-prmsrunoffags-first-step-block-is-applied-on-top-of-supplied-hru_perv-hru_frac_perv-and-ag_area)
    - [8.4 `imperv_stor` and `hru_impervstor` are both restart variables with no state group](#84-imperv_stor-and-hru_impervstor-are-both-restart-variables-with-no-state-group)
    - [8.5 PRMSRunoffAg's mass budget cannot close on a day `ag_frac` changes](#85-prmsrunoffags-mass-budget-cannot-close-on-a-day-ag_frac-changes)
    - [8.6 A zero pervious or agricultural fraction divides by zero inside the njit helpers](#86-a-zero-pervious-or-agricultural-fraction-divides-by-zero-inside-the-njit-helpers)
    - [8.7 On an HRU that is not LAND, the spill of the open depressions leaves storage and enters no flux](#87-on-an-hru-that-is-not-land-the-spill-of-the-open-depressions-leaves-storage-and-enters-no-flux)
    - [8.8 The module docstring and several comments contradict the code, or describe an earlier pywatershed](#88-the-module-docstring-and-several-comments-contradict-the-code-or-describe-an-earlier-pywatershed)
    - [8.9 PRMSRunoffAg declares a parameter, a derived parameter and an input that no computation uses](#89-prmsrunoffag-declares-a-parameter-a-derived-parameter-and-an-input-that-no-computation-uses)
    - [8.10 `PRMSRunoff.initialize` and the three kernels repeat code that the class structure could share](#810-prmsrunoffinitialize-and-the-three-kernels-repeat-code-that-the-class-structure-could-share)
    - [8.11 `initialize()` loops over HRUs in python](#811-initialize-loops-over-hrus-in-python)
  - [Checklist B, item by item](#checklist-b-item-by-item)
  - [Notes for later slices](#notes-for-later-slices)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->

# Slice 8: runoff (PRMSRunoffNoDprst, PRMSRunoff, PRMSRunoffAg)

- pws_phoenix commit: 9e9948e (branch `review_001`; the commits since
  e33e217 are review commits).
- pywatershed commit: ba3974b (`develop`), confirmed by reading
  `.git/HEAD` and `.git/refs/heads/develop` as text.
- Path: `pws_phoenix/hydrology/prms_runoff.py`
- Checklist: B. Reviewed 2026-11-17.
- Method: `/code-review high` on the file (10 candidates; 9 kept, 1
  already recorded as 3.7, see the checklist section). The command
  did not open pywatershed. Then a read of the file beside its
  pywatershed sources (`pywatershed/hydrology/prms_runoff.py`,
  `prms_runoff_no_dprst.py`, `prms_runoff_ag.py`), with the code
  outside the slice through CodeGraph and text scans:
  `PRMSCanopy._calculate`, `prms_translate/control.py::resolve_classes`,
  `Model._run_initialize_hooks`, `Model._raise_if_partial_state_group`,
  `Model._apply_supplied_state`, the time index under a restart
  (`pws_phoenix/model.py:1342`, `:1692`), and the Ag tests.
- Nothing was run. Every consequence below is from reading.
- Re-checked 2026-11-23 against 055b38c (step 0a of `FIX_PLAN.md`):
  the `At 055b38c:` line under each finding gives the result and the
  line numbers in the merged code. Every other line number in this
  file is from before the merge. What develop changed in
  `prms_runoff.py`: each `initialize()` is now `init_from_params()`
  and `init_state(time)` (2d58f37, 0a94062, 4560ee0);
  `PRMSRunoff` has a new method `_pervious_area_from_params`
  (4560ee0); PRMSRunoffAg computes `ag_area`, `hru_perv` and
  `hru_frac_perv` from the current step's `ag_frac` before its
  kernel, in a new kernel `_areas`, the first-step block of
  `calculate` is gone, the three fields are no longer
  `restart=True`, and `_post_areas` is `_post` (aaa8862); the
  kernels are compiled `parallel=True` (60d4c90). Lines above
  `:1317` hold. Below, the shift differs by region: the core kernel
  +3, the full kernel +34, the Ag declarations +43 to +48, the Ag
  kernel +53. `prms_translate/control.py` and the three Ag test
  files this document cites are unchanged. New test file since the
  review: `tests/test_restart_processes_ag.py`. Result: 6 still
  present as written, 3 still present with a part fixed or changed
  (8.6, 8.8, 8.10), 2 fixed (8.3, 8.5).
  The notes below that name `_post_areas`, the first-step block or
  the three areas as restart variables (the checklist items on
  order of operations, on restart variables and on inactive HRUs,
  and the note for slice 17 on 8.3) describe the code before
  aaa8862.
- Confirmation runs 2026-11-28 (step 0b of `FIX_PLAN.md`,
  `confirm_08_runoff.py`, env pwpx2, on fgr_ag_2yr and three HRUs of
  drb_2yr): the dated line under each finding gives the result. 8.1,
  8.2, 8.4, 8.6 and 8.7 confirmed; the fix of 8.5 holds with rain on
  the changed HRUs. Not as written: the error of 8.6 arrives as a
  `SystemError`. 8.3 and 8.8 to 8.11 are reading, not run.

## Findings

### 8.1 A live PRMSCanopy -> PRMSRunoffAg model drops the canopy changeover water

- Where: `pws_phoenix/hydrology/prms_runoff.py:2432-2435`;
  `pws_phoenix/hydrology/prms_canopy.py:527`, `:532`;
  `pws_phoenix/prms_translate/control.py:223-232`
- Code, runoff:

      # GSFLOW accounting: intcp_changeover IS in net_rain (upstream
      # derives this from the control's executable_desc; the fgr_ag_2yr
      # answers are GSFLOW). A PRMS-mode ag domain would flip this.
      _intcp_changeover_in_net_rain = True

  canopy:

      net_rain[ii] = netrain
      ...
      intcp_changeover[ii] = changeover + extra_water

  the translation layer:

      if ag:
          runoff: type = PRMSRunoffAg
      ...
          "prms_canopy": PRMSCanopy,

- Consequence: with the flag True, `compute_infil`, `compute_infil_ag`
  and `dprst_comp_ag` all skip `intcp_changeover`: they expect it
  inside `net_rain` / `through_rain`. The port's canopy never puts it
  there. So in a model where the canopy is computed (every model
  built by `model_from_control` from a `soilzone_ag` control), the
  changeover water of a season-change day leaves the canopy and
  enters nothing. Neither budget reports it: the canopy counts
  `intcp_changeover` as an output, and runoff sets
  `intcp_changeover_budget[:] = 0.0`. Size: the canopy store times
  the drop in cover density, per HRU, on the days `transp_on`
  changes (plus the store of a bare-soil HRU).
  Why no test catches it: the Ag regression tests feed `net_rain` and
  `intcp_changeover` from the GSFLOW answer files
  (`tests/test_prms_runoff_soilzone_ag.py:35`, `:46`), where the
  changeover is already inside `net_rain`. The only tests with a
  computed canopy and PRMSRunoffAg are
  `tests/test_prms_translate_ag.py:323` (3 days, checks finiteness)
  and the budget, which cannot see a loss between two processes.
  pywatershed: its canopy does not add the changeover to `net_rain`
  either (`pywatershed/hydrology/prms_canopy.py:606` is the only use
  after it is computed), but its flag is an argument and a control
  option that defaults to False
  (`pywatershed/hydrology/prms_runoff_ag.py:149`, `:187-193`); its
  autotests set it True when the answers are GSFLOW. The port's
  comment "upstream derives this from the control's executable_desc"
  describes the autotests, not the package. The flag is a property of
  the canopy and runoff together: either the canopy adds the
  changeover to `net_rain` when it is True, or the flag is False
  whenever the canopy is computed.
- Source: /code-review, confirmed by the read
- Outcome: open
- At 055b38c: still present at `prms_runoff.py:2480-2483`;
  `prms_canopy.py:527`, `:532` and
  `prms_translate/control.py:223-232` hold; the three test lines
  hold (files unchanged). The new
  `tests/test_restart_processes_ag.py` does not name `PRMSCanopy`,
  so it adds no test with a computed canopy. `docs/MAINTENANCE.md`
  now has a runoff entry (`:122-146`, the areas of 8.5), none for
  the flag.
- 2026-11-28, by the confirmation run of step 0b
  (`confirm_08_runoff.py`, env pwpx2): confirmed, on the whole
  fgr_ag_2yr model built by `model_from_control` from `spinup.control`
  (731 days, 612 HRUs; runoff is `PRMSRunoffAg`, the flag is True).
  The canopy's `intcp_changeover` is positive on 219 HRU-days of 7
  days, largest 0.01128 inches, total 5897.29 acre-inches (the same
  total as GSFLOW's answer file). Runoff's `intcp_changeover_budget`
  totals 0. On those HRU-days GSFLOW's `net_rain` exceeds the port
  canopy's `net_rain` by 5897.29 acre-inches in sum: the water is in
  GSFLOW's `net_rain` and in neither `net_rain` nor any other input of
  the port's runoff.

### 8.2 `dprst_comp_ag` lacks the changeover inflow that pywatershed at ba3974b has; its docstring calls the old form verbatim

- Where: `pws_phoenix/hydrology/prms_runoff.py:735-784` (the
  signature, the docstring at `:777-778`, the line at `:784`)
- Code, the port:

      - inflow = through_rain + snowmelt UNCONDITIONALLY (no
        pptmix_nopack / no-snowpack rain logic, no net_rain/availh2o);
      ...
      inflow = through_rain + snowmelt

  pywatershed (`pywatershed/hydrology/prms_runoff_ag.py:1018-1019`,
  `:1052-1057`):

      intcp_changeover,
      intcp_changeover_in_net_rain,
      ...
      inflow = through_rain + snowmelt
      # Canopy changeover water reaches depression storage as in the
      # parent's dprst_comp (via availh2o = intcp_changeover + net_rain);
      # when changeover is in net_rain it is already part of through_rain.
      if not intcp_changeover_in_net_rain:
          inflow = inflow + intcp_changeover

- Consequence: none while the flag is True (8.1): the two give the
  same numbers. With the flag False, which is the fix 8.1 points to
  and what the class comment promises ("A PRMS-mode ag domain would
  flip this"), the port leaves the changeover out of the depression
  inflow. The pervious, agricultural and impervious parts receive it
  (`compute_infil`, `compute_infil_ag`), the budget counts it as an
  input (`intcp_changeover_budget`), so the mass budget is off by
  `intcp_changeover * dprst_frac` on every changeover day.
  `tests/test_kernel_units.py:965-974` runs the Ag kernel with the
  flag False, but compares the kernel only with itself.
- Source: checklist B (order of operations differs from pywatershed)
- Outcome: open
- At 055b38c: still present at `prms_runoff.py:735-784` (holds; the
  docstring line at `:777-778`, the inflow at `:784`). The kernel
  units test of both options is now at
  `tests/test_kernel_units.py:966-982` (`runoff_both_options`).
- 2026-11-28, by the confirmation run of step 0b
  (`confirm_08_runoff.py`, env pwpx2): confirmed. `PRMSRunoffAg` alone
  on fgr_ag_2yr, fed from the answer files as its regression test is,
  with a subclass that sets `_intcp_changeover_in_net_rain = False`:
  the mass residual is above 1e-10 on 114 HRU-days of 7 days (largest
  2.1e-4 inches) and equals `intcp_changeover * dprst_frac` to 1.1e-15
  on every HRU-day of the 731 days. With the flag True the budget
  closes on every day.

### 8.3 PRMSRunoffAg's first-step block is applied on top of supplied `hru_perv`, `hru_frac_perv` and `ag_area`

- Where: `pws_phoenix/hydrology/prms_runoff.py:2445-2462`,
  `:2518-2526` (the three `restart=True` fields, no `state_groups`
  entry), `:2950-2964`; `CLAUDE.md:518-521`
- Code:

      if time.current_index == 0:
          ...
          np.multiply(
              refs["ag_frac"],
              refs["hru_area"],
              out=refs["ag_area"],
          )
          refs["hru_perv"][:] -= refs["ag_area"]
          np.divide(
              refs["hru_perv"],
              refs["hru_area"],
              out=refs["hru_frac_perv"],
          )

- Consequence: the Model accepts every restart variable as supplied
  initial state. On a cold start, a supplied `hru_perv` that already
  has the agricultural area removed (the values of a restart file,
  for example) has it removed a second time; a supplied `ag_area` and
  `hru_frac_perv` are overwritten. Step 0's kernel then runs with a
  pervious area that is too small by `ag_area`. A restart is not
  affected: the time index stays global (`pws_phoenix/model.py:1342`,
  `:1692`), so the block does not run again. `CLAUDE.md` lists three
  first-step blocks that overwrite supplied state (PRMSAtmosphere,
  PRMSSoilzoneAg, StarfitDailyFlowNode); this is a fourth, and the
  only one that applies a change on top of the supplied value instead
  of replacing it. `docs/design_description.md:565-567` says the
  soil zone's block is closed by the init-hook split on branch
  feat_spotpy; whether that branch also moves this block was not
  checked (it is outside this commit).
- Source: /code-review
- Outcome: open
- At 055b38c: fixed by aaa8862 (4560ee0 first made supplied areas
  survive the first step; aaa8862 then removed the block). By
  reading: `calculate` has no `if time.current_index == 0:` block
  and calls `self._areas(...)` every step
  (`prms_runoff.py:3012-3020`); `hru_perv`, `hru_frac_perv` and
  `ag_area` are no longer `restart=True` (comment at `:2489-2490`),
  so they cannot be supplied as initial state. `CLAUDE.md` now
  lists one first-step block that overwrites supplied state
  (StarfitDailyFlowNode's). Test:
  `tests/test_restart_processes_ag.py:251`
  (`test_runoff_ag_supplied_state`); not run here.

### 8.4 `imperv_stor` and `hru_impervstor` are both restart variables with no state group

- Where: `pws_phoenix/hydrology/prms_runoff.py:1250-1279`, `:1373`,
  `:1494`, `:1515`, `:1523-1525`; the dprst group at `:1873-1881`
- Code:

      refs["hru_impervstor_old"][:] = refs["hru_impervstor"]   # advance()
      ...
      if imperv_stor[ii] > 0.0:
          ...
          hru_impervstor[ii] = imperv_stor[ii] * imperv_frac
      ...
      hru_impervstor_change[ii] = (
          hru_impervstor[ii] - hru_impervstor_old[ii]
      )

- Consequence: the same exposure as 7.4. With `imperv_stor` supplied
  alone, `hru_impervstor` stays at `initialize()`'s 0, `advance()`
  copies that to `hru_impervstor_old`, and step 1 reports the whole
  supplied store as a storage gain: the mass budget is off by
  `imperv_stor * hru_percent_imperv` (a raise under
  `control["budget"] = "error"`, a wrong `hru_impervstor_change`
  otherwise). With `hru_impervstor` supplied alone, the value is
  kept for as long as `imperv_stor[ii] > 0.0` is False, because the
  kernel writes `hru_impervstor` only inside that test.
  `PRMSRunoff.state_groups` covers the five depression variables for
  this reason; the impervious pair is in no group, in any of the
  three classes. Here one is exactly the other times a parameter
  (`hru_impervstor = imperv_stor * hru_percent_imperv`), so a group
  or a derivation in the Model after supplied state would both work.
- Source: /code-review
- Outcome: open
- At 055b38c: still present at `prms_runoff.py:1250-1279` (holds),
  `advance` at `:1376`, `:1497`, `:1518`, `:1526-1528`; the dprst
  group at `:1876-1884`. The 0 of `hru_impervstor` is now written
  by `init_state` (`:1364`).
- 2026-11-28, by the confirmation run of step 0b
  (`confirm_08_runoff.py`, env pwpx2): confirmed, on three HRUs of
  drb_2yr. `imperv_stor` = 0.02 supplied alone builds; with
  `control["budget"] = "error"` the first step raises (`PRMSRunoff
  budget imbalanced ... 3 location(s)`); the step-1 residual equals
  `imperv_stor * hru_percent_imperv` on each HRU (1.66e-4, 1.09e-4,
  4.01e-4; 1e-16 without the supplied state). `hru_impervstor` = 0.5
  supplied alone is still 0.5 after three days with no water. Detail
  not in the text: on a day with rain it is overwritten even where the
  day ends with `imperv_stor` 0, because the test `imperv_stor[ii] >
  0.0` is made before the evaporation.

### 8.5 PRMSRunoffAg's mass budget cannot close on a day `ag_frac` changes

- Where: `pws_phoenix/hydrology/prms_runoff.py:2855-2858`,
  `:2928-2936`; the comment at `:2921-2926`
- Code, the kernel (areas of the previous step):

      runoff = runoff + sroff_ag * ag_area[ii]
      ...
      hru_sroffp[ii] = srp * perv_frac
      hru_sroff_ag[ii] = sroff_ag * ag_frac[ii]

  `_post_areas` (areas of this step):

      hru_frac_perv[ii] = hru_perv[ii] / hru_area[ii]
      infil_perv_hru[ii] = infil[ii] * hru_frac_perv[ii]
      infil_ag_hru[ii] = infil_ag[ii] * ag_frac[ii]

- Consequence: `srp + infil` is the water on the pervious part, as a
  depth over that part. The budget multiplies `srp` by the old
  fraction and `infil` by the new one, so on an HRU whose `ag_frac`
  changed the residual is `srp * (old hru_frac_perv - new
  hru_frac_perv)`. Where `ag_area` was 0 and the new `ag_frac` is
  positive, the kernel skips `compute_infil_ag` (`:2764`) and the
  whole agricultural share of the input is missing as well. `sroff`
  is built from the old `ag_area` and `hru_sroff_ag` from the new
  `ag_frac`, so `sroff` is also not the sum of its four parts on that
  day. With `control["budget"] = "error"`, a run with dynamic
  `ag_frac` raises on the first change date that has rain or melt on
  a changed HRU. The lines are pywatershed's
  (`pywatershed/hydrology/prms_runoff_ag.py:826-829`, `:544-550`) and
  the port's comment names the ordering as a kept quirk; it does not
  say what the quirk does to the budget, and
  `docs/design_description.md:540-545` tells users of dynamic
  `ag_frac` that "the budget is the check". No test runs
  PRMSRunoffAg across a change date: the regression and restart
  tests use the static configuration
  (`tests/test_prms_runoff_ag.py:134`), and the dynamic one runs 3
  days (`tests/test_prms_translate_ag.py:327`).
- Source: /code-review, confirmed by the read
- Outcome: open
- At 055b38c: fixed by aaa8862, by reading, as a logged departure
  from pywatershed (`docs/MAINTENANCE.md:122-146`). `_areas`
  (`prms_runoff.py:2949-2970`) writes the three areas from the
  current step's `ag_frac` before the kernel (`:3012-3020`), so the
  kernel (`:2907-2911`) and `_post` (`:2974`) use one step's
  `ag_area`, `hru_frac_perv` and `ag_frac`, and the test `if
  ag_area[ii] > 0.0` (`:2817`) is on the current area. Not shown
  by a run or a test: MAINTENANCE says the 124 HRUs that change on
  the one change date of fgr_ag_2yr are dry, so
  `test_runoff_soilzone_ag_chain_dynamic_ag_frac`
  (`tests/test_restart_processes_ag.py:454`, both budgets in error
  mode) does not reach the case with rain on a changed HRU.
  `docs/design_description.md:929-931` still says "the budget is
  the check".
- 2026-11-28, by the confirmation run of step 0b
  (`confirm_08_runoff.py`, env pwpx2): the case the re-check names as
  reached by no test was run, and the fix holds. `PRMSRunoffAg` on
  fgr_ag_2yr with an `ag_frac` that changes on day 130 (the wettest
  day; rain or melt on all 177 agricultural HRUs), four cases: halved,
  doubled, to zero, from zero. Each runs the 731 days with
  `control["budget"] = "error"` and no raise.

### 8.6 A zero pervious or agricultural fraction divides by zero inside the njit helpers

- Where: `pws_phoenix/hydrology/prms_runoff.py:404`, `:812`, `:844`;
  also `:426`, `:851`
- Code:

      srp = srp - dprst_srp / perv_frac
      ...
      sroff_ag = sroff_ag - dprst_sra / ag_frac
      ...
      open_vol_r = dprst_vol_open / dprst_vol_open_max

- Consequence: numba's default error model raises
  `ZeroDivisionError` on a float division by zero. Three inputs reach
  one:
  - `hru_frac_perv == 0` (an HRU where `hru_percent_imperv +
    dprst_frac`, plus `ag_frac` in the Ag class, equals 1) with
    depressions: `perv_comp` still returns `srp > 0` on a rain day,
    `dprst_srp` is 0, and `:404` is `0.0 / 0.0`.
  - Dynamic `ag_frac`: `ag_area[ii] > 0.0` from the previous step and
    the current `ag_frac[ii] == 0.0` (the HRU leaves agriculture),
    with `sroff_ag > 0`: `:844`.
  - A supplied `dprst_vol_open > 0` on an HRU whose
    `dprst_vol_open_max` is 0 (all depressions closed): `:426`.
    Runoff has no `check_initial_state()`.
  The run stops with an error that names no HRU and no parameter.
  `initialize()` checks `dprst_depth_avg == 0` only. Under MPI the
  raise is on the rank that owns the HRU (3.7). pywatershed has the
  same lines compiled the same way
  (`pywatershed/hydrology/prms_runoff.py:1330`, `:1355`;
  `prms_runoff_ag.py:1085`, `:1118`), so this is its behavior too;
  the port has no comment on it.
- Source: /code-review; checklist B (an upstream quirk kept without a
  comment)
- Outcome: open
- At 055b38c: still present at `prms_runoff.py:404`, `:812`, `:426`,
  `:851` (all hold), for the first and third inputs; the second
  input no longer applies (aaa8862: `ag_area[ii]` is `ag_frac[ii] *
  hru_area[ii]` of the current step, `:2968`, so `sroff_ag > 0`
  with `ag_frac == 0` at `:844` is not reachable). The only check
  is in `init_from_params()` (`:1962-1965`); still no
  `check_initial_state` in the file.
- 2026-11-28, by the confirmation run of step 0b
  (`confirm_08_runoff.py`, env pwpx2): confirmed for the first and
  third inputs, on three HRUs of drb_2yr. `hru_percent_imperv` 0.5
  with `dprst_frac` 0.5 on one HRU (`hru_frac_perv` exactly 0.0)
  builds and stops at step 0; so does a supplied `dprst_vol_open` of
  1.0 on an HRU with `dprst_frac_open` 0. Not as written: the error
  that reaches the caller is `SystemError: CPUDispatcher(<function
  PRMSRunoff._calculate ...>) returned a result with an exception
  set`, with the `ZeroDivisionError: division by zero` as its context
  (the kernel is compiled `parallel=True`). Also: `hru_percent_imperv
  = 1 - dprst_frac` with the HRU's own `dprst_frac` (0.024655) gives
  `hru_frac_perv` -4.6e-17, not 0, and the run completes with no
  error.

### 8.7 On an HRU that is not LAND, the spill of the open depressions leaves storage and enters no flux

- Where: `pws_phoenix/hydrology/prms_runoff.py:2278-2285`,
  `:2848-2856`; the comments at `:1854`, `:2574-2575`
- Code:

      runoff = runoff + dprst_sroff_hru[ii] * hruarea

      # runoff for pervious, impervious, and depression areas
      srunoff = _ZERO_INCHES
      if hru_type[ii] == _LAND:
          runoff = runoff + srp * perv_area + sri * hruarea_imperv
          srunoff = runoff / hruarea

- Consequence: `dprst_comp` runs for every HRU with
  `dprst_area_max > 0`, whatever its type, and removes
  `dprst_sroff_hru` from `dprst_vol_open`. For `hru_type` 2 (lake), 3
  (swale) or 0, `srunoff` stays 0, so that water is in no output of
  the model. The budget closes, because `dprst_sroff_hru` is listed
  as an output; the comment `# sroff = hru_sroffi + hru_sroffp +
  dprst_sroff_hru` is false on those HRUs. The lines are pywatershed's
  (`pywatershed/hydrology/prms_runoff.py:916`, `:922-925`). The
  budget comment at `:1296-1302` records the swale case for the core
  class ("the list closes there too"); nothing records this one.
  Latent: every HRU of every domain pws_phoenix uses is LAND (the
  table in slice 7).
- Source: checklist B (an upstream quirk kept without a comment)
- Outcome: open
- At 055b38c: still present at `prms_runoff.py:2312-2319`,
  `:2901-2909`; the comments at `:1857`, `:2617-2618`; `:1296-1302`
  holds.
- 2026-11-28, by the confirmation run of step 0b
  (`confirm_08_runoff.py`, env pwpx2): confirmed, with a condition not
  in the text. One of three drb_2yr HRUs set to `hru_type` 2, 3 or 0,
  open depressions supplied full, `control["budget"] = "error"`: over
  731 days `dprst_sroff_hru` sums to 7.3e-4 inches, `sroff` to 0, and
  the budget closes (as LAND: 7.86 and 16.99). From a cold start the
  same HRU spills nothing in 731 days: without runoff from the
  pervious part its depressions do not reach the spill threshold.

### 8.8 The module docstring and several comments contradict the code, or describe an earlier pywatershed

- Where: `pws_phoenix/hydrology/prms_runoff.py:4`, `:46-57`,
  `:105-109`, `:560-562`, `:1007`, `:2432-2434`
- Code:

      PRMSRunoffNoDprst + PRMSRunoff: PRMS surface runoff, ported from

      - Budget / ConservativeProcess (backlogged); adapters; restart;

      - Hardwired-off upstream paths, kept hardwired: cascades, frozen
        ground, glaciers, water use.
      - ``intcp_changeover_in_net_rain`` (GSFLOW/PRMS-6 accounting): fixed
        False (pywatershed default; module constant, compile-time).

      # staticmethods verbatim (prms_runoff_ag.py; scalar in/out; function
      # args and the intcp flag dropped per port convention)

      description="HRU type (HruType enum; LAND = 1, LAKE = 2)",

- Consequence, text only:
  - The title omits PRMSRunoffAg.
  - "Budget ... (backlogged); ... restart" as not ported: the file
    declares `budgets = {"mass": ...}` three times and `restart=True`
    on ten fields (the same wording as 7.10).
  - The flag "fixed False ... compile-time": `:105-109` calls it a
    runtime argument, and PRMSRunoffAg passes True.
  - "the intcp flag dropped": `compute_infil_ag` takes the flag and
    tests it at `:645`.
  - "cascades" as hardwired off upstream: at ba3974b the cascade path
    of the kernel is live (`ncascade_hru_active`,
    `pywatershed/hydrology/prms_runoff.py:777-782`, `:927-952`,
    `:1058-1077`), used by
    `pywatershed/hydrology/prms_runoff_cascades_no_dprst.py`. The
    port has no cascade code, which is the known backlog; the
    sentence gives the wrong reason.
  - `hru_type`: the enum also has INACTIVE = 0 and SWALE = 3
    (`pywatershed/constants.py:133-136`), and the kernel's `== _LAND`
    test treats all three others alike.
  - The comment at `:2432-2434` (see 8.1) and the docstring of
    `dprst_comp_ag` (see 8.2).
- Source: /code-review, extended by the read
- Outcome: open
- At 055b38c: still present at `prms_runoff.py:4`, `:46-57`,
  `:105-109`, `:560-562`, `:1007` (all hold; `:53` now names
  `init_from_params()`), `:645` (holds), `:2480-2482`. One detail
  changed: `restart=True` is now on seven fields, not ten (aaa8862
  removed it from the three Ag areas).

### 8.9 PRMSRunoffAg declares a parameter, a derived parameter and an input that no computation uses

- Where: `pws_phoenix/hydrology/prms_runoff.py:2472-2489`,
  `:2500-2507`, `:566-580`, `:2426-2427`
- Code:

      ag_soil_rechr_max = DataArrayMeta(
          kind="parameter_internal",
          ...
          description="Ag recharge-zone maximum storage [inches] "
          "(in upstream kernel signatures but unused)",

      ag_soil_rechr_prev is in upstream's signature but unused."""

      Deliberately NOT ported: ``sat_threshold`` (declared upstream,
      never used by its kernel); ...

- Consequence: two porting rules meet here. "Not ported: ... unused
  declared parameters" drops `sat_threshold`; "scalar helper
  functions stay separate njit functions with verbatim signatures"
  keeps `ag_soil_rechr_max_frac`, `ag_soil_rechr_max` and the input
  `ag_soil_rechr_prev`. The class applies each rule to part of the
  same case. A user must supply a parameter and wire an input that
  change no output, and each costs an `(nhru,)` array. No rule says
  which of the two wins.
- Source: /code-review
- Outcome: open
- At 055b38c: still present at `prms_runoff.py:2516-2533`,
  `:2544-2551`, `:566-580` (holds), `:2474-2475`.

### 8.10 `PRMSRunoff.initialize` and the three kernels repeat code that the class structure could share

- Where: `pws_phoenix/hydrology/prms_runoff.py:1327-1365` and
  `:1895-1991`; `:1373` and `:2077`; `:1493-1517`, `:2288-2312`,
  `:2861-2885`; `:1969`, `:1987`, `:2002`
- Code:

      refs["hru_impervstor_old"][:] = refs["hru_impervstor"]
      refs["dprst_stor_hru_old"][:] = refs["dprst_stor_hru"]

      dprst_clos_flag = False
      ...
              if dprst_area_clos_max[ii] > 0.0:
                  dprst_clos_flag = True
      ...
      del dprst_clos_flag

- Consequence: `PRMSRunoff.initialize` copies the 13-name zero list
  and the impervious half of the basin loop from the core class
  instead of calling `super().initialize()` (PRMSRunoffAg does call
  it); `advance` repeats the core's line instead of calling
  `super().advance()`. The 25-line impervious-evaporation block is
  written three times, with the same order of operations, and could
  be one njit helper beside `imperv_et`. `dprst_clos_flag` is set and
  deleted without being read. A fix to the impervious block (8.4, for
  example) has to be made three times. Cleanup only.
- Source: /code-review
- Outcome: open
- At 055b38c: still present; the copy of the 13-name zero list
  fixed by 4560ee0 (`PRMSRunoff.init_state` calls
  `super().init_state(time)`, `prms_runoff.py:2016`). Still there:
  `PRMSRunoff.init_from_params` (`:1890-1981`) does not call the
  core's and repeats its impervious lines (`:1932-1933` beside
  `:1343-1344`); `advance` (`:2111` beside `:1376`); the
  impervious-evaporation block three times (`:1496-1520`,
  `:2322-2346`, `:2914-2938`); `dprst_clos_flag` (`:1929`, `:1945`,
  `:1958`). New since the merge: the pervious area is now computed
  in three places, each with its own arithmetic: the core's loop
  (`:1342-1348`), `_pervious_area_from_params` (`:2000-2009`) and
  PRMSRunoffAg's `_areas` (`:2949-2970`).

### 8.11 `initialize()` loops over HRUs in python

- Where: `pws_phoenix/hydrology/prms_runoff.py:1357`, `:1970`,
  `:2004`; the docstring at `:1888-1889`
- Code:

      """basin_init + dprst_init verbatim (init-time loops; perf
      irrelevant). ...
      for ii in range(nhru):
          harea = hru_area[ii]

- Consequence: each iteration reads and writes a few dozen numpy
  scalars. That is nothing on 765 HRUs. At the 350,000-HRU goal the
  two loops of `PRMSRunoff.initialize` are of the order of seconds
  per model build (not measured). The loops have no dependence
  between HRUs, so one njit function would keep the order of
  operations per element. Not a correctness finding.
- Source: /code-review
- Outcome: open
- At 055b38c: still present; the python loops over HRUs are at
  `prms_runoff.py:1340` (core `init_from_params`), `:1930` and
  `:1960` (`PRMSRunoff.init_from_params`), `:2000`
  (`_pervious_area_from_params`, a loop 4560ee0 added) and `:2057`
  (`PRMSRunoff.init_state`); the docstring is at `:1891-1892`. New
  since the merge: `Model.set_parameters()` runs
  `init_from_params()` over all processes again
  (`model.py:1442`), so the first four loops now run once per
  parameter change, not once per build.

## Checklist B, item by item

- Order of operations per element:
  - `perv_comp`, `check_capacity`, `imperv_et`, `ag_comp`,
    `check_capacity_ag`: match line for line (the hardwired
    `smidx_module = True` branch is folded).
  - `compute_infil`: matches with the cascade block removed
    (`avail_water` starts at 0, as upstream's `else`).
  - `dprst_comp`: matches. `if pptmix_nopack:` is written
    `!= 0`. The explicit zeros for `dprst_vol_open_frac` and
    `dprst_vol_frac` (`:524-529`) replace locals that upstream leaves
    undefined on one path; commented.
  - `compute_infil_ag`: matches, including the rain-on-snow test that
    ignores the flag (hand-off file, C5).
  - `dprst_comp_ag`: differs, 8.2. The rest matches, including the
    duplicated `min()` and the three differences from `dprst_comp`
    that the docstring lists.
  - The core kernel and the full kernel: match `_calculate_numpy`
    with `dprst_flag` False / True, and the post-kernel array lines.
  - The Ag kernel and `_post_areas`: match `_calculate_numpy_ag`,
    `_update_ag_areas` and the lines after it. The port loops with
    `numba.prange`; upstream's Ag kernel uses a plain `range` (no
    HRU depends on another, so the result is the same).
  - `initialize()`: matches `basin_init` and `dprst_init` with the
    flag assignments folded. Upstream's Ag class runs both at step 0
    inside `_calculate`; the port runs them in `initialize()` and
    only the carve-out at step 0 (8.3).
- A kernel that allocates per step, returns a value, or uses
  fastmath: none. Upstream allocates `soil_moist_prev` and
  `hru_horton_cascflow` per step; the port has scalars. The helpers
  return scalars (pywatershed's signatures). The first-step block of
  the Ag `calculate` writes with `out=` and `[:] -=`.
- A frozen parameter that is edited: none. The unported zeroing of
  `dprst_seep_rate_clos` and `va_clos_exp` is argued in a comment
  (`:1994-2001`); checked: every use of the two in the three kernels
  is under `dprst_area_clos_max > 0.0`, and the one in `initialize()`
  under `dprst_vol_clos[ii] > 0.0`, which is `dprst_frac_init *
  dprst_area_clos_max * dprst_depth_avg`. In PRMSRunoffAg the
  redeclared `hru_perv` / `hru_frac_perv` are variables, not frozen.
- A float field without units: none.
- A budget missing a term: none against pywatershed's three lists.
  8.5 and 8.7 are about what the lists do with upstream's ordering
  and with HRUs that are not LAND.
- An upstream quirk kept without a comment: 8.6, 8.7; the budget
  half of 8.5.
- A departure not logged in `docs/MAINTENANCE.md`: 8.1 (the flag
  hardwired True where upstream defaults to False) and 8.2. The
  ledger has no runoff entry.
- A restart variable missing from the declarations: none. Upstream's
  lists are `imperv_stor`, `hru_impervstor`, and for the full class
  `dprst_stor_hru`, `dprst_area_open`, `dprst_area_clos`,
  `dprst_vol_open`, `dprst_vol_clos`, `dprst_vol_thres_open`. The
  port has all but `dprst_vol_thres_open`, which it derives in
  `initialize()` from parameters. PRMSRunoffAg adds `hru_perv`,
  `hru_frac_perv` and `ag_area`, which upstream recomputes at step 0
  of every run; the port's reason (`:2441-2444`) holds for dynamic
  `ag_frac`.
- Already recorded, from /code-review: the raise in
  `PRMSRunoff.initialize` (`:2005-2009`) is on one rank alone under
  MPI. 3.7 lists these lines.
- Inactive HRUs (not a finding, per the note of slice 7): upstream's
  core and full kernels loop over the active HRUs
  (`for k in prange(nactive_hrus): i = hru_route_order[k] - 1`,
  `pywatershed/hydrology/prms_runoff.py:789-794`) after
  `_mask_inactive_hrus()`; upstream's Ag kernel loops over all HRUs
  (`prms_runoff_ag.py:667`). The port computes every HRU. An HRU with
  `hru_type == 0` is handled like a swale: no runoff, all water to
  `infil`, depression and impervious storage active. The feature
  will need the mask in all three kernels and in `_post_areas`, and
  a decision for the Ag kernel, where upstream itself does not skip.
- The marker `# units-test: unreachable` at `:470`, `:483`, `:895`,
  `:908`, `:965` has its reason in the comment lines above it, not in
  the `(<reason>)` form that `CLAUDE.md` gives. The harness matches
  the prefix only (`tests/kernel_units.py:102`), so the tests are not
  affected. The reason at `:963-964` ("initialize() rejects
  dprst_depth_avg == 0") does not cover a negative or nan
  `dprst_depth_avg`, which also reaches the line.

## Notes for later slices

- Slice 9, 10: the soil zones read `infil_hru` or `infil` /
  `infil_ag`, `sroff`, `hru_impervevap`, `dprst_evap_hru`; check what
  they do on a changeover day (8.1) and on an `ag_frac` change day
  (8.5: PRMSSoilzoneAg has its own area update, and the two classes
  must agree on which step's areas a depth is over).
- Slice 12 (or the fix of 8.1): the flag belongs to the canopy and
  runoff together. GSFLOW's canopy adds the changeover to the
  throughfall; the port's canopy has no such option.
- Slice 14: `resolve_classes` selects PRMSRunoffAg for every
  `soilzone_ag` control and has no way to pass the flag (8.1); it
  does not read `executable_desc`.
- Slice 15: the Ag kernel units test runs the flag False
  (`tests/test_kernel_units.py:965-974`) on a `dprst_comp_ag` that
  is not upstream's for that case (8.2). The runoff test data has a
  lake HRU (`:914`) but no check on where the depression spill goes
  (8.7).
- Slice 17: no supplied-state test gives runoff `imperv_stor` alone
  (8.4) or PRMSRunoffAg its areas on a cold start (8.3).
- Slice 20: `coverage_serial.txt:91` shows the closed-depression half
  of `PRMSRunoff.initialize` run by no serial test (`:1987`, `:2036`,
  `:2038`, `:2045`, `:2048-2059`), the raise at `:2007` never
  reached, and in the helpers the branches `210->224` (changeover
  with the flag False on a non-LAND HRU), `396->400`, `410->414`,
  `804->808`, `818->822`, `836->840` (runoff into depressions with no
  open area). No test has `hru_frac_perv == 0` (8.6), an HRU that is
  not LAND in a regression (8.7), or PRMSRunoffAg across an `ag_frac`
  change date (8.5). The Ag regressions take `net_rain` from GSFLOW
  files (8.1).
  2026-11-27, by the coverage run of step 0b: confirmed. In
  `coverage_serial_055b38c.txt` the closed half of the starting
  volumes (`prms_runoff.py:1945`, `:2070`, `:2072`, `:2079`,
  `:2082-2093`) and the raise `:1963` are missed, and the six
  helper branches are still not taken, at the same numbers. The
  report without the units tests (`coverage_run1_055b38c.txt`)
  shows 109 statements of this file that only the units tests run,
  and `:3027` is run by nothing. The detail is under 20.2 and
  20.12.
- Fix phase, runs that confirm before fixing: the full fgr_ag_2yr
  model from its control, comparing the sum of the canopy's
  `intcp_changeover` with what runoff receives (8.1); PRMSRunoffAg on
  the analysis configuration across Jan 1 with `control["budget"] =
  "error"` (8.5); a one-HRU runoff Model with `hru_percent_imperv +
  dprst_frac == 1` and rain (8.6); a runoff Model with `imperv_stor`
  supplied alone and `control["budget"] = "error"` (8.4).
