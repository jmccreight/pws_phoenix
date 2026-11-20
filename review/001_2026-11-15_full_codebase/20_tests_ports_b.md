<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->
**Table of Contents**  *generated with [DocToc](https://github.com/thlorenz/doctoc)*

- [Slice 20: the port tests, part B](#slice-20-the-port-tests-part-b)
  - [Findings](#findings)
    - [20.1 PRMSRunoffAg is never compared with answers across an `ag_frac` change; the coupled Ag pair runs only with a static `ag_frac`](#201-prmsrunoffag-is-never-compared-with-answers-across-an-ag_frac-change-the-coupled-ag-pair-runs-only-with-a-static-ag_frac)
    - [20.2 On both regression domains the closed depressions, the preferential-flow reservoir and dunnian flow are zero, so their variables are compared zero against zero, and the soil zone's in-place edit of `sroff` reaches no answer](#202-on-both-regression-domains-the-closed-depressions-the-preferential-flow-reservoir-and-dunnian-flow-are-zero-so-their-variables-are-compared-zero-against-zero-and-the-soil-zones-in-place-edit-of-sroff-reaches-no-answer)
    - [20.3 The Ag soil-zone tests compare 11 soil-zone variables on non-ag HRUs only; pywatershed's file comparison of the same variables has no mask](#203-the-ag-soil-zone-tests-compare-11-soil-zone-variables-on-non-ag-hrus-only-pywatersheds-file-comparison-of-the-same-variables-has-no-mask)
    - [20.4 The live Ag chain compares 38 of the soil zone's 55 answer variables; the two back-edge copies into runoff are not among them](#204-the-live-ag-chain-compares-38-of-the-soil-zones-55-answer-variables-the-two-back-edge-copies-into-runoff-are-not-among-them)
    - [20.5 Under MPI one variable is compared at every step, the rest at the last step; the geometry each rank derives in `initialize()` is compared by no MPI test, and four classes of the slice have no MPI test](#205-under-mpi-one-variable-is-compared-at-every-step-the-rest-at-the-last-step-the-geometry-each-rank-derives-in-initialize-is-compared-by-no-mpi-test-and-four-classes-of-the-slice-have-no-mpi-test)
    - [20.6 Restart variables with no answer file are compared nowhere; the NoDprst groundwater runs supply `gwres_stor`](#206-restart-variables-with-no-answer-file-are-compared-nowhere-the-nodprst-groundwater-runs-supply-gwres_stor)
    - [20.7 `test_iteration_ran` asserts two things that always hold](#207-test_iteration_ran-asserts-two-things-that-always-hold)
    - [20.8 The two dunnian tests check the model's last step, not the data at every step](#208-the-two-dunnian-tests-check-the-models-last-step-not-the-data-at-every-step)
    - [20.9 Two of the three parametrizations of `test_static_init_quantities` assert nothing](#209-two-of-the-three-parametrizations-of-test_static_init_quantities-assert-nothing)
    - [20.10 The ObsET test leaves out five change variables on all 731 days; the change date is one day](#2010-the-obset-test-leaves-out-five-change-variables-on-all-731-days-the-change-date-is-one-day)
    - [20.11 In the four MPI files a raise on rank 0 while it writes the input file leaves ranks 1-3 in `comm.Barrier()`](#2011-in-the-four-mpi-files-a-raise-on-rank-0-while-it-writes-the-input-file-leaves-ranks-1-3-in-commbarrier)
    - [20.12 Guards and branches with no test](#2012-guards-and-branches-with-no-test)
    - [20.13 Comments and docstrings that do not match the code, conventions, side effects](#2013-comments-and-docstrings-that-do-not-match-the-code-conventions-side-effects)
  - [Code findings of slices 7-10: why did no test catch this?](#code-findings-of-slices-7-10-why-did-no-test-catch-this)
  - [Questions handed to this slice](#questions-handed-to-this-slice)
  - [Checklist T, item by item](#checklist-t-item-by-item)
  - [Notes for later slices](#notes-for-later-slices)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->

# Slice 20: the port tests, part B

- pws_phoenix commit: aba38c8 (branch `review_001`; read from
  `.git/HEAD` and `.git/refs/heads/review_001` as text). The commits
  since e33e217 are review commits, so the code lines of
  `coverage_serial.txt` still apply. The 12 files total 3,023 lines,
  as in the plan.
- pywatershed commit: ba3974b (`develop`), confirmed by reading
  `.git/HEAD` and `.git/refs/heads/develop` as text. Read for
  comparison: its autotests and the dates of the fgr_ag_2yr control
  and dynamic-parameter files.
- Paths (under `tests/`): `test_prms_runoff.py` (215),
  `test_prms_runoff_mpi.py` (212), `test_prms_runoff_ag.py` (233),
  `test_prms_runoff_ag_mpi.py` (205), `test_prms_runoff_soilzone_ag.py`
  (274), `test_prms_no_dprst.py` (376), `test_prms_no_dprst_parity.py`
  (242), `test_prms_soilzone.py` (229), `test_prms_soilzone_mpi.py`
  (203), `test_prms_soilzone_ag.py` (301), `test_prms_soilzone_ag_mpi.py`
  (213), `test_prms_soilzone_ag_obs_et.py` (320)
- Checklist: T. Covers code slices 7-10. Reviewed 2026-11-19.
- Method: `/code-review high` on the 12 files (10 candidates: 9 kept,
  in 20.4, 20.5, 20.7-20.9, 20.11, 20.13; 1 refuted, below). Added by
  the read: 20.1-20.3, 20.6, 20.10, 20.12, and the `docs/PORTS.md` row
  in 20.1. Then
  every file of the slice, whole, against checklist T.
  - Refuted: "`np.clip(idx, 0, ...)` in `_dynamic_ag_frac` gives days
    before the first file date the first record, unlike upstream"
    (`tests/test_prms_soilzone_ag_obs_et.py:187`). pywatershed's
    `AdapterDynamicParameter._find_date_index` starts at
    `best_index = 0` too (`pywatershed/base/adapter.py:219`), and the
    run starts on the file's first date (both fgr_ag_2yr controls run
    2000-01-01 to 2001-12-31; `dyn_ag_frac.param` has one record each
    Jan 1, 2000-2020). The clip never acts.
  - Outside the slice, through CodeGraph and direct reads:
    `pws_phoenix/hydrology/prms_runoff.py:1303-1313`, `:1851-1881`,
    `:1975-2070`, `:2435-2530`, `:2553-2590`;
    `pws_phoenix/hydrology/prms_soilzone_ag.py:405-440`, `:680-712`,
    `:930-945`, `:1954-1962`, `:2121-2180`; `pws_phoenix/data_io.py:48-95`;
    `pws_phoenix/budget.py:56-63`, `:139-158`; `pws_phoenix/model.py:515-553`;
    the `restart=True` declarations of `prms_runoff.py`,
    `prms_soilzone.py`, `prms_soilzone_ag.py` (text scans);
    `docs/PORTS.md:68-80`, `:129`;
    `tests/test_prms_translate_ag.py:1-40`.
  - pywatershed: `autotest/test_prms_runoff.py:15`, `:55-125`;
    `test_prms_runoff_ag.py:15-100`; `test_prms_soilzone.py:18`,
    `:80-130`; `test_prms_soilzone_ag.py:45-115`, `:225-262`,
    `:328-437`; `utils_compare.py:227-267`;
    `base/adapter.py:195-229`; the file lists of
    `test_data/drb_2yr/output{,_no_dprst}/` and
    `test_data/fgr_ag_2yr/output_{spinup,analysis}/`;
    `test_data/fgr_ag_2yr/{analysis,spinup}.control` (dates),
    `dyn_ag_frac.param` (dates).
  - Before the review: `coverage_serial.txt` (the rows of the slice's
    code); the findings files of slices 7-10 (headings, questions,
    notes); 1.6, 10.5, and the notes for slice 20 at the end of the
    file of slice 19.
- Run: the eight serial files in env pwpx2, with `--error-for-skips`:
  32 passed in 24.5 s. The four MPI files were not run. No test was
  changed to see whether it then fails, and no data value was read: a
  finding that depends on one says so and names the run that would
  settle it (the last section).

Every process of the slice is compared with pywatershed's answers at
every step and on every HRU, at or tighter than pywatershed's own
tolerance, for every variable that has an answer file, with the
exceptions listed below. The NoDprst classes are pinned bit for bit
to the full classes with depressions turned off by data. The gaps are
of another kind: on drb_2yr and fgr_ag_2yr whole parts of the physics
are zero, so the answers they are compared with are zero too (20.2);
and the Ag pair is run only with a static `ag_frac` (20.1). The
findings are ordered by consequence: first the paths no answer
reaches (20.1, 20.2), then the HRUs and variables left out (20.3-20.6),
then tests that cannot fail (20.7-20.9), a hang (20.11), untested
guards (20.12) and the text (20.13).

## Findings

### 20.1 PRMSRunoffAg is never compared with answers across an `ag_frac` change; the coupled Ag pair runs only with a static `ag_frac`

- Where: `tests/test_prms_runoff_ag.py:4`, `:134-143`;
  `tests/test_prms_runoff_ag_mpi.py:3-4`, `:112-119`;
  `tests/test_prms_runoff_soilzone_ag.py:3`, `:198-205`;
  `docs/PORTS.md:78`; `tests/test_prms_translate_ag.py:17-22`
- Code:

      # spinup: STATIC ag_frac (no dyn_ag_frac_flag in its control) --
      # constant in time from the domain's 1-D ag_frac_static.nc

      | PRMSRunoffAg | `hydrology/prms_runoff.py` | 1e-5 + exceptions (...) | Additive extension of PRMSRunoff; dynamic ag_frac; serial + 4-rank MPI |

      the ag process physics is already pinned at 1e-5 by the
      disk-driven tests in test_prms_*_ag*.py).

- Consequence:
  - The three runoff Ag tests (serial, MPI, the chain) all tile
    `ag_frac_static.nc` over time. `PRMSRunoffAg._post_areas`, the
    per-step area update, then writes the same areas every day, and
    the restart variables `hru_perv`, `hru_frac_perv` and `ag_area`
    never change after step 0. The one dynamic run,
    `tests/test_prms_soilzone_ag_obs_et.py`, has no runoff.
  - That is why no test caught 8.5 (the runoff Ag budget cannot close
    on a day `ag_frac` changes; every test runs `budget = "error"`) or
    10.1 (the shared `ag_area` that runoff overwrites before the soil
    zone reads it as the previous step's area).
  - The `docs/PORTS.md` row says "dynamic ag_frac"; the translation
    test's docstring relies on the disk-driven tests for the ag
    physics. Neither holds for runoff.
  - The analysis answers needed for a disk-driven runoff Ag run with
    the dynamic `ag_frac` exist: `test_data/fgr_ag_2yr/output_analysis/`
    holds every runoff answer file the spinup test reads and the 16
    disk inputs. The run has one change date, 2001-01-01 (step 366).
- Source: the read; `docs/PORTS.md`
- Outcome: open

### 20.2 On both regression domains the closed depressions, the preferential-flow reservoir and dunnian flow are zero, so their variables are compared zero against zero, and the soil zone's in-place edit of `sroff` reaches no answer

- Where: `pws_phoenix/hydrology/prms_runoff.py:1986-1987`;
  `coverage_serial.txt:91`, `:93`, `:94`;
  `tests/test_prms_soilzone.py:10-12`, `:207-211`;
  `tests/test_prms_runoff_soilzone_ag.py:270-274`;
  `tests/test_prms_soilzone_ag.py:16-17`
- Code:

      if dprst_area_clos_max[ii] > 0.0:
          dprst_clos_flag = True                    # :1987, never run

      sroff / sroff_vol are MUTABLE inputs (dunnian flow added in place);
      comparing them here would be tautological (upstream's own comment) --
      and on drb dunnian is identically zero (sat_threshold >= 999).

- Consequence:
  - Closed depressions: `:1987` runs in no serial test, so no HRU of
    drb_2yr or fgr_ag_2yr has `dprst_area_clos_max > 0`. The answers
    for `dprst_vol_clos`, `dprst_vol_clos_frac`, `dprst_area_clos` and
    `dprst_area_clos_max` are zero, and so is every closed-depression
    term inside `dprst_seep_hru`, `dprst_evap_hru` and
    `dprst_stor_hru`. The closed half of `initialize()` (`:2047-2059`)
    and of the kernels is compared with pywatershed by no test.
  - Preferential flow: `pref_flow_den` is zero on both domains (notes
    of slices 9 and 10; the comment at `prms_soilzone_ag.py:937`).
    `pref_flow`, `pref_flow_in`, `pref_flow_infil`, `pref_flow_stor`,
    `pref_flow_stor_change`, `pref_flow_stor_prev`, `pref_flow_thrsh`,
    `pref_flow_max` are compared at every step in four files, against
    zeros. Only the kernel units test runs the reservoir, and it
    compares the kernel with itself (15.3).
  - Dunnian flow: `sat_threshold >= 999` on both domains, so
    `dunnian_flow` is zero and the soil zone's addition to the mutable
    `sroff` / `sroff_vol` adds zero. `sroff` is not compared after the
    soil zone in any test of the slice; with dunnian zero a comparison
    could not fail anyway. pywatershed's own runoff tests skip a
    domain with `sat_threshold < 999` (`test_prms_runoff.py:63-67`,
    `test_prms_runoff_ag.py:68-72`); its soil-zone test has no such
    skip and runs on every domain without cascades. Whether any other
    domain in `test_data/` has `sat_threshold < 999`, or closed
    depressions, or `pref_flow_den > 0`, was not read.
  - This is why no test caught 9.1, 9.3 (path 1), 9.5, 10.2 and 10.3.
- Source: coverage; the read
- Outcome: open

### 20.3 The Ag soil-zone tests compare 11 soil-zone variables on non-ag HRUs only; pywatershed's file comparison of the same variables has no mask

- Where: `tests/test_prms_soilzone_ag.py:11-14`, `:108-121`, `:242-244`;
  `tests/test_prms_soilzone_ag_obs_et.py:115-125`, `:269-276`;
  `tests/test_prms_runoff_soilzone_ag.py:119-131`, `:259-261`;
  `tests/test_prms_soilzone_ag_mpi.py:52-65`; pywatershed
  `autotest/test_prms_soilzone_ag.py:45-46`, `:328-350`, `:411-437`
- Code, the port:

      Masking mirrors upstream's EFFECTIVE behavior: the listed
      pervious-zone variables are compared only on NON-ag HRUs (upstream's
      mask_dict; ...)

  pywatershed:

      do_compare_output_files = True
      do_compare_in_memory = True
      ...
                  mask_dict[vv] = not_ag_mask      # in-memory comparison
      ...
          compare_netcdfs(
              vars_with_answers, nc_output_dir, output_dir,
              atol=default_atol, rtol=default_rtol,
              var_tolerances=var_tolerances, verbose=True,
          )                                        # no mask

- Consequence:
  - pywatershed runs both comparisons; the second compares
    `soil_moist`, `soil_rechr`, `soil_lower`, `soil_moist_tot`,
    `perv_actet`, `potet_rechr`, `potet_lower`, `cap_infil_tot`,
    `cap_waterin` on every HRU. Its effective standard is the
    unmasked one. On the ag HRUs of fgr_ag_2yr (`ag_frac > 0`) the
    port's serial tests compare these variables on no day.
  - `tests/test_prms_soilzone_ag_mpi.py` compares `soil_moist` and
    `soil_rechr` on every HRU, at the last step, with no mask; if the
    MPI sweep passes, the two agree on ag HRUs on that day. Whether the
    mask hides any difference on other days was not run.
  - In the chain (`tests/test_prms_runoff_soilzone_ag.py`), the soil
    zone feeds `soil_lower_prev` and `soil_rechr_prev` back to runoff
    on every HRU, ag HRUs included; on ag HRUs they are compared
    nowhere (20.4).
- Source: checklist T (only some elements); the pywatershed autotest
  read
- Outcome: open

### 20.4 The live Ag chain compares 38 of the soil zone's 55 answer variables; the two back-edge copies into runoff are not among them

- Where: `tests/test_prms_runoff_soilzone_ag.py:7-9`, `:14-16`,
  `:79-131`
- Code:

      soilzone_ag's soil_lower_prev / soil_rechr_prev /
      ag_soil_moist_prev / ag_soil_rechr_prev feed BACK to runoff_ag
      ...
      Both processes' outputs are validated against the spinup answers

- Consequence:
  - Compared by `tests/test_prms_soilzone_ag.py` and not here, though
    the answer files exist: `ag_hortonian`, `ag_potet_lower`,
    `ag_potet_rechr`, `ag_soil_saturated`, `potet_lower`,
    `potet_rechr`, `pref_flow`, `pref_flow_in`, `pref_flow_infil`,
    `pref_flow_stor_change`, `pref_flow_stor_prev`, `slow_stor_prev`,
    `soil_lower_change`, `soil_lower_prev`, `soil_rechr_change`,
    `soil_rechr_prev`, `soil_saturated`.
  - `soil_lower_prev` and `soil_rechr_prev` are the two non-ag
    back-edges the docstring names. The values that reach runoff are
    seen only through runoff's outputs at 1e-5, and `soil_lower`,
    `soil_rechr` themselves only on non-ag HRUs (20.3). A back-edge
    that is one step late on an ag HRU shows nowhere directly.
  - Four `NOT_AG_ONLY_NAMES` entries (`soil_rechr_change`,
    `soil_lower_change`, `potet_rechr`, `potet_lower`) are never
    compared in this file.
  - The runoff side compares the same 24 variables as
    `tests/test_prms_runoff_ag.py`; no `STATIC_ANSWER_NAMES`, no
    budget residual check beyond `budget = "error"` in the run.
- Source: /code-review, completed by the read
- Outcome: open

### 20.5 Under MPI one variable is compared at every step, the rest at the last step; the geometry each rank derives in `initialize()` is compared by no MPI test, and four classes of the slice have no MPI test

- Where: `tests/test_prms_runoff_mpi.py:7-12`, `:59-69`, `:166-173`;
  `tests/test_prms_runoff_ag_mpi.py:53-63`;
  `tests/test_prms_soilzone_mpi.py:10-12`, `:50-62`;
  `tests/test_prms_soilzone_ag_mpi.py:9-12`, `:51-65`;
  `pws_phoenix/hydrology/prms_soilzone_ag.py:934-942`
- Code:

      PRMSRunoff's initialize()
      (basin_init/dprst_init) is purely per-element, so each rank derives
      its own rows' geometry -- a first: ...

      self._pref_flow_flag = bool((pref_flow_den > 0.0).any())

- Consequence:
  - Every step: `sroff` (runoff, runoff Ag), `ssres_flow` (both soil
    zones). Last step only: eight runoff variables, eight runoff Ag,
    ten soil zone, twelve soil zone Ag. Every other variable is not
    compared under MPI.
  - The serial files' `STATIC_ANSWER_NAMES` (`dprst_area_clos`,
    `dprst_area_open_max`, `dprst_area_clos_max`; `pref_flow_thrsh`,
    `pref_flow_max`) are not gathered. A per-rank error in the
    geometry shows only through the last day's storages. On drb the
    closed geometry is zero (20.2) and on both domains the
    preferential geometry is too.
  - PRMSSoilzoneAg computes `_pref_flow_flag` from the rank's own rows
    (the module comment says so). The MPI test is right only while
    `pref_flow_den` is zero everywhere or nonzero on every rank; no
    test asserts that precondition, and on fgr_ag_2yr it is all zero
    (20.2), so the flag is False on every rank.
  - No MPI test in the slice for PRMSSoilzoneAgObsET (10.5; its only
    MPI run is `tests/test_prms_translate_ag_mpi.py`, slice 22), the
    three NoDprst classes, or the live Ag chain. The NoDprst classes
    have their own `initialize()`; the MPI code of the Model is
    shared.
  - The soil zones' mutable `sroff` lives in a per-step buffer
    refilled from `step.mpi.src` under MPI; it is compared at no step
    (with dunnian zero, 20.2, it equals the file).
- Source: /code-review (the statics, the flag); checklist T (a
  serial test with no MPI counterpart where the MPI code differs)
- Outcome: open

### 20.6 Restart variables with no answer file are compared nowhere; the NoDprst groundwater runs supply `gwres_stor`

- Where: `pws_phoenix/hydrology/prms_runoff.py:2441-2526`;
  `pws_phoenix/hydrology/prms_soilzone_ag.py:414-434`;
  `tests/test_prms_no_dprst.py:337-345`, `:362`;
  `tests/test_prms_no_dprst_parity.py:184-185`
- Code:

      # restart=True on all three per-step areas: ...
      hru_perv = DataArrayMeta(       ... restart=True,
      hru_frac_perv = DataArrayMeta(  ... restart=True,
      ag_area = DataArrayMeta(        ... restart=True,

      if request.param == "groundwater":
          process_dict["proc"]["gwres_stor"] = parameters["gwstor_init"]

- Consequence:
  - PRMSRunoffAg's `hru_perv`, `hru_frac_perv`, `ag_area` and
    PRMSSoilzoneAg's `hru_area_perv`, `ag_area` are restart variables
    with no answer file; no test of the slice reads them. Under the
    static `ag_frac` of 20.1 they are fixed after step 0, so even a
    comparison would test only the step-0 block (8.3).
  - Variables with answer files that no test reads: runoff
    `dprst_stor_hru_old`, `hru_impervstor_old` (drb, fgr), the soil
    zones' `ssres_stor_change`, `ssres_stor_prev` (no such port
    variable; the names are not declared), and in the spinup files
    the ObsET variables `ag_irrigation_add`, `ag_irrigation_add_vol`,
    `ag_soilwater_deficit`, which PRMSSoilzoneAg does not declare.
  - PRMSGroundwaterNoDprst is given `gwres_stor` from `gwstor_init`
    in both NoDprst files, so its cold-start default reaches no
    answer either (19.7). The runoff and soil-zone tests supply no
    state: their `initialize()` defaults are what the answers check.
- Source: checklist T (only some output variables)
- Outcome: open

### 20.7 `test_iteration_ran` asserts two things that always hold

- Where: `tests/test_prms_soilzone_ag_obs_et.py:296-300`;
  `pws_phoenix/hydrology/prms_soilzone_ag.py:2136-2175`
- Code:

      """The obs-AET iteration actually iterated at least once."""
      assert (proc["ag_irrigation_add"].values >= 0.0).all()
      assert proc["iter_count"].values.max() >= 1

      soil_iter = 1
      while keep_iterating:
          ...
          soil_iter += 1
      ...
      soil_iter -= 1

- Consequence: `soil_iter` leaves the loop at 1 or more, so
  `iter_count >= 1` holds on a day with no second pass. Both asserts
  read the last day's in-memory values only. If `_adjust_irrigation`
  never asked for a second pass, the test would pass; the
  every-step comparison of `ag_irrigation_add` at 1e-5 would catch it
  only on days where pywatershed's answer is above 1e-5. `iter_count`
  is compared with nothing serially. `(output["iter_count"] >=
  2).any()` over the written steps, with `iter_count` added to the
  output, is the check the docstring describes.
- Source: /code-review, confirmed by reading
- Outcome: open

### 20.8 The two dunnian tests check the model's last step, not the data at every step

- Where: `tests/test_prms_soilzone.py:207-211`;
  `tests/test_prms_runoff_soilzone_ag.py:270-274`
- Code:

      """drb: sat_threshold >= 999 -> dunnian identically zero (the
      precondition for runoff's sroff being unmodified here)."""
      proc = model_run["model"].model_dict["prms_soilzone"]
      assert (proc["dunnian_flow"].values == 0.0).all()

- Consequence: the precondition is a property of the data (the
  answer file, or `sat_threshold`). The test reads the model's
  in-memory `dunnian_flow` on 1980-12-31 (drb) or 2001-12-31 (fgr).
  A domain or a regenerated answer file with dunnian flow on other
  days passes this test; the every-step comparison of `dunnian_flow`
  would then match it, and the in-place `sroff` edit would go
  unchecked (20.2). `(answers["dunnian_flow"].values == 0.0).all()`,
  or `sat_threshold >= 999` on the parameters, states the
  precondition.
- Source: /code-review, narrowed by the read
- Outcome: open

### 20.9 Two of the three parametrizations of `test_static_init_quantities` assert nothing

- Where: `tests/test_prms_no_dprst_parity.py:75`, `:145`, `:231-242`
- Code:

      "statics": (),
      ...
      for nn in case["statics"]:
          np.testing.assert_allclose(...)

- Consequence: for `runoff` and `groundwater` the loop runs zero
  times and the test passes. `CLAUDE.md` ("NO SKIPS"): "A
  parametrization that does not apply asserts something true of that
  case." For example, that the class declares no
  `parameter_internal` field.
- Source: /code-review, confirmed by reading
- Outcome: open

### 20.10 The ObsET test leaves out five change variables on all 731 days; the change date is one day

- Where: `tests/test_prms_soilzone_ag_obs_et.py:91-97`
- Code:

      # NOT compared (upstream's own exclusion): the five
      # redistribution-corrected change vars (...) -- deliberately differ
      # from Fortran postprocessing on dynamic-ag_frac change dates; ...

- Consequence: the run has one change date, 2001-01-01 (step 366;
  20.1 for the dates). `ag_soil_moist_change`, `ag_soil_rechr_change`,
  `slow_stor_change`, `soil_lower_change`, `soil_rechr_change` could
  be compared on the other 730 days; the static-ag spinup test does
  compare them (tighter than pywatershed, which excludes them in
  both configurations, `autotest/test_prms_soilzone_ag.py:228-249`).
  On the change date itself, only the budget checks them
  (`budget = "error"` in the run).
- Source: checklist T (only some time steps)
- Outcome: open

### 20.11 In the four MPI files a raise on rank 0 while it writes the input file leaves ranks 1-3 in `comm.Barrier()`

- Where: `tests/test_prms_runoff_mpi.py:107-130`,
  `tests/test_prms_runoff_ag_mpi.py:102-128`,
  `tests/test_prms_soilzone_mpi.py:99-121`,
  `tests/test_prms_soilzone_ag_mpi.py:109-135`
- Code:

      if comm.rank == 0:
          ...
          combined = xr.merge([...], compat="no_conflicts")
          ...
          combined.to_netcdf(input_file)
      comm.Barrier()

- Consequence: 19.9, in four more files. `mpirun -n 4 pytest` hangs
  with no report (15.13).
- Source: /code-review (as 19.9)
- Outcome: open

### 20.12 Guards and branches with no test

- Where: the rows of `coverage_serial.txt` for the slice's code, and
  the notes of slices 8-10
- Code:

      prms_runoff.py      95%   210->224, ... 1987, 2007, 2033->2047, 2036, 2038, 2045, 2048-2059, ...
      prms_soilzone.py    97%   193, 274->285, 1042, 1064, ...
      prms_soilzone_ag.py 98%   822, 855, 860, 1106->1121, ..., 2060->2051, 2173

- Consequence:
  - Guards no test shows raising: `prms_runoff.py:2007`
    (`dprst_frac > 0` with `dprst_depth_avg == 0`); the
    `pref_flow_infil_frac` range checks (`prms_soilzone.py:1042`,
    `prms_soilzone_ag.py:822`); the `soil_moist_max < 1e-5` guards
    (`prms_soilzone.py:1064`, `prms_soilzone_ag.py:855`) and
    `ag_soil_moist_max < 1e-5` (`:860`). `prms_soilzone.py:193` and
    `prms_runoff.py:470`, `:483`, `:895`, `:908`, `:965` carry
    `# units-test: unreachable`.
  - Branches no test takes: the closed-depression half of
    `PRMSRunoff.initialize` (20.2); `max_soilzone_ag_iter` reached
    (`:2173`, `2060->2051`; 10.4, 10.5).
  - No test in the slice has: an HRU that is not LAND (8.7, 9.3,
    10.6), `hru_frac_perv == 0` (8.6, 9.4), `aet_observed == -1.0` on
    an ag HRU (10.7; not read), supplied state for runoff or the soil
    zones (8.3, 8.4, 9.1, 9.2, 10.8), PRMSRunoffAg with
    `_intcp_changeover_in_net_rain = False` (the class default,
    `prms_runoff.py:2435`, is True; 8.2), or a live canopy before
    runoff (8.1).
- Source: coverage; checklist T (a guard with no test)
- Outcome: open

### 20.13 Comments and docstrings that do not match the code, conventions, side effects

- Where and code, item by item:
  1. `dt` is 1.0 where `CLAUDE.md` says "`dt` is SECONDS (86400.0)
     for real models": `model.run(np.float64(1.0), ...)` in all eight
     serial files and `model.run(np.float64(1.0))` in the four MPI
     files. As in 19.11 item 1, no process of the slice reads `dt`.
  2. `tests/test_prms_runoff_mpi.py:10-12`: "a first: the other
     MPI-tested processes have no init hook (groundwater)".
     PRMSGroundwater has `initialize()` (it sets `gwres_stor` to 2.0,
     19.7).
  3. `# the one to_netcdf var (mpixarray limit)` in all four MPI
     files (`:59`, `:53`, `:50`, `:51`); 19.11 item 6.
  4. `tests/test_prms_runoff.py:16-18`, `tests/test_prms_soilzone.py:18-19`:
     "The pywatershed repo is expected at the mpix meta-repo root";
     neither imports pywatershed, and the data come from
     `PWS_TEST_DATA`. "skips with a clear reason" in eleven files:
     `tests/run_tests.sh` turns the skip into an error.
  5. `template = forcings[7]  # potet` (`tests/test_prms_runoff_ag_mpi.py:112`)
     and `forcings[6]` (`tests/test_prms_soilzone_ag_mpi.py:119`)
     index a list by position where the serial files use
     `forcings["potet"]`.
  6. `tests/test_prms_soilzone_ag.py:11-14`: "Masking mirrors
     upstream's EFFECTIVE behavior" (20.3).
     `tests/test_prms_runoff_soilzone_ag.py:14`: "Both processes'
     outputs are validated" (20.4).
     `tests/test_prms_soilzone_ag_obs_et.py:297`: "actually iterated
     at least once" (20.7).
  7. `tests/test_prms_soilzone_ag_obs_et.py:173`: `sys.path.insert(0,
     str(PYWS_ROOT))` inside a fixture stays for the session and
     imports pyPRMS (the run's two cartopy deprecation warnings come
     from it); 19.11 item 7.
  8. `tests/test_prms_no_dprst.py:337-340`: the comment records that
     `assert_array_equal` passed on nan state until the budget caught
     it; the file still compares with `assert_array_equal`, which
     treats nan == nan as equal.
- Consequence: a reader is misled about what is compared and what
  mpixarray allows; item 5 breaks silently if the tuple is reordered
  and the forcings stop sharing coordinates; item 7 changes
  `sys.path` for later modules.
- Source: /code-review (items 1-5); the read (6-8)
- Outcome: open

## Code findings of slices 7-10: why did no test catch this?

"No test" means no test in the 12 files, by reading. Slice 19 answered
for 7.1-7.12 from the side of groundwater, canopy and channel; here
only what the slice adds.

- 7.2: PRMSGroundwaterNoDprst runs only on drb, where every HRU is
  active.
- 7.11: `tests/test_prms_no_dprst.py` (`TestGroundwaterNoDprst`) is
  the test that pins the two groundwater kernels to each other, bit
  for bit, with zero `dprst_seep_hru`. A change to one kernel that
  touches the shared terms fails it.
- 8.1: every Ag runoff test takes `net_rain` and `intcp_changeover`
  from GSFLOW files; no test runs canopy live before PRMSRunoffAg.
- 8.2: every test runs the flag True (the class default), where the
  changeover rides in `net_rain` (20.12).
- 8.3, 8.4: no test supplies runoff state (20.6).
- 8.5: no PRMSRunoffAg run with a dynamic `ag_frac` (20.1).
- 8.6, 9.4: no HRU with `hru_frac_perv == 0` (20.12; not read).
- 8.7, 9.3 path 2, 10.6: no HRU that is not LAND in drb (slice 19);
  fgr_ag_2yr not read.
- 8.8-8.11, 9.7, 9.8, 10.9, 10.10: text, cleanup and speed.
- 9.1, 9.5, 10.2: the preferential reservoir is empty on both domains
  (20.2).
- 9.2, 10.8: no supplied state.
- 9.3 path 1: `pref_flow_infil_frac` zero on drb's swales is not
  read; the reservoir is empty anyway (20.2).
- 9.6: every test pairs the variants consistently, or runs one
  process alone.
- 10.1: the chain runs a static `ag_frac` (20.1); the dynamic ObsET
  run has no runoff.
- 10.3: `sroff` is not compared after the soil zone, and dunnian flow
  is zero (20.2).
- 10.4: whether the ObsET run reaches the capped branch
  (`prms_soilzone_ag.py:2063`) cannot be told from
  `coverage_serial.txt`, which merges the units test.
- 10.5: no MPI test of ObsET in the slice (20.5).
- 10.7: whether `aet_observed.nc` holds -1.0 on an ag HRU was not
  read.

## Questions handed to this slice

- 19, note for slice 20 (1.6, a budget component that mixes
  read-only and writable arrays): the slice runs such a component.
  PRMSRunoffAg's `"inputs"` are `("through_rain", "snowmelt",
  "intcp_changeover_budget")` (`prms_runoff.py:2572`): two disk
  inputs and one of its own variables, with `budget = "error"`, and
  the run passes. The Input's read-only flag is set on the whole
  time series, `self.data.values.flags.writeable = False`
  (`pws_phoenix/data_io.py:62-63`), not on the per-step buffer
  `_current_values` that the grid dataset holds. So a disk input is a
  writable array to the budget, and 1.6's groundwater example
  probably does not raise. 1.6 still applies to a frozen parameter, a
  float32 field or a `("month", "space")` field as a term.
- 19.7: PRMSGroundwaterNoDprst is run in `tests/test_prms_no_dprst*.py`
  with `gwres_stor` supplied (20.6).
- Slice 8 note: the closed-depression lines and the raise at `:2007`
  (20.2, 20.12). Slice 9 note: the preferential reservoir (20.2).
  Slice 10 note: no comparison of the coupled pair at or after step
  366 (20.1); `:2173`, `2060->2051` (20.12); `:2063` (above).

## Checklist T, item by item

- A raise or a branch that no test reaches: 20.12, 20.2.
- A test that cannot fail: 20.7, 20.9; 20.8 in part; the zero-against-
  zero comparisons of 20.2. Expected values from the code under
  test: `tests/test_prms_no_dprst.py` compares two classes of the
  port with each other by design (an internal-consistency test; its
  docstring says so), and the external comparison is in
  `tests/test_prms_no_dprst_parity.py`.
- A tolerance looser than the standard in `docs/PORTS.md`: none.
  Runoff 1e-10 (pywatershed's own); soil zone 1e-10 (pywatershed's
  5e-6); the Ag classes 1e-5 with pywatershed's exception dicts,
  copied value for value (`dprst_vol_open` (3e-4, 3e-4); the soil
  zone's 15 entries); the NoDprst parity at the full classes'
  standards; budgets at 1e-12. pywatershed's
  `domain_hru_time_exceptions` (answers patched in for HRUs that
  cross a threshold) name only ucb_ag domains, not fgr_ag_2yr.
- A comparison where nan on both sides passes: every
  `np.testing.assert_allclose` of the slice (`equal_nan` True by
  default) and every `assert_array_equal` of
  `tests/test_prms_no_dprst.py` (20.13 item 8). The residual checks
  use `<`, which fails on nan.
- A comparison of only some output variables, time steps or
  elements: 20.3, 20.4, 20.5, 20.6, 20.10.
- A serial test with no MPI counterpart where the MPI code differs:
  20.5.
- A guard with no test showing that it raises: 20.12.

## Notes for later slices

- Slice 21: none from this slice.
- Slice 22: `tests/test_prms_translate_ag.py:17-22` relies on the
  disk-driven Ag tests for the ag physics; for runoff that excludes
  a dynamic `ag_frac` (20.1). `tests/test_prms_translate_ag_mpi.py`
  is the only MPI run of PRMSSoilzoneAgObsET (20.5, 10.5).
- Fix phase, runs that settle what this slice did not read:
  - PRMSRunoffAg from disk on `output_analysis/` with the dynamic
    `ag_frac` of `tests/test_prms_soilzone_ag_obs_et.py`,
    `budget = "error"`, compared with the analysis answers (20.1;
    8.5 predicts the budget raises on 2001-01-01).
  - `sat_threshold.min()`, `(dprst_frac_open < 1).any()` and
    `(pref_flow_den > 0).any()` over the parameter files of every
    domain in `test_data/` (20.2).
  - `tests/test_prms_soilzone_ag.py` and the chain with
    `NOT_AG_ONLY_NAMES` emptied (20.3).
  - `(answers["dunnian_flow"] == 0).all()` on drb and fgr (20.8).
  - `iter_count` written over the ObsET run: how many days have a
    second pass (20.7), and whether any reaches `max_soilzone_ag_iter`
    (20.12).
  - Add `assert rank != 0` inside the rank-0 block of one
    `mpi_paths`, under `timeout` (20.11, with 19.9).
