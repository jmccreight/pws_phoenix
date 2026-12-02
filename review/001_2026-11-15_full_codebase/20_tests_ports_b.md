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
- Re-checked 2026-11-24 against 055b38c (step 0a of `FIX_PLAN.md`):
  each finding has an `At 055b38c:` line under its `Outcome:` line.
  Every other line number in this file is from before the merge
  (e33e217). Read-only git commands (`git diff e33e217 055b38c`,
  `git log`, `git grep`) and direct reads. Nothing was run.
  - Eight of the 12 test files are unchanged, the five Ag files and
    the two NoDprst files among them. Four changed by one line each
    with no shift (2d58f37: `initialize()` reads
    `init_from_params()` in a comment or docstring):
    `test_prms_runoff.py:77`, `test_prms_runoff_mpi.py:9`,
    `test_prms_soilzone.py:88`, `test_prms_soilzone_mpi.py:10`.
    `tests/test_prms_translate_ag.py` is unchanged.
  - The package files changed much (2d58f37, 0a94062: the hook
    split; aaa8862: the Ag areas are computed every step from the
    current `ag_frac`, and `ag_frac_prev` is the state). The cited
    lines now, each confirmed by `git grep`:
    - `prms_runoff.py`: the unreachable lines `:470` to `:965` hold;
      old `:1986-1987` is `:1944-1945`; old `:2007` is `:1963`; old
      `:2047-2059` is `:2081-2093` (now in `init_state`); old `:2435`
      is `:2483`; the three Ag areas (old `:2441-2526`) are at
      `:2491`, `:2499`, `:2562`; `_post_areas` is replaced by
      `_areas` (`:2949`) and `_post` (`:2974`).
    - `prms_soilzone.py`: old `:193` is `:194`; old `:1042` is
      `:1007`; old `:1064` is `:1019`.
    - `prms_soilzone_ag.py`: old `:822`, `:855`, `:860` are `:925`,
      `:940`, `:945`; old `:934-942` is `:981-989`; from old `:2051`
      to old `:2175` add 68.
  - `docs/PORTS.md:78` holds.
  - New since the review, outside the slice: the three tests of
    `tests/test_restart_processes_ag.py` that supply state on a step
    where `ag_frac` changes (aaa8862; the header of
    `17_tests_restart.md`).
  - Result: 11 still present as written (lines moved in 20.2, 20.5,
    20.7, 20.12), 2 with a part changed (20.1, 20.6), none fixed.
- Confirmation run 2026-12-01 (step 0b of `FIX_PLAN.md`,
  `confirm_20_tests_ports_b.py`, env pwpx2): the dated line at the
  end of each finding gives the result. A change is an attribute of
  a test module or of a class replaced in the probe's process (no
  file is edited), and the test files are run by pytest in that
  process. Two runs build Models that no test builds (20.1). The
  rest are facts read from the parameter and answer files. Confirmed:
  20.7, 20.9, the counts of 20.4, and from the data 20.2 and the
  precondition of 20.8. Answered: the run 20.1 asks for
  (PRMSRunoffAg alone, and the live pair with PRMSSoilzoneAgObsET,
  agree with the analysis answers before, on and after the change
  day, and both budgets close); the mask of 20.3 hides no difference;
  the 17 variables 20.4 lists agree in the chain; the five variables
  of 20.10 agree on 730 days and not on the change day; the "not
  read" of 20.2, 20.12 and 10.7. No finding is refuted. Not probed:
  20.5 and 20.11 (the MPI script); 20.6 and 20.13 (reading).
  - Every run of the script loads each grid file and closes it, as
    in slice 19 (2.10). The script ran once, with no stop.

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
- At 055b38c: still present at `tests/test_prms_runoff_ag.py:4`,
  `:134-143`, `tests/test_prms_runoff_ag_mpi.py:3-4`, `:112-119`,
  `tests/test_prms_runoff_soilzone_ag.py:3`, `:198-205`,
  `tests/test_prms_translate_ag.py:17-22` (the four files are
  unchanged) and `docs/PORTS.md:78`: PRMSRunoffAg is still compared
  with answers under a static `ag_frac` only. Changed by aaa8862:
  - The class is not the one the finding describes. `_post_areas`
    is gone; `_areas` (`pws_phoenix/hydrology/prms_runoff.py:2949-2970`)
    writes the three areas from the current step's `ag_frac` before
    the kernel, and they are no longer restart variables. 8.5 and
    10.1 are fixed by aaa8862, by reading (the files of slices 8
    and 10). None of this code is compared with an answer on a day
    `ag_frac` changes.
  - The coupled pair now runs with the dynamic `ag_frac` in one
    test, `test_runoff_soilzone_ag_chain_dynamic_ag_frac`
    (`tests/test_restart_processes_ag.py:454`). It compares a run
    restarted by supplied state with an uninterrupted run, not with
    the analysis answers (17.9). `docs/MAINTENANCE.md:122-146` says
    the 124 HRUs that change on 2001-01-01 are dry.
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_20_tests_ports_b.py`, env pwpx2): the run the finding
  asks for was made, and the one the note of slice 10 asks for. Both
  agree with the analysis answers. That no test makes either run
  stands.
  - PRMSRunoffAg alone, the one process of a Model, on the disk
    inputs of `output_analysis/` with the dynamic `ag_frac`
    (`_dynamic_ag_frac` of `tests/test_prms_soilzone_ag_obs_et.py`):
    `ag_frac` changes on step 366 (2001-01-01), on 124 of 612 HRUs.
    `budget = "error"` raises nothing. `PRMSRunoffAg_mass_residual`
    is at most 1.11e-15 over the record and 7.89e-17 on the change
    day. All 24 answer variables are within the tolerances of
    `tests/test_prms_runoff_ag.py` before the change, on the change
    day and after it, and on the 124 changed HRUs after it. The
    three statics equal the first day's answers bit for bit.
  - The live pair PRMSRunoffAg -> PRMSSoilzoneAgObsET with the same
    `ag_frac` and `aet_observed` (a Model no test builds):
    `budget = "error"` raises nothing; the residuals are at most
    1.11e-15 (runoff) and 1.75e-14 (soil zone). Runoff's 24 answer
    variables and the soil zone's 54 (9 of them on the HRU-days that
    are not ag, the mask of the ObsET test) are within the tests'
    tolerances before, on and after the change day.
  - 8.5 predicted that the budget raises on 2001-01-01. It does not
    at 055b38c: 8.5 and 10.1, fixed by aaa8862 by reading, are now
    also shown by a run. `docs/MAINTENANCE.md:122-146` says the 124
    HRUs are dry on that day; the probe did not check that, so the
    runs do not show a change day on a wet HRU.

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
- At 055b38c: still present at
  `pws_phoenix/hydrology/prms_runoff.py:1944-1945` (was
  `:1986-1987`, now in `init_from_params`); the closed half of the
  starting volumes is at `:2081-2093` (was `:2047-2059`, now in
  `init_state`); the comment on the per-rank flag is at
  `pws_phoenix/hydrology/prms_soilzone_ag.py:981-989` (was `:937`).
  The test lines hold: `tests/test_prms_soilzone.py:10-12`,
  `:207-211`, `tests/test_prms_runoff_soilzone_ag.py:270-274`,
  `tests/test_prms_soilzone_ag.py:16-17`. That `:1945` never runs
  is from `coverage_serial.txt`, which is of the code before the
  merge; the domains are the same two, and whether a new test
  (`tests/test_init_replay.py`) sets closed depressions or a
  preferential reservoir was not read.
- 2026-11-27, by the coverage run of step 0b
  (`coverage_serial_055b38c.txt`, the sum of both runs, and
  `coverage_run1_055b38c.txt`, the tests without the units tests):
  confirmed, and the "not read" above is answered.
  - Closed depressions: `prms_runoff.py:1945` and `:2082-2093` are
    run by no test at all, so no test anywhere (the new files
    included) builds a model with `dprst_area_clos_max > 0`. In the
    kernels' helpers the closed half is run by the units tests only:
    `:386-388`, `:401-403`, `:415-417`, `:440-451`, `:475-484`,
    `:515-521`, `:533` (and the same lines of the Ag copy,
    `:792-794` to `:924-930`).
  - Preferential flow: run by the units tests only, in all three
    soil-zone kernels: `prms_soilzone.py:1298-1317`, `:1387-1398`,
    `:1447-1448` (the NoDprst copy `:1755-1774`, `:1844-1855`,
    `:1904-1905`); `prms_soilzone_ag.py:1423-1448`, `:1510`,
    `:1534-1546`, `:1659-1661`, `:1667`, `:1691`. `:1297` is
    `if pref_flow_infil_frac[hh] != 0.0:`, so that parameter is zero
    on every HRU of drb_2yr (this answers 9.3 path 1 in the list at
    the end of this file).
  - New, same kind (the regression domains do not have the case; the
    units tests alone run the lines):
    - No swale in any regression run: `prms_soilzone.py:1371-1372`,
      `:1457-1467`; `prms_soilzone_ag.py:1522`, `:1669-1678`.
    - No lake and no inactive HRU in the Ag soil zone:
      `prms_soilzone_ag.py:1388`, `:1397-1399`.
    - No HRU that is not LAND in runoff: the branches `201->204`,
      `1490->1496`, `2316->2322`, `2905->2914` are never taken.
    - Impervious evaporation never exceeds the available ET, in all
      three runoff kernels: `prms_runoff.py:1509-1516`, `:2335-2342`,
      `:2927-2934`.
    - The contributing area never reaches `carea_max`: `:133`, `:583`.
    - Open depressions never reach their limits: `:406`, `:435`,
      `:466`, `:494-495`, `:512`; in `init_state`, `:2070`, `:2072`,
      `:2079` are run by no test at all.
    - Interflow: `prms_soilzone.py:179-180` (no linear coefficient
      and no inflow), `:205`, `:208`, `:211`; `:297-298`.
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_20_tests_ports_b.py`, env pwpx2): confirmed from the
  data, and "whether any other domain ... was not read" is answered.
  - The four answer directories the slice reads (drb_2yr `output`
    and `output_no_dprst`, fgr_ag_2yr `output_spinup` and
    `output_analysis`): `dunnian_flow`, the four closed-depression
    variables and seven `pref_flow*` variables (`pref_flow`,
    `pref_flow_in`, `pref_flow_infil`, `pref_flow_stor`,
    `pref_flow_stor_change`, `pref_flow_stor_prev`, `pref_flow_max`)
    are zero on every HRU and day. `output_no_dprst` has no
    closed-depression files. `pref_flow_thrsh` was not read. The
    same holds in every other answer directory of drb_2yr, hru_1 and
    ucb_2yr.
  - The parameters of every domain in `test_data/`:

    | domain | HRUs | `sat_threshold` min | HRUs with `dprst_frac_open < 1` | HRUs with `pref_flow_den > 0` | HRUs with `pref_flow_infil_frac != 0` | HRUs with `hru_type != 1` |
    | --- | --- | --- | --- | --- | --- | --- |
    | drb_2yr | 765 | 999 | 0 | 0 | 0 | 0 |
    | fgr_ag_2yr | 612 | 999 | 0 | 0 | 0 | 0 |
    | hru_1 | 1 | 999 | 0 | 0 | 0 | 0 |
    | sagehen_5yr | 128 | 3.3448 | no such parameter | 128 | 128 | 0 |
    | ucb_2yr | 3851 | 999 | 0 | 0 | 0 | 0 |

  - So no domain has a closed depression, and none has an HRU that
    is not LAND. sagehen_5yr alone has dunnian flow and a
    preferential reservoir: `pref_flow_den` and
    `pref_flow_infil_frac` are 0.1 on all 128 HRUs, and in
    `sagehen_5yr/output_no_cascades/` `dunnian_flow` is not zero on
    7 of 233,728 HRU-days (largest 0.2138) and `pref_flow` on
    232,320. No file under `tests/` names `sagehen` (text search):
    answers for the reservoir and for dunnian flow exist, and no
    test reads them.
  - `hru_percent_imperv + dprst_frac >= 1` on no HRU of the four
    domains that have depressions (largest 0.7973, drb_2yr): no HRU
    without pervious area by those two parameters (8.6, 9.4). With
    `ag_frac` taken off as well (the Ag classes) it was not computed.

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
- At 055b38c: still present at `tests/test_prms_soilzone_ag.py:11-14`,
  `:108-121`, `:242-244`, `tests/test_prms_soilzone_ag_obs_et.py:115-125`,
  `:269-276`, `tests/test_prms_runoff_soilzone_ag.py:119-131`,
  `:259-261`, `tests/test_prms_soilzone_ag_mpi.py:52-65` (the four
  files are unchanged).
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_20_tests_ports_b.py`, env pwpx2): "whether the mask
  hides any difference on other days" is answered: it hides none.
  That the three serial files leave these HRU-days out is as
  written.
  - `tests/test_prms_soilzone_ag.py` with `NOT_AG_ONLY_NAMES = ()`:
    4 passed. Compared by the probe on the 129,387 ag HRU-days alone
    (177 HRUs, 731 days), all 11 masked variables are within the
    test's tolerances.
  - `tests/test_prms_soilzone_ag_obs_et.py`, the same change: 4
    passed. On the 129,752 ag HRU-days alone (185 HRUs are ag on
    some day) all 9 masked variables are within the test's
    tolerances.
  - The chain with all 55 soil-zone variables (20.4) and the mask
    empty: 2 passed; all 11 within.
  - So the three files pass without the mask, which is pywatershed's
    file comparison. The MPI file was not run.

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
- At 055b38c: still present at
  `tests/test_prms_runoff_soilzone_ag.py:7-9`, `:14-16`, `:79-131`
  (the file is unchanged). The counts (38 of 55) were not made
  again.
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_20_tests_ports_b.py`, env pwpx2): the counts are
  confirmed (38 of 55; the 17 left out and the four mask names never
  compared are as listed). The chain was run with
  `SOILZONE_ANSWER_NAMES` replaced by the 55 names of
  `tests/test_prms_soilzone_ag.py` and `PER_VAR_TOL` by the two
  files' entries together: 2 passed, with the mask as it is and with
  it empty. So the 17 agree with the spinup answers in the live
  chain, `soil_lower_prev` and `soil_rechr_prev` on every HRU and
  day among them. The runoff side (the statics, a residual check)
  was not probed.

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
- At 055b38c: still present at `tests/test_prms_runoff_mpi.py:7-12`,
  `:59-69`, `:166-173`, `tests/test_prms_runoff_ag_mpi.py:53-63`,
  `tests/test_prms_soilzone_mpi.py:10-12`, `:50-62`,
  `tests/test_prms_soilzone_ag_mpi.py:9-12`, `:51-65`; the per-rank
  flag is at `pws_phoenix/hydrology/prms_soilzone_ag.py:981-989`
  (was `:934-942`, now in `init_from_params`). The hook that
  derives the geometry is now `init_from_params()`, and the two
  docstrings say so (`tests/test_prms_runoff_mpi.py:9`,
  `tests/test_prms_soilzone_mpi.py:10`, 2d58f37). A text search of
  `tests/*_mpi.py` for `NoDprst` and `PRMSSoilzoneAgObsET` still
  finds `tests/test_prms_translate_ag_mpi.py` alone.
- 2026-12-01: not run; it needs MPI (the MPI script of step 0b). From
  the data of 20.2: `pref_flow_den` is zero on every HRU of
  fgr_ag_2yr and drb_2yr, so `_pref_flow_flag` is False on every
  rank.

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
- At 055b38c: still present for the second and third items
  (`tests/test_prms_no_dprst.py:337-345`, `:362`,
  `tests/test_prms_no_dprst_parity.py:184-185`, both files
  unchanged). The first item no longer applies as written
  (aaa8862): the areas are not restart variables any more.
  PRMSRunoffAg's `hru_perv`, `hru_frac_perv`, `ag_area`
  (`pws_phoenix/hydrology/prms_runoff.py:2491`, `:2499`, `:2562`;
  comment at `:2489-2490`) and PRMSSoilzoneAg's `hru_area_perv`,
  `hru_frac_perv`, `ag_area`
  (`pws_phoenix/hydrology/prms_soilzone_ag.py:437-451`) are written
  every step from the current `ag_frac`. They still have no answer
  file and no test of the slice reads them. New since the merge:
  the soil zone's restart variable is `ag_frac_prev` (`:430-436`),
  with no answer file; it is read only by the supplied-state tests
  of `tests/test_restart_processes_ag.py` (17.10).
- 2026-12-01: not probed (reading). The NoDprst item was run under
  19.7 (`confirm_19_tests_ports_a.py`).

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
- At 055b38c: still present at
  `tests/test_prms_soilzone_ag_obs_et.py:296-300` (unchanged) and
  `pws_phoenix/hydrology/prms_soilzone_ag.py:2204-2243` (was
  `:2136-2175`; `soil_iter = 1` at `:2205`, `soil_iter -= 1` at
  `:2243`).
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_20_tests_ports_b.py`, env pwpx2): confirmed.
  - In the probe's process `PRMSSoilzoneAgObsET._adjust_irrigation`
    was replaced by a function that sets the deficit to zero and
    asks for no second pass. The largest `iter_count` over the 731
    steps is then 1, and `test_iteration_ran` passes.
  - `test_all_variables_all_timesteps` does not pass in that run, so
    the file as a whole does catch it, through the answers.
  - The file as it is (4 passed), with `iter_count` read after every
    step: a second pass (`iter_count >= 2`) on 231 of 731 days; the
    largest `iter_count` is 28; on the last day it is 1. The test's
    `max() >= 1` is read on a day with no second pass.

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
- At 055b38c: still present at `tests/test_prms_soilzone.py:207-211`
  (the one changed line of that file is `:88`, with no shift) and
  `tests/test_prms_runoff_soilzone_ag.py:270-274` (unchanged).
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_20_tests_ports_b.py`, env pwpx2): the precondition holds
  in the data. The `dunnian_flow` answers are zero on every HRU and
  day in `drb_2yr/output`, `drb_2yr/output_no_dprst` and both
  fgr_ag_2yr directories, and `sat_threshold` is 999 on every HRU of
  both domains (20.2). That the two tests read the last step of the
  model stands (reading).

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
- At 055b38c: still present at
  `tests/test_prms_no_dprst_parity.py:75`, `:145`, `:231-242` (the
  file is unchanged).
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_20_tests_ports_b.py`, env pwpx2): confirmed. With
  `np.testing.assert_allclose` replaced by a function that raises
  when it is called, `test_static_init_quantities[runoff]` and
  `[groundwater]` pass and `[soilzone]` does not: the two never call
  it.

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
- At 055b38c: still present at
  `tests/test_prms_soilzone_ag_obs_et.py:91-97` (the file is
  unchanged). aaa8862 changed how the soil zone redistributes its
  storages on a change date (from `ag_frac_prev`); whether the five
  change variables now agree with the answers on 2001-01-01 was not
  run.
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_20_tests_ports_b.py`, env pwpx2): "whether the five
  change variables now agree with the answers on 2001-01-01" is
  answered: they do not, and on the other 730 days they do.
  - The ObsET test with the five added to `ANSWER_NAMES`:
    `test_all_variables_all_timesteps` does not pass; the other
    three tests do.
  - On the 730 days that are not the change day, all five are within
    the test's tolerances on every HRU.
  - On the change day (step 366), against the analysis answers:

    | variable | HRUs outside the tolerance | largest difference |
    | --- | --- | --- |
    | `ag_soil_moist_change` | 82 | 5.46 |
    | `ag_soil_rechr_change` | 82 | 4.64 |
    | `slow_stor_change` | 41 | 0.259 |
    | `soil_lower_change` | 87 | 0.209 |
    | `soil_rechr_change` | 98 | 0.428 |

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
- At 055b38c: still present at `tests/test_prms_runoff_mpi.py:107-130`,
  `tests/test_prms_runoff_ag_mpi.py:102-128`,
  `tests/test_prms_soilzone_mpi.py:99-121`,
  `tests/test_prms_soilzone_ag_mpi.py:109-135` (no line of the four
  files moved).
- 2026-12-01: not run; it needs MPI (the MPI script of step 0b, with
  19.9; a hang, so under a time limit).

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
- At 055b38c: still present, by reading and text searches; the rows
  quoted are of `coverage_serial.txt`, which is of the code before
  the merge. The lines now:
  - `prms_runoff.py`: the guard `:1963` (was `:2007`, now in
    `init_from_params`); the unreachable lines `:470`, `:483`,
    `:895`, `:908`, `:965` hold; the class default `:2483` (was
    `:2435`).
  - `prms_soilzone.py`: `:194` (was `:193`); the two guards `:1007`,
    `:1019` (were `:1042`, `:1064`, now in `init_from_params`).
  - `prms_soilzone_ag.py`: the three guards `:925`, `:940`, `:945`
    (were `:822`, `:855`, `:860`, now in `init_from_params`);
    `:2241` and `2128->2119` (were `:2173`, `2060->2051`); the
    capped branch of 10.4 is `:2131` (was `:2063`).
  - A text search of `tests/test_bad_build.py`,
    `tests/test_init_replay.py` and
    `tests/test_model_from_translation.py` for the parameters the
    guards name (`dprst_depth_avg`, `pref_flow_infil_frac`,
    `soil_moist_max`) finds no test of a raise.
  - New since the merge: runoff Ag and the soil zone Ag are given
    supplied state in `tests/test_restart_processes_ag.py` (outside
    the slice; 17.10), so "supplied state for runoff or the soil
    zones" now holds for the non-Ag classes only.
- 2026-11-27, by the coverage run of step 0b: confirmed line by
  line. In the sum of both runs the guards `prms_runoff.py:1963`,
  `prms_soilzone.py:1007`, `:1019`, `prms_soilzone_ag.py:925`,
  `:940`, `:945` are missed, and so are `:2241` and the branch
  `2128->2119`. More, from the two reports:
  - The changeover with the flag False is run by the units tests
    only (`prms_runoff.py:208-211`, `:646-648`), and the class's
    own line for it is run by nothing:

        else:
            refs["intcp_changeover_budget"][:] = refs["intcp_changeover"]   # :3027

    Not checked: whether `:208-211` is unrun in the non-Ag kernels
    because of the flag or because `intcp_changeover` is zero in the
    drb inputs (`transp_on` there is 1.0 on every day, 19.10).
  - 10.4 is answered: the capped branch `prms_soilzone_ag.py:2131`
    is run by the units tests only, so the ObsET run does not reach
    it. The same holds for the end statuses 1, 2 and -9 (`:2178-2183`)
    and for the branches `2126->2119` and `2128->2119`: in every
    regression run the iteration ends by convergence or by
    `transp_on == 0`.
  - 10.7, a part answered: `:2091` (a negative `aet_observed` that
    is not -1.0, on an ag HRU, set to zero) is run by the units
    tests only. Whether `aet_observed.nc` holds -1.0 on an ag HRU
    is still not read; coverage cannot show it (the -1.0 case takes
    no line of its own).
  - With a dynamic `ag_frac` the redistribution of
    `prms_soilzone_ag.py:1179-1198` (decrease, increase, to zero) IS
    run by a model test. Not run by one: `:1211-1212` (the pervious
    area going to zero).
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_20_tests_ports_b.py`, env pwpx2): three items are
  answered from the run and the data; the guards stand on the
  coverage comparison above.
  - The iteration limit: `max_soilzone_ag_iter` is 100. Over the
    ObsET run the largest `iter_count` is 28 and no day reaches the
    limit. End statuses over the 447,372 HRU-days: -1 (not ag)
    317,620; 0 (converged) 28,986; 3 (no transpiration) 100,766; 1,
    2 and -9 never. This agrees with the coverage lines.
  - 10.7, "not read": `aet_observed` is -1.0 on none of the 129,752
    ag HRU-days, and no other negative value and no nan is there. It
    is -1.0 on 263,159 of the 317,620 HRU-days that are not ag. No
    data in the slice have the case.
  - An HRU that is not LAND: `hru_type` is 1 on every HRU of every
    domain in `test_data/` (the table of 20.2), fgr_ag_2yr included
    (8.7, 9.3, 10.6).
  - `hru_frac_perv == 0`: the last item of the 2026-12-01 line of
    20.2.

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
- At 055b38c: still present; no cited test line moved. Item 2: the
  docstring now reads "PRMSRunoff's init_from_params() ... a first:
  the other MPI-tested processes have no init hook (groundwater)"
  (`tests/test_prms_runoff_mpi.py:9-12`); PRMSGroundwater has
  `init_state` (`pws_phoenix/hydrology/prms_groundwater.py:188`).
  Item 3: the mpixarray fix is upstream, so "mpixarray limit" is
  now wrong (19.11 item 6).
- 2026-12-01: not probed (reading).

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
  2026-11-27: `coverage_run1_055b38c.txt` tells: it does not
  (`:2131` now; see 20.12).
- 10.5: no MPI test of ObsET in the slice (20.5).
- 10.7: whether `aet_observed.nc` holds -1.0 on an ag HRU was not
  read.
- 2026-12-01, by the confirmation run of step 0b
  (`confirm_20_tests_ports_b.py`), what the items above left open:
  - 8.5, 10.1: PRMSRunoffAg alone and the live pair with
    PRMSSoilzoneAgObsET were run with the dynamic `ag_frac` and
    `budget = "error"`; nothing raises and the answers agree across
    the change day (the 2026-12-01 line of 20.1).
  - 8.6, 9.4: `hru_percent_imperv + dprst_frac >= 1` on no HRU of
    any domain (20.2).
  - 8.7, 9.3 path 2, 10.6: `hru_type` is 1 on every HRU of
    fgr_ag_2yr and of every other domain (20.2).
  - 9.3 path 1: no domain has a swale, and `pref_flow_infil_frac`
    is zero on every HRU of drb_2yr (20.2).
  - 10.7: it holds -1.0 on no ag HRU-day (20.12).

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
  use `<`, which fails on nan. 2026-12-01
  (`confirm_20_tests_ports_b.py`): the 583 float answer files of the
  four directories the slice reads hold no nan and no infinity, so
  no comparison with an answer passes on nan today.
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
