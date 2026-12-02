<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->
**Table of Contents**  *generated with [DocToc](https://github.com/thlorenz/doctoc)*

- [Review 1: fix plan](#review-1-fix-plan)
  - [Step 0: before any group](#step-0-before-any-group)
    - [0a. Re-check every finding against the merged code](#0a-re-check-every-finding-against-the-merged-code)
    - [0b. Confirmation runs](#0b-confirmation-runs)
  - [The groups](#the-groups)
  - [Decision queue for JLM: short questions](#decision-queue-for-jlm-short-questions)
  - [Decision queue for JLM: discussion topics](#decision-queue-for-jlm-discussion-topics)
  - [Work queue for Claude: needs no decision](#work-queue-for-claude-needs-no-decision)
  - [What each decision unblocks](#what-each-decision-unblocks)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->

# Review 1: fix plan

Written 2026-11-23, after slice 22. This is phase 3 of `PLAN.md`.
It plans the fixes; it fixes nothing.

- 275 findings in 22 files: 176 on code (slices 1-14), 99 on tests
  (slices 15-22). 274 have outcome `open`; 1.2 is withdrawn.
- The findings were written against pws_phoenix at e33e217.
  `develop` at 055b38c (42 commits, 110 files, +14,581 / -1,542
  lines) was merged into `review_001` on 2026-11-23. Every `Where:`
  line number in the findings files is from before that merge.
- A finding is cited as `<slice>.<number>` here and as
  `R1-<slice>.<number>` in commit messages (`review/LOG.md`).

Input levels, used below:

- **none**: one correct fix; Claude does it and shows the diff.
- **short**: JLM answers yes / no, or picks between two options.
- **disc**: a design decision, worked out in discussion.

## Step 0: before any group

Both steps need no decision from JLM. Both come before any fix,
because they decide which findings are still findings.

### 0a. Re-check every finding against the merged code

For each finding: still present (with its new line), already fixed
(name the commit), or no longer applies. One findings file at a
time; the files are independent, so this is the one step where
agents could be worth their cost (ask JLM first).

Where the result is recorded (T15, answered 2026-11-23): a line
under each finding, after its `Outcome:` line, and one line in the
file's header with the counts. The forms:

    - At 055b38c: still present at <file:line>
    - At 055b38c: fixed by <commit>
    - At 055b38c: no longer applies (<reason>)
    - At 055b38c: still present at <file:line>; <part> fixed by <commit>

What the re-check finds beyond a finding's text goes in the same
line, marked "New since the merge". JLM allowed read-only git
commands for this step (`git diff`, `git log`, `git blame`,
`git grep` between e33e217 and 055b38c).

Done:

- `03_model.md`: 16 still present as written, 8 with a part fixed
  or changed, none fixed whole.
- `04_config_contract.md`: 10 still present as written, 2 with a
  part fixed or changed (4.6, 4.12), none fixed.
- `05_flow_graph.md`: 13 still present as written, 2 with a part
  fixed or changed (5.13, 5.15), none fixed.
- `06_starfit.md`: 10 still present as written, none fixed (the
  three files changed only by the hook rename; their line numbers
  hold).
- `07_small_ports.md`: 12 still present as written, none fixed.
- `02_grids_io.md`: 10 still present as written, 3 with a part
  fixed or changed (2.6, 2.9, 2.14), 2 fixed (2.4 by 023239d, 2.8
  by 176480b). Q3 rests on the rule that 023239d replaced: it needs
  rewording or dropping.
- `11_snow.md`: 8 still present as written, none fixed (in
  `prms_snow.py` every line from `advance` on is 4 lower in the
  file).
- `01_foundations.md`: of the 13 open findings, 12 still present as
  written, 1 with a part changed (1.1: an input is no longer
  converted in place, so it now concerns parameters and restart
  state only), none fixed. 1.2 was withdrawn at the review.
- `08_runoff.md`: 6 still present as written, 3 with a part fixed
  or changed (8.6, 8.8, 8.10), 2 fixed by aaa8862 (8.3, 8.5), both
  by reading. 8.5 is fixed as a logged departure from pywatershed,
  and no test or run reaches rain on an HRU whose `ag_frac`
  changes.
- `09_soilzone.md`: 8 still present as written, none fixed (no
  kernel line changed; the kernels are 26 lines lower in the file).
- `10_soilzone_ag.md`: 7 still present as written, 2 with a part
  fixed (10.9, 10.10), 1 fixed by aaa8862 (10.1, by reading; the
  test that crosses the change date was not run here).
  `hru_frac_perv` and `ag_area` still have two writers.
- `12_atmosphere.md`: 10 still present as written, none fixed.
  12.1 is at a new place (`_transp_time_zero`, called from
  `init_state`), and its comment now says "verbatim" (4be05bc).
- `13_stream_temp.md`: 10 still present as written, 3 with a part
  fixed or changed (13.3: the never-has-flow mask exists apart from
  the variable, but only `init_state` reads it; 13.8: the artifact
  file stores sparse weights, 176480b; 13.13: two cleanup items,
  02f71db), none fixed.
- `14_prms_translate.md`: 11 still present as written, 3 with a
  part fixed or changed (14.10: `volume_map_weights` and the
  preprocessed file are sparse, 176480b; 14.11: `seg_humidity` is
  now packaged and judged, f00c409; 14.12: the MPI rule for output
  names, 265927d), none fixed. The path for a domain translated
  ahead of time does not have 14.2. Two files are new since the
  review and were read by no slice:
  `prms_translate/translate_domain.py` and
  `utils/transpose_netcdf.py`. 7.5's open question is answered
  under 7.5.
- `15_tests_harness.md`: 17 still present as written, 2 with a part
  fixed or changed (15.1: eight njit kernels passed as `.py_func`,
  not seven, aaa8862; 15.11: every output has a `linux-x86_64` key,
  434ae08), none fixed. 15.19 (the mypy hook) needs a run and was
  not re-checked. Two runs for step 0b: the mypy hook (15.19), and
  whether `--error-for-skips` acts in a pytest-xdist worker (15.12).
  `coverage_serial.txt` is of the code before the merge (15.3).
  `docs/design_description.md:1419` still says the keys are pinned
  for macos-arm64 only (15.11).
- `16_tests_framework.md`: 11 still present as written, 5 with a
  part fixed or changed (16.2: one of eight `ModelMPI._build` raises
  has a test, 5e3c6f8; 16.3: one of twelve serial raises has a test,
  72bbbbd; 16.9: a yaml's Map weights are loaded in the serial
  sweep, 176480b; 16.12: two consumers of one supplied input are
  compared, 023239d; 16.17: two items), 1 fixed by 023239d (16.1,
  by reading). Fourteen test files that bear on slices 1 to 4 are
  new since the review and were read by no slice; the file's header
  lists them.
- `17_tests_restart.md`: 6 still present as written, 5 with a part
  fixed or changed (17.2, 17.9, 17.10: aaa8862's three Ag tests
  that restart by supplied state on a step where `ag_frac` changes;
  17.8: one MPI restart raise has a test, 023239d; 17.11: lines),
  none fixed. `tests/test_init_replay.py` and the restart leg of
  `tests/test_time_window_mpi.py` are new and were read by no
  slice.
- `18_tests_flow_graph.md`: 9 still present as written, none fixed,
  none changed in part. Five of the six test files are unchanged;
  lines moved in `tests/test_flow_graph_build.py` (18.5, 18.7,
  18.9). Still no FlowGraph under MPI (18.6). One new test builds a
  graph and was read by no slice: `test_ucb_starfit_graph_replays`
  (`tests/test_init_replay.py:876`). Not checked: whether the
  repo's own `test_data/` still holds `drb_2yr/output_nhm_obsin`
  (18.3).
- `19_tests_ports_a.md`: 11 still present as written, none fixed,
  none changed in part. None of the 14 test files changed; the
  cited package lines moved with the hook split (19.6, 19.8,
  19.10). Two new MPI test files start the NHM on 1979-03-01, a
  start date other than Jan 1 (19.10, 12.1); they compare runs with
  each other, and which lines they run is for the new coverage
  report. The mpixarray limit named in two test comments is gone
  upstream (19.11 item 6). Four new test files that build the NHM
  of drb_2yr were read by no slice; the file's header lists them.
- `20_tests_ports_b.md`: 11 still present as written, 2 with a part
  changed (20.1, 20.6), none fixed. The 12 test files are as they
  were but for four comment lines; the Ag classes are not
  (aaa8862). 20.1: PRMSRunoffAg is still compared with answers
  under a static `ag_frac` only; the code that fixed 8.5 and 10.1
  is compared with an answer on no day `ag_frac` changes, and the
  one dynamic run of the coupled pair
  (`tests/test_restart_processes_ag.py:454`) compares two runs with
  each other. 20.6: the Ag areas are no longer restart variables;
  `ag_frac_prev` is. Not run (20.10): whether the five change
  variables of the ObsET test now agree with the answers on the
  change date.
- `21_tests_stream_temp.md`: 9 still present as written, none fixed,
  none changed in part. Seven of the 9 test files are unchanged;
  `test_tabulated_shade_is_exact` changed in form only (ee1f3fe:
  every argument listed), with the split shade functions still on
  both sides (21.3). The kernels' text did not change, so the
  no-flow exits and the `seginc_swrad < -99` branches (21.2) are as
  they were, at new lines. One docstring item added to 21.9
  (`_seg_svi` is zeroed by `allocate()`, the test says
  `init_from_params()`). New and read by no slice:
  `test_drb_stream_temp_kit_replays` (`tests/test_init_replay.py:716`)
  runs the full chain and compares a replay with the build, no
  temperature with an answer.
- `22_tests_translate.md`: 5 still present as written, 4 with a
  part changed (22.3, 22.4, 22.5, 22.8), none fixed. 22.1 stands
  and now covers a second entry point: `model_from_translation` is
  compared bit for bit with `model_from_control`
  (`tests/test_model_from_translation.py:157-185`), and neither
  with PRMS answers beyond `transp_on`; none of the six new
  translation test files opens an answer directory. 22.3: two
  "never run" items are now run by new MPI files; the raise for a
  control without `input_file` has no test. 22.4: a stale
  preprocessed file is refused in a test for
  `assemble_from_translation` and `verify_translation`, not for
  `assemble_from_control`; that the file is used is still shown by
  no test. 22.2: all 25 `tests/*_mpi.py` files now hold
  `tempfile.mkdtemp()`, and two new ones repeat the rank-0 block.
  The six new translation test files were read in part only.

All 22 findings files are re-checked. Fixed whole, by reading: 2.4,
2.8, 8.3, 8.5, 10.1, 16.1.

A finding's `Outcome:` line is left as it was; the re-check does
not close a finding.

What the merge changed, verified (written 2026-11-24 from the
`At 055b38c:` lines of the 22 files; each line has the detail and
the line numbers). This replaces the table of findings that
develop's commit messages suggested were fixed. Every result is by
reading: nothing was run.

The counts, of 275 findings: 222 still present as written (many at
new lines), 45 still present with a part fixed or changed, 6 fixed
whole, 1 not re-checked (15.19, it needs a run), 1 withdrawn at the
review (1.2). Changed 2026-11-24 by run 2 of step 0b: 15.19 has a
part fixed (the hook passes; its packages are still unpinned), so
the counts are 222, 46, 6, none not re-checked, 1 withdrawn. 15.19
is not added to the table of 45 below: its row is in the last
table.

Fixed whole (6):

| Finding | Commit | What a run or a test has not shown |
|---|---|---|
| 2.4 | 023239d | Nothing more: `.values` is no longer taken on a file-backed input at build. Q3 rests on the rule this commit replaced. |
| 2.8 | 176480b | Nothing more. Left, and small: `MapMPI.bind` builds the row form of all the entries once before it keeps its block's. |
| 8.3 | aaa8862 (after 4560ee0) | `test_runoff_ag_supplied_state` (`tests/test_restart_processes_ag.py:251`) was not run here. |
| 8.5 | aaa8862 | Fixed as a logged departure from pywatershed (`docs/MAINTENANCE.md:122-146`). No test or run reaches rain on an HRU whose `ag_frac` changes. |
| 10.1 | aaa8862 | The test that crosses the change date (`tests/test_restart_processes_ag.py:454`) was not run here. |
| 16.1 | 023239d | The coverage report was not made again (step 0b, run 1). |

A part fixed or changed (45). The finding stays open for what is
left:

| Finding | Commit | The part fixed or changed | What is left |
|---|---|---|---|
| 1.1 | 023239d | An input is no longer converted in place. | Parameters and restart state. |
| 2.6 | 01f48a6 | `close()` on a one-variable file closes the file. | A one-variable file still arrives as a DataArray; the branch that cannot be true. |
| 2.9 | dbf9c41, 023239d | The float64 one-step buffer is now a stated rule. | The scalar `time` coordinate, the lost attrs, an integer input made float64. |
| 2.14 | 176480b | Dense weights that are not 2-D raise at construction. | `time_chunk_size`; a source variable that is not 1-D. |
| 3.2 | 023239d, de04cb1 | With `start_time` / `end_time`, every input is sliced by label and a bound that is not one of its times raises. | The times between the bounds are not compared; without the two keys nothing changed. |
| 3.11 | bcfe898 | Under MPI a distributed-grid entry's `"parameters"` is used. | Forcing arrays in such an entry are still ignored; the other bullets. |
| 3.16 | 023239d | Two consumers of one supplied input are compared. | Two declarers of a parameter; a consumer against the process that produces the input; a Map whose source has no owner. |
| 3.17 | 265927d | Fourth bullet, for `output_parallel_netcdf` and `output_var_names`. | The other three bullets; `control["input_file"]` absent is a bare `KeyError`; `time_chunk_size`. |
| 3.19 | 5e3c6f8 | The lookups are made once per window; the allocation has its comment. | At the default `mpi_window_steps` of 1 a window is one step. |
| 3.21 | 72bbbbd, 5e3c6f8 | A build that raises closes its files (serial and MPI). | `Output.finalize()` runs after the closes; `_finalized` is set after `_release()`. |
| 3.22 | 023239d | Sixth bullet no longer applies (`convertible=` is gone). | The other bullets. |
| 3.24 | bcfe898, 8dc6768, 72bbbbd | The docstring on initial conditions is corrected; `f` is `ff`. | The rest. New (2d58f37): text that names `init_from_params()` where `init_state(time)` sets the default. |
| 4.6 | 176480b | A Map no longer holds the dense matrix. | The file is read once per map entry; the dim names are discarded; the example's yaml names files that hold the full matrix. |
| 4.12 | 176480b | The integer weights bullet no longer applies. | The other bullets. |
| 5.13 | 176480b | `pad_weights` reuses the entries of a `SparseWeights` argument. | A dense argument still gets a second dense matrix; a 1-D one fails at `weights.shape[1]`. |
| 5.15 | 0a94062 | The first signature in the pass-through docstring. | The other stale text. |
| 8.6 | aaa8862 | The second input no longer applies (`ag_area` is of the current step). | The first and third inputs. |
| 8.8 | aaa8862 | `restart=True` is on seven fields, not ten. | All else. |
| 8.10 | 4560ee0 | The copy of the 13-name zero list is gone. | The other repeats. New: the pervious area is computed in three places. |
| 10.9 | aaa8862 | The fourth statement (the docstring of `_pre_kernel`). | The other three. |
| 10.10 | aaa8862 | `_istep0_areas` is removed. | The rest. New: `_update_areas` writes the area formula twice. |
| 13.3 | 02f71db | The never-has-flow mask exists apart from the variable (`_never_has_flow`). | Only `init_state` reads it; the kernels still test nan, so all three consequences hold. |
| 13.8 | 176480b | The preprocessed file stores nonzero entries. | The four dense matrices and the `nhru + 1` probes of `derive_aggregation_weights`. |
| 13.13 | 02f71db | `k` is `day_number`; `_gw_sum` / `_ss_sum` are gone. | Three of the five bullets. |
| 14.10 | 176480b | `volume_map_weights` and the preprocessed file are sparse. | `astype` in `load_cbh`; `np.tile`; `write_mpi_input_file` merges in memory. |
| 14.11 | f00c409 | `seg_humidity` is packaged and judged. | `depth_alpha`, `depth_m`, `segshade_sum`, `segshade_win` are judged by no run. |
| 14.12 | 265927d | The MPI rule for output names (kept only with its store). | A name left out is still not reported. |
| 15.1 | aaa8862 | Eight njit kernels are passed as `.py_func`, not seven. | The finding, one kernel larger. |
| 15.11 | 434ae08 | Every output has a `linux-x86_64` key. | Another platform tag stops the session; `docs/design_description.md:1419`. |
| 16.2 | 5e3c6f8 | One of eight `ModelMPI._build` raises has a test. | Seven. |
| 16.3 | 72bbbbd | One of twelve serial raises has a test. | Eleven. |
| 16.9 | 176480b | A yaml's Map weights are loaded in the serial sweep. | A whole model from a yaml is loaded by one MPI test only. |
| 16.12 | 023239d | Two consumers with different units for one supplied input raise, with a test. | Two declarations of a parameter; a consumer against a producer. |
| 16.17 | dbf9c41, 023239d | Item 3: an input is compared with the supplied array by `np.shares_memory`. Item 5: the toy's hook is `init_from_params`. | `writeable` asserted for parameters only; the toy still writes through `self._obj[name].values`. |
| 17.2 | aaa8862 | Three Ag tests assert that the resume step is one where missing state would show. | Every other perfect-restart test. |
| 17.8 | 023239d | One MPI restart raise has a test. | The four serial raises and the other MPI guards. |
| 17.9 | aaa8862 | The coupled Ag pair crosses the change date of `ag_frac`, resumed by supplied state. | No test crosses it through `write_restart` and `restart_read`. |
| 17.10 | aaa8862 | The Ag tests supply every restart variable under its own name. | The nine NHM ports and the graph; no test supplies part of a group. |
| 17.11 | aaa8862 | Lines moved. New: the three supplied-state tests each define their own `make_model`. | The items as written. |
| 20.1 | aaa8862 | The class is not the one the finding describes (`_areas` in place of `_post_areas`). | PRMSRunoffAg is compared with answers under a static `ag_frac` only. |
| 20.6 | aaa8862 | First item: the Ag areas are no longer restart variables; `ag_frac_prev` is. | The second and third items. |
| 22.3 | 265927d, 8dc6768 | The raise is for a missing `input_file` only; `n_days=None` and a run without a store are now run. | The raise has no test. |
| 22.4 | 176480b | The file for a control without stream temperature is written and read; a stale file is refused in tests of `assemble_from_translation` and `verify_translation`. | Not for `assemble_from_control`; no test shows the file is used. |
| 22.5 | 176480b | Item 2: `volume_map_weights` no longer has the test's lines. | A wrong rule is still the same on both sides. |
| 22.8 | f00c409 | The "unwired leaf" test is now for the constant-shade leaf. | No `pytest.raises` for any of the nine messages. |

The eight of slice 3 are named here for the first time: its header
gives the count only. 3.14 and 3.23 also name commits (bcfe898;
72bbbbd and 5e3c6f8), for code that changed around the finding
without fixing a part of it.

Named in the replaced table, and not fixed in any part:

| Finding | Result |
|---|---|
| 3.1 | Still present. The inputs' dims check takes either order of the two dims. New path (bcfe898): a parameter from `process_dict` under MPI has its size checked and its dims not. |
| 9.3 (path 1) | Still present in the process. 8b524a3 changed the translation: a parameter left "not specified" is filled with zero on inactive, lake and swale HRUs, so path 1 is not reached there; a file that supplies a positive value on such an HRU still reaches it. |
| 10.8 | Still present. New: `ag_frac_prev` is a restart variable in no group. |
| 12.1 | Still present at a new place (`_transp_time_zero`, called from `init_state`). Its comment now says "verbatim" (4be05bc). |
| 14.2 | Still present for `assemble_from_control`. The path for a domain translated ahead of time does not have it. |
| 15.10 | Still present. f00c409 added a comparison for answers that are symbolic links; it passes a missing marker in the same way. |
| 15.15 | Still present (`tests/run_tests.sh:53-59`, `:65-81`, `:86-87`). |
| 15.19 | A part fixed, shown by a run (step 0b, run 2, 2026-11-24): the hook and the CI line both report no error (b2fab60, ee1f3fe). Left: the hook's `xarray`, `netCDF4`, `pytest` and `types-PyYAML` are unpinned. |
| 22.9 | Still present, all nine items. |

Every finding on `initialize()` was read again. develop split the
hook into `allocate()`, `init_from_params()` and `init_state(time)`,
and the `At 055b38c:` line of each such finding names the hook its
code is in now.

### 0b. Confirmation runs

Most findings say "not run". Each findings file ends with a list
headed "Fix phase, runs that confirm before fixing" (or "runs that
settle what this slice did not read"). These are the change-one-line
probes that `PLAN.md` deferred. One script per slice, shown to JLM
before it is run. A run that refutes a finding sets its outcome to
`rejected`, with the output as the reason.

Runs the re-check (step 0a) added. They belong to no one slice and
come before the scripts per slice:

1. A new serial coverage report, of 055b38c. `coverage_serial.txt`
   is of e33e217, and every "no test reaches this line" of the test
   slices (checklist T; 15.3, 16.2, 16.3, 17.8, 18.1, 18.7) was
   re-checked against it plus text searches of `tests/`. The method
   is that file's lines 1 to 3: run 1 with `NUMBA_DISABLE_JIT=1` and
   `pytest-cov --cov-branch` on every serial test except
   `tests/test_kernel_units.py`; run 2 with numba on, that file
   alone, `--cov-append`. In one process (`-n 0`): the serial suite
   is on pytest-xdist since 075d8c8. About 9 minutes at the review.
   `tests/test_up_low_regression.py::test_kernels_jitted` does not
   pass with numba off, by design. The result goes in a new file
   beside the old one (proposed name: `coverage_serial_055b38c.txt`),
   so that the report the findings cite stays as it is.

   Run 2026-11-24 by `coverage_serial.sh` (beside this file), in the
   environment `pwpx_mpi2`; the report is
   `coverage_serial_055b38c.txt`. Run 1: 1 failed (the test named
   above), 564 passed, 703 s. Run 2: 88 passed. Total: 8051
   statements, 751 missed, 88% (at e33e217: 7173, 657, 88%). The
   clone's `test_data/` was empty after the merge and was populated
   first (README "Running tests"); `oracle_populate.py` stops at
   `sagehen_5yr/sagehen_no_gw_cascades.control` (a fault in the
   oracle's file), so `ucb_2yr` needs `--domain ucb_2yr`. First
   results, read off the report:
   - 16.1 is now shown by a run: the lazy branch of `Input.advance`
     is run (`data_io.py`: only `:233` and `:354` are missed).
   - 12.1: of the time-zero block (`prms_atmosphere.py:821`,
     `:824-833`) the lines `:824-829` are now run; `:821` and
     `:830-833` are not.
   - 22.8: the branch that fills a parameter given on `one`
     (`prms_translate/parameters.py:144-153`) is run by no serial
     test. The re-check said, from reading, that a test runs it;
     the line under 22.8 is corrected.
   - 15.3, run 2026-11-25: the report is the sum of both runs, so
     run 1 was made alone (`coverage_run1.sh`,
     `coverage_run1_055b38c.txt`). It misses 1021 statements (84%)
     against 751 (88%): 270 statements are run by the units tests
     only, in `prms_canopy.py` (25), `prms_groundwater.py` (2),
     `prms_runoff.py` (109), `prms_soilzone.py` (73) and
     `prms_soilzone_ag.py` (61). The lines are under 15.3. Slices 7
     to 10, 19 and 20 named such lines by reasoning about the
     domains; they can now be read off the two reports. Nothing
     else in `15_tests_harness.md` cites the report (`tests/` is
     not measured).
   - Slice 16, compared 2026-11-25: 16.2, 16.3, 16.9 and 16.15
     are confirmed line by line (the eleven raises of 16.3 are all
     missed; the twelfth is run). 16.8: the four branches are still
     unrun; one line number of the re-check is corrected
     (`model.py:437`, not `:413-416`). New, under 16.3: unrun lines
     of the serial path that are not among the twelve, among them
     four raises of `restart_read` (`model.py:1622`, `:1627`,
     `:1634`, `:1641`), two of `set_parameters` (`:1475`,
     `:1489-1490`) and the close of a file an `Input` opened
     (`data_io.py:233`).
   - Slice 17, compared 2026-11-26: 17.8 is confirmed line by line
     for the serial model (the four raises of `restart_read`, the
     two `continue`, `process.py:497->exit`). They are the restart
     lines listed as new under 16.3: 17.8 already names them. No
     other finding of slice 17 cites the report.
   - Slice 18, compared 2026-11-27: 18.1 and 18.7 are confirmed
     line by line. One missed line is in no finding:
     `flow_graph.py:487`, the call of the optional `allocate_type`
     hook, which no node type and no test defines. 18.2 says the
     report "cannot attribute the lines" of the STARFIT types to
     one test; that still holds (the report is per file, not per
     test).
   - Slice 19, compared 2026-11-27 with both reports: 19.10 is
     confirmed for atmosphere, snow, solar geometry and hydraulic
     geometry. Two results beyond it, recorded under 19.10:
     (a) the summer-to-winter changeover of canopy
     (`prms_canopy.py:425-434`) is run by no regression test,
     because `transp_on` in `test_data/drb_2yr/output` is 1.0 on
     every day at every HRU (a probe of the answer files; all
     three domains have `transp_beg == 1`, `transp_end == 13`);
     canopy has 25 statements that only the units test runs, the
     channel none. (b) A serial test now takes the `elif` of the
     atmosphere's first-step block (`prms_atmosphere.py:824-829`).
     For the fix phase: a canopy regression fed from
     `drb_2yr/output_transp_frost`, where `transp_on` turns off and
     on, would reach the block (that directory holds the full
     set of answers, `hru_intcpstor.nc` among them).
   - Slice 20, 2026-11-27: 20.2 and 20.12 are confirmed line by
     line (recorded under each). Answered: 10.4 (no regression run
     reaches the capped branch `prms_soilzone_ag.py:2131`), 9.3
     path 1 (`pref_flow_infil_frac` is zero on all of drb_2yr), and
     the "not read" of 20.2 (no test anywhere builds a model with
     closed depressions: `prms_runoff.py:1945`, `:2082-2093`). New:
     `prms_runoff.py:3027`, PRMSRunoffAg's budget line for the
     changeover flag False, is run by nothing. Cases the regression
     domains lack and only the units tests run: a swale, a lake or
     inactive HRU in the Ag soil zone, a non-LAND HRU in runoff,
     impervious evaporation above the available ET, the
     contributing area at `carea_max`, an Ag iteration that ends
     other than by convergence. These account for most of the 243
     statements of runoff and the two soil zones that only the units
     tests run.
   - Slice 21, 2026-11-27: 21.2, 21.3 and 21.8 are confirmed. The
     rows of `prms_stream_shade.py` and `prms_stream_temp.py` are
     the old rows, number for number after the line shifts: the test
     files new since the review reach nothing more in the
     stream-temperature group. Named for the first time:
     `prms_stream_temp.py:834-841` (the block under
     `if track_energy_fluxes:`) is run by no test.
   - Slice 22, 2026-11-27: 22.8 is confirmed line by line, and
     both parts of the re-check of 22.4. New, in code added since
     the review: `prms_translate/assemble.py:209` (the early return
     of `prms_parameter_defaults` for a parameter set without
     `pref_flow_den` or `hru_type`) is run by no test; never taken:
     a kit without the `nhru` grid (`355->364`), a block of HRUs
     without a preprocessed file (`778->785`), `verify_translation`
     without a preprocessed file or without one forcing file
     (`832->837`, `:839`).
   - Code slices 1 to 3, 2026-11-27: slices 1 and 3 hold no
     statement that rests on coverage (their "why did no test catch
     this" went to slices 15 to 17, done above). Slice 2: the fix of
     2.4 is now supported by a run (the serial tests run the lazy
     branch of `Input.advance`); 2.6 agrees with the report
     (`model.py:933`, `data_io.py:233` unrun). Raises run by no
     serial test and named for the first time:
     `discretization.py:85`, `maps.py:232`, `data_io.py:354`,
     `units.py:276`. The serial identity of
     `Discretization.decompose` is still run by no serial test.
   - Code slices 4 to 6, 2026-11-27: every statement confirmed;
     nothing new. `model_contract_graph.py` and the three STARFIT
     node files have the old rows, number for number; `config.py`
     is at 61% (was 17%), and no serial test loads a yaml that
     names a process (`config.py:155-170`).
   - Code slices 7 to 10, 2026-11-27: every statement confirmed;
     nothing beyond what slices 19 and 20 recorded. The question of
     10.4 ("by which test" the capped branch runs) is answered
     under it: the units tests alone.
   - Code slices 11 to 14, 2026-11-27: confirmed. The rows of
     `prms_snow.py` and `prms_solar_geometry.py` are the old rows,
     number for number; slices 13 and 14 point to 21 and 22. One
     part changed, under 12.1: a serial test now starts in a month
     that is not `transp_beg`, so "every test starts on day 1-10 of
     a month equal to `transp_beg`" no longer holds; the case of
     12.1 itself is still in no test (`prms_atmosphere.py:821`).
   - Done 2026-11-27: every "no test reaches this" statement of the
     22 findings files is compared with the two reports. No finding
     is refuted. Corrections made on the way: under 22.8
     (2026-11-24), 16.8, 19.10 and 12.1.
2. The mypy pre-commit hook (15.19, Q42).

   Run 2026-11-24, both in the environment `pwpx2`, from the clone's
   root:
   - `pre-commit run mypy --all-files`: `mypy (pws_phoenix)...Passed`,
     exit code 0.
   - The CI line, `mypy --check-untyped-defs --ignore-missing-imports
     pws_phoenix/ tests/ examples/` (mypy 2.4.1, numpy 2.4.6, xarray
     2026.7.0, pytest 9.2.0): `Success: no issues found in 147 source
     files`, exit code 0.
   - The 34 errors of e33e217 are gone, by b2fab60 and ee1f3fe:
     `.pre-commit-config.yaml` is the same at both commits. Commits
     no longer need `SKIP=mypy`.
   - Left for Q42: the hook's `xarray`, `netCDF4`, `pytest` and
     `types-PyYAML` are unpinned. The versions in the hook's
     environment were not read (outside the project directory).
3. Whether `--error-for-skips` acts in a pytest-xdist worker
   (15.12).

   Run 2026-11-25 in the environment `pwpx2`, on six probe tests in
   three temporary files under `review/` (deleted after). The option
   is a plugin's (`pytest-error-for-skips`, `environment.yaml:89`),
   so `tests/conftest.py` plays no part and the files did not need
   to be in `tests/`.
   - It acts in a worker: with `-n 4 --dist loadfile
     --error-for-skips` a `skip` mark, a `skipif` mark and a
     `pytest.skip()` call inside a test each end as an error or a
     failure (`Forbidden skipped test`, printed with `[gw0]`), exit
     code 1. The same with `-n 0`.
   - It does not see a module-level skip, in a worker or in one
     process: `pytest.skip(..., allow_module_level=True)` and
     `pytest.importorskip` of a missing module stay `SKIPPED`, and
     a run of only those plus one passing test exits with code 0.
     15.12 said this from a comment in the tests; it is now shown.
     No test file uses either today (grep, step 0a).

The scripts per slice (`confirm_NN_<slice>.py`, beside this file;
the result is a dated line under each finding):

- Slice 1, run 2026-11-27 (`confirm_01_foundations.py`, env pwpx2;
  the file has no list of runs, so the findings that rest on reading
  were run): 1.1, 1.4, 1.5, 1.8 to 1.13 confirmed. 1.6 confirmed in
  part: a budget component that holds a `parameter` beside a
  variable, a float32 field or a 2-D field raises a numba
  `TypingError` at the first step, but the finding's example (an
  input beside a variable) runs without error, because the input's
  one-step buffer is writable. Under 1.13 one detail is corrected
  (`degF * 2` stays in `degF`; `degF * inch` goes to kelvin). No
  finding is refuted. Not run: 1.3 (run by JLM 2026-11-15), 1.7
  (needs MPI), 1.14.
- Slice 2, run 2026-11-27 (`confirm_02_grids_io.py`, env pwpx2;
  no list of runs in the file either): 2.1, 2.2, 2.3, 2.6 (its
  second case), 2.10, 2.11, 2.13 confirmed as written. Corrected
  parts: under 2.9 the attrs are not lost (xarray 2026.7.0 keeps
  them through `np.nan * first`; the scalar `time` coordinate and
  the float64 buffer of an int64 input are confirmed); under 2.7 a
  nan is cast to 0 on arm64, so the element flows to element 0
  instead of becoming an outlet; under 2.14 `time_chunk_size=0`
  now raises at build, from zarr 3.3.0, and the half-built `Output`
  raises `ZeroDivisionError` in `__del__`. No finding is refuted.
  Not run: 2.5 and 2.12 (need MPI; 2.5 is a hang, so its run needs
  a time limit), 2.15.
- Slice 3, serial cases, run 2026-11-28
  (`confirm_03_model_serial.py`, env pwpx2): 3.1, 3.2, 3.3, 3.4,
  3.5, 3.8, 3.11, 3.12, 3.16, 3.17, 3.18 confirmed for their serial
  cases. 3.22: four bullets confirmed; the bullet on a
  `Discretization` whose dim is not its key is not as written (the
  model builds, and the grid's dataset holds both dims). No finding
  is refuted.
- Slice 4, 2026-11-28 (`confirm_04_config_contract.py`, env pwpx2):
  4.1 to 4.3 and 4.5 to 4.12 confirmed; 4.4 needs `ModelMPI`. Not
  as written: the first bullet of 4.5 (as 3.22) and one example of
  4.12 (`params.nc` and `./params.nc` give equal paths; a path with
  `..` does not). New detail under 4.2 (the misspelled
  `topo_one_base` is silent or raises, by the data) and 4.8 (two
  kinds of key give a drawing without the node and exit code 0). No
  finding is refuted.
- Slice 5, 2026-11-28 (`confirm_05_flow_graph.py`, env pwpx2, on a
  5-segment network made in the script): 5.1 to 5.5, 5.7 and 5.9 to
  5.14 confirmed; 5.3 in pywatershed too. 5.6 needs `ModelMPI`. The
  numbers of 5.1: with `n_substeps=1`, 40 of 50 cfs are lost and the
  budget closes. Not as written: a `node_type` code that no type has
  (5.5) gives nan and `budget="error"` raises on it. No finding is
  refuted.
- Slice 6, 2026-11-28 (`confirm_06_starfit.py`, env pwpx2, three
  reservoirs of the STARFIT test data): 6.1 to 6.6, 6.8 and 6.9
  confirmed; 6.2, 6.3 and 6.4 in pywatershed too. 6.7 and 6.10 are
  reading. None needs MPI. Detail not in the text: `NORhi_min` is
  `-inf` in the test data, so with a nan NOR parameter (6.2) the
  port's release equals that of the right parameters, and
  `nor_midpoint_initial_storage` returns `-inf`. No finding is
  refuted.
- Slice 7, 2026-11-28 (`confirm_07_small_ports.py`, env pwpx2, small
  Models made in the script): 7.1, 7.2, 7.4, 7.5 and 7.7 to 7.9
  confirmed; 7.1 and 7.2 in pywatershed's canopy kernel too. 7.3
  (topic T6): in pywatershed's drb_2yr answers `pkwater_ante` and
  `pk_ice_prev + freeh2o_prev` fall on opposite sides of 2.23e-16 on 4
  HRU-days, and on none of the 19,843 where the test decides
  something; the port's own snow was not run. 7.6 needs `ModelMPI`.
  7.10 to 7.12 are reading. No finding is refuted.
- Slice 8, 2026-11-28 (`confirm_08_runoff.py`, env pwpx2, on
  fgr_ag_2yr and three HRUs of drb_2yr): 8.1, 8.2, 8.4, 8.6 and 8.7
  confirmed. The numbers of 8.1: in the model built from
  `spinup.control` the canopy puts out 5897.29 acre-inches of
  changeover water on 7 days and runoff receives none of it. The fix
  of 8.5 (aaa8862) holds in the case no test reaches: `ag_frac`
  changed on a day with rain on all 177 agricultural HRUs, four ways,
  budget in error mode. Not as written: the division by zero of 8.6
  reaches the caller as a `SystemError` that carries the
  `ZeroDivisionError` (kernels compiled `parallel=True`); the same
  must hold for every hru kernel. None needs MPI. No finding is
  refuted.
- Slice 9 (`confirm_09_soilzone.py`, run 2026-11-28): 9.1, 9.2, 9.3
  (both paths) and 9.6 confirmed. 9.4 is NOT as written: a zero
  `hru_frac_perv` gives no error; the HRU's infiltration is lost on
  every day (residual equal to `infil_hru`) and `cap_waterin` is nan.
  This changes what was noted under slice 8: a division by zero in the
  BODY of a `prange` loop gives inf or nan silently; only one in an
  njit function called from the loop gives the `SystemError` of 8.6
  (shown in the script). 9.5 in part: the nan reaches
  `pref_flow_stor`, `ssres_stor`, `soil_moist_tot`, `dunnian_flow` and
  `sroff`, not `soil_moist`. New in 9.6: the mixed pair fails runoff's
  budget at step 0 under `budget = "error"`. Not run: 9.7, 9.8
  (reading), pywatershed's side of 9.5, runoff's read in 9.2. None
  needs MPI.
- Slice 10 (`confirm_10_soilzone_ag.py`, run 2026-11-28, the whole fgr
  domain): 10.2 (589.8 inches lost on 101 HRUs in 731 days with the
  flag True), 10.3 (`sroff` gains 1829 inches where `dunnian_flow`
  sums to 1277), 10.4 (28,481 HRU-days with `iter_end_status` -9 and a
  residual of `ag_irrigation_add * ag_frac`), 10.6 (lake in a
  one-process Model; lake and inactive HRU in the coupled pair; the
  assert), 10.7 and 10.8 confirmed. The fix of 10.1 holds across the
  change of `ag_frac` at step 366. Conditions found: 10.7 is not
  reached by the fgr files (no -1.0 where `ag_frac > 0`); 10.8's ag
  pair needs init fractions above 0; 10.9's redistribution on a day
  with no change is round-off (1.8e-14). Not run: 10.5 (MPI), the `c3
  == 0.0` raise of 10.9, 10.10.
- Slice 11 (`confirm_11_snow.py`, run 2026-11-28, the whole drb
  domain): 11.1 (`pkwater_equiv` supplied alone leaves whole as
  `snowmelt` on step 0 on all 765 HRUs, residual -5.0; the guard
  passes -1.0 and nan), 11.4, 11.5 (no error; `snowcov_area` of 1e-284
  from memory outside the array), 11.6 (the season flags after a June
  start; trace snow delivered twice on 755 HRUs) and item 3 of 11.7
  confirmed. NOT confirmed as written: 11.2. A zero row of
  `soltab_horad_potsw` under a pack gives no error and no nan in the
  outputs, because the division is in the body of the `prange` loop
  (the 9.4 result); the port does there what pywatershed does. 11.3
  measured: the two pack tests differ on 3 HRU-days of drb, all with
  `cov_type` 3, so no answer changes. Not run: the MPI halves of 11.1
  and 11.2 (3.7), the October 1 reset of 11.6, 11.8.
- Slice 12 (`confirm_12_atmosphere.py`, run 2026-11-28, the whole drb
  domain): all confirmed, none refuted. 12.1 (a start on April 5 with
  `transp_beg = 4` leaves `transp_on` 0 for 8 to 12 days per HRU when
  `transp_tmax` is 500; with drb's 1.0 no day differs; pywatershed's
  side is read, not run), 12.2 (an adjustment of 0 labelled `degC`
  becomes 32), 12.3 (10 degC becomes 122), 12.4 (with copies, 186 of
  366 days differ on a steep HRU facing north at 49 N and 60 N, `solt`
  up to 2 times; none on drb), 12.5, 12.6, 12.7 (365-row tables and a
  one-row monthly parameter: no error, values from outside the array).
  12.8 measured: `compute_soltabs` at 114,958 HRUs peaks at 7.45 GB
  (22 arrays of `(366, nhru)`), 8.3 s. Not run: 12.9, 12.10, the MPI
  side of 12.5 (3.7).
- Slice 13 (`confirm_13_stream_temp.py`, run 2026-11-28, drb): all
  confirmed, none refuted. 13.1 (an explicit 1-based `seg_close`
  changes the weights row of all 40 segments without HRUs), 13.2 (drb
  as it is has no such confluence; with 3 HRUs taken off, segment 86
  is nan while it carries 23 to 3572 cfs, and the segment below is off
  by up to 0.58 degC), 13.3 (a supplied `seg_tave_water` only unmasks
  the never-has-flow segment; one nan or -99.9 input on one day leaves
  the segment nan to the end), 13.4 (`gw_tau = 400` changes the next
  segment's `seg_tave_gw` by up to 2.47 degC from step 367), 13.5 (the
  hooks; new: a `gw_silo` in `process_dict` is ignored with no error),
  13.6 items 1, 2, 4. Timed on drb and multiplied out: 13.8 is about
  2.4 minutes but 210 GB at NHM scale, so memory is the limit; 13.9 at
  most about 16 minutes; 13.11 0.68 s for the first step. Not run:
  13.10 (MPI), 13.7, 13.12, 13.13, the restart-file half of 13.5, the
  two cases that write or read past an array.
- Slice 14 (`confirm_14_prms_translate.py`, 2026-11-28): 12 of 14
  findings probed and confirmed, none refuted, 14.10 measured. 14.1:
  drb's file has one parameter with units `precip_units`
  (`ppt_zero_thresh`, declared by no class); with it removed and
  `precip_units` = 1 the model builds under `units = "check"` with
  `prcp` stamped inches. 14.2: a `tmin` file that starts a year late
  is served from its row 0 on day 0 and the run stops with
  `IndexError` after 366 steps; as the first input it makes a 366-day
  run with no message. 14.3: `dprst_flag ` with a trailing blank
  selects the NoDprst classes. 14.4: 12 physics flags and `model_mode
  = GSFLOW` change nothing. 14.5: 46 of drb's 148 parameters reach
  nothing. 14.8: a reversed `segment_order` without stamps verifies
  and is used; a file with NO attributes verifies but stops the
  assembly at `KeyError: 'n_target'`. 14.10: `load_cbh` peaks at 7.0
  times its result (near 110 GB per file at 114,958 x 17,167). 14.11:
  no registered class's declaration disagrees with the translated
  metadata units (372 pairs); `tsi` is a `parameter_internal`, `lso`
  is nothing. 14.14: only `*_dynamic` entries carry `force_default`;
  the monthly rows are contiguous. Not run: 14.9 and the MPI half of
  14.12.
- Slice 15 (`confirm_15_tests_harness.py`, 2026-11-28; one probe again
  in env pwpx_mpi2): 14 of 20 findings probed and confirmed, item 1 of
  15.20 not shown, none refuted. 15.1: in a run of
  `tests/test_kernel_units.py`, `run_compiled` with `func=` never runs
  a Dispatcher (eight njit kernels as Python bodies). 15.4: the 88
  cases pass with every `calculate` replaced by a function that
  raises. 15.5: a marked line that ran passes; six of the seven marked
  lines have no reason on the line, not five. 15.6, 15.7: shown with
  functions written for the probe. 15.8: 9 of 20 classes with an njit
  `_calculate` are named in no units test. 15.10: a data root with no
  marker file passes `check_oracle_pins`. 15.11: a tag of
  `macos-x86_64` gives nine problems, `cygwin` a `KeyError`. 15.15:
  both `-only` flags print `ALL SUITES PASSED`; a `-k` name that
  selects nothing ends `25 SUITE(S) FAILED`. 15.16: 365 days, to Dec
  30; 366 days raise nothing, the `np.arange` length is wrong for 172
  of the `n` up to 5000. 15.17: three toy parameters changed, the
  answers the same bit for bit. 15.18: `ts` matches both kinds of
  message. 15.20 item 1: the dense product and the Map's sum agree bit
  for bit on drb_2yr. Not probed: 15.3, 15.12, 15.19 (run earlier),
  15.13 (MPI), 15.14.
- Slice 16 (`confirm_16_tests_framework.py`, 2026-11-29): 9 of 17
  findings probed, none refuted; one statement of 16.12 not met for
  one unit. Each probe changes the package in its own process and runs
  the named test there. 16.4: `tests/test_up_low_regression.py` passes
  with `Lower` holding a copy of `param_shared_name` in `_refs`. 16.5:
  the convert test passes with `param_up_0` left in percent, and with
  it multiplied by 100. 16.6: `tests/test_output_finalize.py` passes
  with `finalize()` leaving `_finalized` False (pytest records the
  exception in `__del__` as a warning). 16.8:
  `test_full_chain_contract` passes for 31 of 38 names removed from
  every category. 16.10: `is not` is True while the two arrays share
  memory; other labels on the dim store a new array. 16.11:
  `test_leaky_none_is_silent` passes with 6 budget warnings issued;
  `budget_rtol` in no test. 16.12: the registry holds
  `test_restart_processes`'s `HumidityCarrier` when the units walk
  runs; a wrong `MCM`, `Mcf` or `cal/cm^2` passes four units test
  files, a wrong `acres` stops 7 kernel units cases. 16.16: another
  valid order passes `TestTopologicalOrder`. Not probed: 16.1 (fixed),
  16.2, 16.3, 16.9, 16.15 (coverage, earlier), 16.7 (MPI), 16.13,
  16.17.
- Slice 17 (`confirm_17_tests_restart.py`, 2026-11-29): 17.1 to 17.4
  confirmed, one case of 17.8, none refuted. The probe puts a function
  in place of `perfect_restart` in its own process and runs the 10
  tests that call it: both runs are stepped and compared after every
  step with the budget variables, and the warm half is run again once
  per restart variable (120 runs) and per hook array with that one NOT
  restored. 17.1: the daily STARFIT graph differs on the first resumed
  step only (6.1) and passes; `ss_silo` not restored is seen by
  neither stream-temperature test and `gw_silo` only by the full
  chain (`gw_tau` 45, `ss_tau` 15: a silo is filled again after `tau`
  steps); six restart variables differ on early steps only. 17.2: in
  37 of the 120 runs nothing differs at any step; no test sees 7 of
  snow's 24 flags, `tmax_sum` and `transp_check`, five of runoff's
  seven, `hru_intcpstor`, `pref_flow_stor`, `seg_tave_water`,
  `ag_frac_prev`, `ag_soil_lower` (the lists are under 17.2). 17.3:
  no test sees a lost accumulator; with the budget variables compared
  the recipe as it is agrees at every step. 17.4: the guard passes
  with `restart=True` on an input; `tests/test_restart.py` alone
  holds 12 classes and lacks 13 that declare restart content. 17.9,
  run for the first time: a restart written by a warm-started model
  resumes bit for bit in all 10 tests; no variant drops a base's
  flag. Found on the way, under 2.10: with netCDF4 alone a later open
  of drb's `parameters_dis_seg.nc` does not return when two handles
  are open and one is closed; the first run of this script stopped
  there, and the probe now closes each model's grid file before the
  next build. Not probed: 17.5, 17.7, the MPI halves of 17.6 and
  17.8 (MPI); 17.10, 17.11 (reading, text scans).
- Slice 18 (`confirm_18_tests_flow_graph.py`, 2026-11-30): 18.1,
  18.2, 18.3, 18.4 (items 2 and 4) and 18.9 item 6 confirmed, none
  refuted. A changed kernel is a new njit function compiled in the
  probe's process from the module's source with one passage replaced;
  each has a control that fails or a direct check. The six FlowGraph
  test files (55 tests) pass with: the storage diversion's sink
  subtracted from storage (18.1); the obsin latch gone (18.3); the
  outlet mask of `outflows` inverted (18.4); the daily STARFIT type's
  unit factors left at 1.0 in a cfs graph (18.2). Not as written: the
  request of 18.1 does change the answers (by at most 3.6e-12; storage
  is exactly 0 on 982 reservoir-days), so "the same float" holds only
  for the larger storages. 18.4 item 4: of 34 variables written by the
  cfs and the cms scenario, `lake_storage_old` alone is not as its
  declared units say (6.5). Answered from data: 44409 IS compared with
  PRMS in the mixed test (18.5 item 1); no nan in the STARFIT
  reference means or the parity series; 6 of the parity test's 15
  reservoirs spill and none empties; the obsin answers and gage
  observations are in `test_data/drb_2yr`, unpinned (18.3). 18.9 item
  6: six arrays of the session's drb data and three class attributes
  end read-only. Not probed: 18.6 (MPI), 18.7 (coverage), 18.8
  (reading). Left for the fix phase: pywatershed's hourly node driven
  at 24 substeps (18.2).
- Slice 19 (`confirm_19_tests_ports_a.py`, 2026-12-01): 19.2, 19.7
  and the counts of 19.4 confirmed, none refuted. A change is an
  attribute of a class replaced in the probe's process, with the
  test files run by pytest in that process. The nine serial files of
  the slice (28 tests) and 15 more serial files (139 tests) pass with
  the cold-start default of `gwres_stor` at 0.0: all 53 models with a
  groundwater process have it supplied or restarted (19.7).
  `test_segment_order_is_dis_derived` passes on an order that repeats
  one segment and leaves one out, or not, by what `np.empty_like`
  returns (54 of 200 calls in one run, 200 of 200 in another); the
  `snow_disk` comparison does not pass on it (19.2). Not as written:
  the example of 19.8 (with Full's `_set_depth_params` removed the
  test stops on `assignment destination is read-only`: a supplied
  parameter is read-only in `init_from_params`; given 0.5 and 0.2,
  Full's depth is the power law bit for bit); in 19.1, the channel
  alone and the `snow_disk` chain both meet 1e-14 against
  pywatershed's answers (1e-7 for `seg_stor_change`), so the
  document's 1e-13 is met though no test asserts it, and another
  valid order (453 of 456 positions changed) leaves all six outputs
  bit for bit the same. Answered from data: all 36 snow variables are
  bit for bit with pywatershed's numpy path on all 731 days outside
  the 9 HRUs the test's rule excuses (19.4: `N_STEPS = 731` and every
  variable would pass); `transp_on` is 1 on every HRU on 1980-12-31
  (19.6); the 63 answer files the slice reads hold no nan. Under
  2.10: as the package is, the script stopped twice at a netCDF open
  that does not return, so every run of it loads the grid files and
  closes them. Not probed: 19.3, 19.9, the MPI items of 19.5 and 19.6
  (MPI); 19.10 and the canopy edit of 19.5 (coverage); 19.11
  (reading). Left for the fix phase: a supplied pack on day 1 of the
  snow A/B test (19.4).
- Slice 20 (`confirm_20_tests_ports_b.py`, 2026-12-01): 20.7, 20.9
  and the counts of 20.4 confirmed, and from the data 20.2 and the
  precondition of 20.8; none refuted. A change is an attribute of a
  test module or of a class replaced in the probe's process, with
  the test files run by pytest in that process. `test_iteration_ran`
  passes when no day has a second pass (the largest `iter_count` is
  then 1); the every-step comparison does not pass in that run
  (20.7). Two of the three cases of `test_static_init_quantities`
  never call `np.testing.assert_allclose` (20.9). Answered by runs
  no test makes: PRMSRunoffAg alone, and the live pair with
  PRMSSoilzoneAgObsET, on `output_analysis/` with the dynamic
  `ag_frac` and `budget = "error"`: nothing raises (residuals at
  most 1.11e-15 and 1.75e-14) and every answer variable is within
  the tests' tolerances before, on and after the change day
  2001-01-01, so 8.5 and 10.1, fixed by aaa8862 by reading, are now
  shown by a run (20.1). The mask hides no difference: the two Ag
  soil-zone files and the chain pass with `NOT_AG_ONLY_NAMES` empty,
  and the masked variables are within tolerance on the ag HRU-days
  alone (20.3). The chain passes with all 55 soil-zone variables
  (20.4). The five change variables agree on 730 days and on the
  change day differ on 41 to 98 HRUs (20.10). Answered from data: no
  domain in `test_data/` has a closed depression or an HRU that is
  not LAND; sagehen_5yr alone has `sat_threshold < 999` and
  `pref_flow_den > 0` (all 128 HRUs), its answers hold dunnian flow
  and preferential flow, and no test names it (20.2); `iter_count`
  reaches 28 of a limit of 100, and the end statuses 1, 2 and -9
  never occur (20.12); `aet_observed` is -1.0 on no ag HRU-day
  (10.7); the 583 answer files the slice's four directories hold
  have no nan. Under 2.10: the grid files are loaded as in slice 19;
  the script ran once with no stop. Not probed: 20.5, 20.11 (MPI);
  20.6, 20.13 (reading). Left for the fix phase: a soil-zone
  comparison on sagehen_5yr (20.2); the change day on an HRU that is
  not dry (20.1).
- Still to write: ONE script for the cases that need MPI, run under
  `mpirun` in env pwpx_mpi2 with a time limit (2.5, 3.7 and 3.8 are
  hangs): 1.7, 2.5, 2.12, 3.6, 3.7, 3.9, 3.10, 3.13, 3.14, 3.19,
  3.20, 4.4, 5.6, 7.6, 10.5, 13.10, 14.9, 15.13, 16.7, 17.5, 17.7,
  18.6 (a first FlowGraph under `ModelMPI`: a new test, not a probe),
  19.3, 19.9, 20.5, 20.11 and the MPI halves of 3.1, 3.8, 3.11, 3.17,
  14.12, 16.4, 16.5, 17.6, 17.8, 19.5, 19.6 (17.5, 19.9 and 20.11
  are hangs too; 20.11 is 19.9 in four more files); later slices add
  to this list.
- For a later "review transparency" pass (JLM, 2026-11-28; not this
  session, it edits `tests/`): results that the code relies on and
  that no fix will change become reference-behavior tests, in the
  manner of `tests/test_ref_behaviors.py`. Collected so far:
  - xarray keeps attrs through `np.nan * first`
    (`data_io.py:172`; 2.9).
  - An input's one-step buffer is writable and the supplied array
    is read-only (2.3; why the example of 1.6 does not fail).
    Turned around if 2.3 is fixed.
  - The cast of nan to an integer differs by processor (2.7), until
    `topological_order` raises on nan.
  - `Dataset.__setitem__` aligns by label and fills nan (3.3),
    until the Model checks the labels.
  For a finding that is a defect, the probe's case is the first
  draft of the test that arrives with its fix.

## The groups

Every finding is in exactly one group.

| # | Group | Findings | Input |
|---|---|---|---|
| 1 | Units machinery: a patch applied twice, `radians` equal to `fraction`, a lazy input converted | 1.1, 1.3, 1.13, 2.4, 3.6, 3.16, 15.7, 16.1, 16.5, 16.12 | short |
| 2 | Unit declarations that do not match the values | 5.4, 5.11, 6.6, 6.7, 12.2, 12.3, 14.1, 14.11 | short |
| 3 | Kernel units harness, and tests for the remaining kernels | 15.1, 15.2, 15.3, 15.4, 15.5, 15.6, 15.8, 15.9, 15.18 | none; disc for the new kernels |
| 4 | Under MPI one rank raises alone and the others wait | 2.5, 3.7, 3.8, 15.13, 16.7, 17.5, 19.9, 20.11, 21.7, 22.2 | disc, then none |
| 5 | Other serial and MPI differences in the Model | 1.7, 2.3, 2.11, 2.12, 3.9, 3.10, 3.13, 3.17, 3.20, 3.23, 4.4, 10.5 | short; disc for 3.9, 3.23, 10.5 |
| 6 | A serial-only process placed on the distributed grid | 5.6, 7.6, 13.10 | short |
| 7 | Supplied data never checked: dims, time axes, labels, index parameters | 1.4, 2.9, 3.1, 3.2, 3.3, 3.18, 11.5, 12.7, 13.4, 14.2 | disc, then none |
| 8 | Unknown keys, and errors that come late and name nothing | 2.14, 3.11, 3.12, 3.15, 3.22, 4.1, 4.2, 4.3, 4.5, 4.12, 16.9 | short |
| 9 | Network order and stamped artifacts taken on trust | 2.7, 7.5, 7.7, 13.1, 14.8, 16.16, 19.2, 22.4 | short |
| 10 | Declarations: `DataArrayMeta`, budgets, the registry | 1.5, 1.6, 1.8, 1.9, 16.11, 17.4 | short |
| 11 | Contract graph | 4.7, 4.8, 4.9, 4.10, 4.11, 16.8, 16.15 | none |
| 12 | Restart mechanics and its tests | 3.4, 3.5, 6.1, 11.4, 12.6, 13.3, 13.5, 17.1, 17.2, 17.3, 17.7, 17.9 | short; disc for 13.5 |
| 13 | Supplied initial state and state groups | 7.4, 8.3, 8.4, 9.1, 9.2, 10.8, 11.1, 17.10, 19.7, 20.6 | short |
| 14 | Output writer and file handles | 2.1, 2.2, 2.6, 2.10, 2.13, 3.21, 16.6, 17.6 | short |
| 15 | Memory and build time at NHM scale | 2.8, 3.14, 4.6, 8.11, 12.8, 13.8, 13.9, 14.9, 14.10 | disc |
| 16 | Compile time and per-step cost | 1.10, 1.11, 1.12, 3.19, 5.8, 5.12, 13.11 | none |
| 17 | Departures from pywatershed that are not logged | 5.1, 5.3, 5.7, 6.2, 6.3, 6.4, 9.5, 11.2, 12.1, 13.7 | short |
| 18 | pywatershed quirks kept with no comment | 5.14, 6.5, 6.9, 7.8, 7.9, 8.6, 8.7, 9.3, 9.4, 10.2, 10.3, 10.4, 10.6, 10.7, 11.6, 12.4, 12.5, 13.2, 13.6 | none; short for what to report upstream |
| 19 | Canopy, snow and runoff coupling: `pkwater_ante`, the changeover flag | 7.3, 8.1, 8.2, 11.3 | disc |
| 20 | One buffer with two writers: the Ag areas, `hru_frac_perv` | 8.5, 9.6, 10.1, 20.1 | disc |
| 21 | Inactive and lake HRUs | 7.1, 7.2, and the "inactive HRUs" notes of slices 8-13 | disc |
| 22 | FlowGraph contract and its tests | 5.2, 5.5, 5.9, 5.10, 5.13, 6.8, 18.1, 18.4, 18.5, 18.8 | none; short for 5.9 |
| 23 | Translation layer: values dropped or changed with no message | 14.3, 14.4, 14.5, 14.6, 14.7, 14.12, 14.13, 22.1, 22.3, 22.5, 22.6, 22.7 | short; disc for 14.4, 22.1 |
| 24 | Tests that cannot fail, or that compare too little | 16.4, 16.10, 16.13, 16.14, 19.3, 19.4, 19.5, 19.6, 19.8, 20.3, 20.4, 20.5, 20.7, 20.8, 20.9, 20.10, 21.1, 21.3, 21.4, 21.5, 21.6 | none; short for 20.3, 21.4 |
| 25 | Guards with no test showing that they raise | 16.2, 16.3, 17.8, 18.7, 19.10, 20.12, 21.8, 22.8 | none |
| 26 | Physics and configurations the test data never run | 15.14, 15.16, 15.17, 18.2, 18.3, 18.6, 20.2, 21.2 | disc |
| 27 | Test harness and CI | 15.10, 15.11, 15.12, 15.15, 15.19 | short |
| 28 | Stale docstrings, comments and `docs/PORTS.md` rows | 1.14, 2.15, 3.24, 5.15, 7.10, 8.8, 9.7, 10.9, 11.7, 12.9, 13.12, 14.14, 15.20, 16.17, 17.11, 18.9, 19.1, 19.11, 20.13, 21.9, 22.9 | none |
| 29 | Repeated or unused code | 6.10, 7.11, 7.12, 8.9, 8.10, 9.8, 10.10, 11.8, 12.10, 13.13 | short |

Withdrawn: 1.2.

Links between groups, where a fix in one changes another:

- Group 2 comes before the new kernels of group 3 (6.6, 6.7 and
  12.2 block the STARFIT and atmosphere units tests).
- Group 4's mechanism decides how the data-dependent raises of
  groups 7, 13 and 17 are written (each is a raise on one rank).
- Group 13 and group 12 share the supplied-state and restart code.
- Groups 20 and 21 both need one rule for `hru_frac_perv`.
- Group 25 and group 26 add tests for cases that groups 7-9, 13
  and 17 add guards for: write the guard and its test together.
- Each test finding answers "why did no test catch this?" for a
  code finding. A code fix cites its test finding and the two are
  closed in one pull request.

## Decision queue for JLM: short questions

Each has Claude's recommendation. A question drops out if step 0
finds its finding fixed or refuted.

Units (groups 1, 2)

- Q1 (1.1, 3.6). How does a second reconcile know an array was
  already converted? Recommend: a marker attr written at conversion
  (for example `units_converted_from`), read before
  `units_patch`.
- Q2 (1.3). Should `same` and `affine` refuse an angle key
  (`radians`, `degrees`) against `fraction` / `none`? Recommend
  yes.
- Q3 (2.4, 16.1). Should a file input with `load=False` stay lazy
  at build, so that `"convert"` raises on it as the rule says?
  Recommend yes; `test_convert_file_input` then expects the raise.
- Q4 (6.6). Units of `io_to_cms` / `cms_to_io`: `none`, or a new
  key? Recommend `none`. The NOR `alpha` / `beta` become `percent`.
  The daily type's `lake_release_sub` (cfs between days under a
  `cms` declaration) needs a look at the code together.
- Q5 (12.2, 14.11). Add `delta_degF` to the vocabulary and declare
  `tmax_cbh_adj`, `tmin_cbh_adj`, `tmax_allrain_offset` with it,
  with three by-name entries at the PRMS boundary? Recommend yes.
- Q6 (12.3). `temp_units`: drop the conversion branch and raise
  `NotImplementedError` when `temp_units != 0`? Recommend yes.
- Q7 (14.1). Check `precip_units`, `temp_units`, `elev_units`
  directly in `load_parameters` and pass them to `load_cbh`?
  Recommend yes.

Serial and MPI (groups 5, 6)

- Q8 (3.13). `ModelMPI.run(dt, n_steps=...)`: raise when `n_steps`
  is given and is not the number of remaining steps, and raise on a
  second `run()`? Recommend yes.
- Q9 (2.3, 3.10). Freeze the distributed grid's parameters, and
  hand a process a read-only view of a `kind="input"` buffer?
  Recommend yes for the parameters. For inputs, recommend yes after
  a run shows what the read-only signature does to numba compile
  time and to budget terms (1.6).
- Q10 (4.4). One yaml for both models: should `ModelMPI` accept a
  `Discretization` for the distributed grid when it carries no
  parameters? Recommend yes.
- Q11 (5.6, 7.6, 13.10). A class attribute (for example
  `serial_only = True`) on PRMSChannel, the FlowGraph classes and
  the stream-temperature family, with a raise in `ModelMPI` when
  such a process is on `mpi_grid`? Recommend yes.

Keys and arguments (group 8)

- Q12 (3.11, 3.12, 4.2). An unknown key in `control`, in a process
  entry, or in the yaml: raise, or warn? Recommend raise.
- Q13 (3.22). Accept a file given as `str`, and a class given by
  its name, in `process_dict`? Recommend yes to both.
- Q14 (3.22, 19.11, 20.13, 21.9). `dt`: should the Model raise
  when `dt` disagrees with the step of the time axis? Recommend
  yes, and the port tests then pass 86400.0 in place of 1.0.

Network order (group 9)

- Q15 (2.7, 7.5). Validate `tosegment` and a supplied
  `segment_order` at build (in range, a permutation,
  upstream-first), with errors that name the variable? Recommend
  yes, in `Discretization` and in the processes that read a
  supplied order.
- Q16 (14.8). Should `verify_preprocessed` raise on an artifact
  with no `digest` or no `derived_from_*` stamps? Recommend yes.
- Q17 (13.1). An explicit `seg_close`: raise
  `NotImplementedError` until PRMS's `stream_temp.f90` has been
  read for its base (0 or 1)? Recommend yes.

Declarations (group 10)

- Q18 (1.9, 16.12). Registry: raise when two classes of one name
  come from different modules, allow a redefinition from the same
  module (a notebook cell)? Recommend yes; the tests then import
  the package's `HumidityCarrier`.
- Q19 (1.8). Validate every `DataArrayMeta` when the class is
  created (`kind`, `dtype`, the units key, `restart` only on a
  variable)? Recommend yes.
- Q20 (1.5). A required budget component declared as `()`: allow
  it (the sum is zero), or raise at declaration? Recommend allow.

Restart and initial state (groups 12, 13)

- Q21 (11.4, 12.6, 10.8, 13.3). Remove `restart=True` from `ai`,
  from `transp_on` in the frost leaves and from `ag_soil_lower`,
  and hold the never-has-flow mask in its own bool field in place
  of nan in `seg_tave_water`? Recommend yes. Restart files written
  before the change no longer match.
- Q22 (3.4). `write_restart` before the first step: raise, or
  write the initial state stamped one step before the start?
  Recommend raise for now.
- Q23 (7.4, 8.4, 9.2, 10.8, 11.1). Per process, a state group or a
  derivation after supplied state lands. Recommend: derive
  `hru_impervstor` and `soil_lower` (each is the other state times
  or minus a known quantity); a state group for canopy and for the
  snowpack; `check_initial_state()` for `pref_flow_stor >
  pref_flow_max` (9.1).

Output (group 14)

- Q24 (2.1). A warm-started run with output: write each row at its
  own date and refuse to replace an existing store without being
  told to? Recommend yes.
- Q25 (2.2). Create float output arrays with a nan fill, and cut
  `time` to the rows written at every `finalize`? Recommend yes.

Departures (group 17): for each, fix to match pywatershed, guard
with a raise, or log in `docs/MAINTENANCE.md`

- Q26 (5.1). Channel node type with `n_substeps != 24`: recommend
  a raise at composition.
- Q27 (5.3, 6.2, 6.4). A nan parameter in a node type's own rows:
  recommend a raise at init, as `CLAUDE.md` already states. A nan
  request at run time: recommend log.
- Q28 (6.3). A zero divisor in STARFIT (`Obs_MEANFLOW_CUMECS`,
  `GRanD_CAP_MCM`, equal NOR bounds): recommend a raise at init
  that names the node.
- Q29 (5.7). Two new nodes that flow to one `NewNode`: recommend
  refuse, as pywatershed does.
- Q30 (9.5). `pref_flow_infil_frac != 0.0`: recommend `> 0.0` as
  pywatershed has, and a raise on nan in `initialize()`.
- Q31 (11.2, 8.6, 9.4). Divisions by zero inside kernels. 11.2
  differs from pywatershed: recommend a scalar guard that gives
  nan, as numpy does there. 8.6 and 9.4 are pywatershed's own:
  recommend a check at init that names the HRU.
- Q32 (12.1). Day of month against day of year in the first-step
  transpiration test: recommend read `transp_tindex.f90`, keep
  PRMS's form, and log the departure from pywatershed.

Quirks (group 18)

- Q33. Which kept quirks go to pywatershed as reports? Candidates:
  7.8, 8.5, 8.7, 9.1, 9.3, 10.3, 10.4, 11.6, 12.4, 13.1, 13.2,
  13.6. Recommend all, as one list under "Report upstream" in
  `docs/MAINTENANCE.md`.

FlowGraph (group 22)

- Q34 (5.9). A row where a field does not apply: change the code
  to write nan (and `insert_flow_graph`, which relies on the
  zeros), or change the rule in `CLAUDE.md` to what the code does?

Translation (group 23)

- Q35 (14.3). Raise on a `dyn_*_flag` that pyPRMS's metadata does
  not know, before the unknown entries are removed, and strip the
  name line? Recommend yes.
- Q36 (14.5, 14.12). Report the file's parameters that reached no
  process, and the output names not served, as fields of the kit
  plus one warning? Recommend yes.
- Q37 (14.6). Model days before the first record of a
  dynamic-parameter file: serve the parameter file's static value?
  Recommend yes, after `dynamic_param_read.f90` is read.

Tests (group 24)

- Q38 (20.3). Compare the 11 masked soil-zone variables on ag HRUs
  too, as pywatershed's file comparison does? Recommend try it; a
  failure is a new finding.
- Q39 (21.4). Full chain: an outlier allowance per variable (zero
  for the three that measure zero) plus a loose bound that every
  point must meet? Recommend yes.

Harness and CI (group 27)

- Q40 (15.12). The fast CI job has no data and no
  `--error-for-skips`. Recommend a marker for tests that need the
  data, a job that deselects them by the marker, and
  `--error-for-skips` on what is left.
- Q41 (15.13). A time limit on each MPI launch: `pytest-timeout`
  in the environment, or `timeout` in `tests/run_tests.sh` (not on
  macOS by default)? Recommend `pytest-timeout`.
- Q42 (15.19). The mypy hook: pin the hook's xarray and pytest to
  the versions of `environment.yaml`? Recommend yes, after step 0
  shows what develop's two mypy commits left. Step 0b, 2026-11-24:
  they left no error (the hook passes). The question is now only
  the pin, against a rebuilt hook environment that differs.

Cleanup (group 29)

- Q43 (8.9, 9.5, 10.10). A field declared only because a verbatim
  helper signature has the argument, and never read: keep, or drop
  the field and the argument with a comment? Two porting rules
  disagree; the choice is JLM's.
- Q44 (7.12, 13.13). Single-letter names inside a kernel taken
  verbatim from pywatershed: exempt, with the exemption written in
  `CLAUDE.md`? Recommend yes.
- Q45 (6.10, 7.11, 8.10, 9.8). Merging repeated kernels through
  scalar helpers: now, or after the correctness groups? Recommend
  after; each merge needs a bit-for-bit check.

## Decision queue for JLM: discussion topics

- T1 (group 4). How a raise becomes collective: each rank catches,
  the ranks agree (Allreduce), all raise; or an abort on any
  uncaught exception. Covers `initialize()`, `calculate()`,
  supplied state (3.8) and the rank-0 `Output` (2.5). The test
  fixtures (17.5, 19.9, 20.11, 21.7, 22.2) need no decision.
- T2 (group 7). Where the checks of supplied data live: dims
  against the declaration, every input's time axis against the
  clock, labels on the grid dim (no alignment by label), bounds of
  parameters that index arrays inside njit code.
- T3 (3.9, 3.23). `ModelMPI` declares state from `meta` (dtype,
  fill, attrs) as the serial path does; how much of `ModelMPI` is
  shared with `Model` instead of repeated.
- T4 (13.5). Restart state held in python attributes becomes
  declared fields (the memory note "undeclared-restart-state" has a
  proposal).
- T5 (group 15). Memory at NHM scale: what develop's CONUS work
  already covers, and the priority of the rest.
- T6 (group 19). `pkwater_ante` (7.3, 11.3; the deep dive JLM
  asked for on 2026-11-17), and the changeover flag as a property
  of canopy and runoff together (8.1, 8.2), with `model_mode` in
  the translation layer (14.4).
- T7 (group 20). A buffer-ownership rule: one writer per variable
  on a grid. Covers the Ag areas, `hru_frac_perv`, and the test
  that crosses an `ag_frac` change date (20.1).
- T8 (group 21). Inactive and lake HRUs: scope and timing of the
  feature. Until then: the documents say such domains are not
  supported, and the translation layer raises on `hru_type` 0 or
  2.
- T9 (group 26). New answer data: the obsin answers that already
  sit in `drb_2yr/output_nhm_obsin`; a domain with `pref_flow_den
  > 0`, closed depressions, `sat_threshold < 999`, a dry reach; a
  FlowGraph under MPI; more than one rank count.
- T10 (group 3). Units tests for the remaining kernels: the order
  (hydraulic geometry, atmosphere, snow, stream temperature,
  FlowGraph node types), one kernel per pull request, and the
  second way to build arguments that a FlowGraph test needs
  (15.9).
- T11 (group 23). The translation layer's promise: a list of
  control entries known to be harmless and a raise for the rest
  (14.4); an assembled model compared with PRMS answers over the
  full window (22.1).
- T12 (10.5). The ObsET iteration ends per rank. Agreeing across
  ranks puts a collective call inside a process.
- T13. The code that review 1 never saw (`e33e217..055b38c`:
  `translate_domain.py`, `transpose_netcdf.py`, `machine_probes/`,
  `SparseWeights`, `set_parameters` / `reset` / `ResultCollector`,
  the time window, about 20 test files). A review 2 over that
  range: whether and when.
- T14. Branches and pull requests: one pull request per group (or
  per part of a large group), each citing its findings; whether
  `review_001` is merged to `develop` first as the record.
- T15. Where step 0a records its result: a line under each finding
  (`- At <commit>: still present at <file:line>` / `fixed by
  <commit>` / `no longer applies`), or a table in this file.
  Recommend the line under each finding, so each findings file
  stays whole.

## Work queue for Claude: needs no decision

In order. Each item is shown to JLM as a diff before it is
committed, and every run needs JLM's permission.

1. Step 0a, the re-check (after T15 is answered).
2. Step 0b, the confirmation runs.
3. Group 28: stale docstrings, comments and `docs/PORTS.md` rows.
4. Group 25: a test for each guard that has none.
5. Group 24, except 20.3 and 21.4: tests that cannot fail.
6. Group 3, the harness part: 15.1, 15.2, 15.4, 15.5, 15.18, and
   the table of lines that only the units tests run (15.3).
7. Group 4, the test fixtures: a raise on rank 0 is broadcast and
   raised on every rank (16.7, 17.5, 19.9, 20.11, 21.7, 22.2).
8. Group 12, the tests: `perfect_restart` compares after every
   step and includes the budget accumulators (17.1, 17.3); 6.1's
   two restart flags; 3.5's raise.
9. Group 22, the tests and the checks with one answer: 18.1, 18.4,
   18.5, 5.2, 5.5, 5.10.
10. Group 11: contract graph.
11. Group 18: a comment on each kept quirk.
12. Group 16: compile time and per-step cost.
13. Single findings with one answer: 1.7 and 3.20 (the MPI budget
    message), 2.11, 2.12 (documentation), 2.13 (attrs in the zarr
    store), 2.14, 3.15, 4.1, 4.3, 4.5, 4.12, 13.7 and 10.9 (log
    the two departures).

## What each decision unblocks

| Decision | Unblocks |
|---|---|
| T15 | step 0a |
| T1 | the code part of group 4; the form of every data-dependent raise in groups 7, 13, 17 |
| T2 | group 7 |
| T3, T12, Q8-Q11 | groups 5 and 6 |
| Q1-Q7 | groups 1 and 2; then T10 and the rest of group 3 |
| Q12-Q14 | group 8 |
| Q15-Q17 | group 9 |
| Q18-Q20 | group 10 |
| Q21-Q23, T4 | groups 12 and 13 |
| Q24, Q25 | group 14 |
| Q26-Q32 | group 17 |
| Q33 | the "Report upstream" list of group 18 |
| Q34 | 5.9 in group 22 |
| Q35-Q37, T11 | group 23 |
| Q38, Q39 | 20.3 and 21.4 in group 24 |
| Q40-Q42 | group 27 |
| Q43-Q45 | group 29 |
| T5 | group 15 |
| T6, T7, T8 | groups 19, 20, 21 |
| T9 | group 26 |
