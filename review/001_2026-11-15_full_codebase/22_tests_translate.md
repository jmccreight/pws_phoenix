<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->
**Table of Contents**  *generated with [DocToc](https://github.com/thlorenz/doctoc)*

- [Slice 22: the translation tests](#slice-22-the-translation-tests)
  - [Findings](#findings)
    - [22.1 No assembled model is compared with PRMS answers except on `transp_on`; the models from `model_from_control` run 2 to 5 days and are checked for finite values](#221-no-assembled-model-is-compared-with-prms-answers-except-on-transp_on-the-models-from-model_from_control-run-2-to-5-days-and-are-checked-for-finite-values)
    - [22.2 In the two MPI files a raise on rank 0 leaves ranks 1-3 in `comm.bcast`, and the rank-0 block holds a whole serial model run; all 18 MPI files put the shared files in a directory made by rank 0's `tempfile.mkdtemp()`](#222-in-the-two-mpi-files-a-raise-on-rank-0-leaves-ranks-1-3-in-commbcast-and-the-rank-0-block-holds-a-whole-serial-model-run-all-18-mpi-files-put-the-shared-files-in-a-directory-made-by-rank-0s-tempfilemkdtemp)
    - [22.3 Under MPI the translated run is compared on one day; the streamed NetCDF values on rank 0's block only; the dynamic inputs take one value in the window](#223-under-mpi-the-translated-run-is-compared-on-one-day-the-streamed-netcdf-values-on-rank-0s-block-only-the-dynamic-inputs-take-one-value-in-the-window)
    - [22.4 No test gives `assemble_from_control` an artifact file it should refuse, and the test of a preprocessed assembly passes if the argument is ignored](#224-no-test-gives-assemble_from_control-an-artifact-file-it-should-refuse-and-the-test-of-a-preprocessed-assembly-passes-if-the-argument-is-ignored)
    - [22.5 Expected values that come from the code under test, or from a copy of it](#225-expected-values-that-come-from-the-code-under-test-or-from-a-copy-of-it)
    - [22.6 `test_ucb_one_liner_runs` compares zeros with zeros, and `test_multi_parameter_file` never overrides a value](#226-test_ucb_one_liner_runs-compares-zeros-with-zeros-and-test_multi_parameter_file-never-overrides-a-value)
    - [22.7 Comparisons of only some variables, steps or elements](#227-comparisons-of-only-some-variables-steps-or-elements)
    - [22.8 Guards and branches with no test](#228-guards-and-branches-with-no-test)
    - [22.9 Comments and docstrings that do not match the code, conventions, side effects](#229-comments-and-docstrings-that-do-not-match-the-code-conventions-side-effects)
  - [Code findings of slice 14: why did no test catch this?](#code-findings-of-slice-14-why-did-no-test-catch-this)
  - [Questions handed to this slice](#questions-handed-to-this-slice)
  - [Checklist T, item by item](#checklist-t-item-by-item)
  - [Notes for later slices](#notes-for-later-slices)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->

# Slice 22: the translation tests

- pws_phoenix commit: c8703d9 (branch `review_001`; read from
  `.git/HEAD` and `.git/refs/heads/review_001` as text). The commits
  since e33e217 are review commits, so the code lines of
  `coverage_serial.txt` still apply. The 7 files total 1,807 lines,
  as in the plan.
- pywatershed commit: ba3974b (`develop`), confirmed by reading
  `.git/HEAD` and `.git/refs/heads/develop` as text. Read in its
  `test_data/`, as text only: the file lists of `drb_2yr/`,
  `ucb_2yr/`, `fgr_ag_2yr/` and `starfit/`; in six control files the
  entries `start_time`, `end_time`, `param_file`, the two
  `*OutVar_names` lists and their `*OutON_OFF` flags; the record
  dates of the three fgr dynamic-parameter files; the range of
  `spring_frost` in `ucb_2yr/transp_frost.param`. No `.nc` file was
  opened.
- Paths (under `tests/`): `test_preprocess.py` (127),
  `test_prms_translate.py` (563), `test_prms_translate_ag.py` (349),
  `test_prms_translate_ag_mpi.py` (143),
  `test_prms_translate_flow_graph.py` (281),
  `test_prms_translate_mpi.py` (171), `test_prms_units.py` (173)
- Checklist: T. Covers code slice 14. Reviewed 2026-11-23.
- Method: `/code-review high` on the 7 files (9 candidates: 8 kept,
  in 22.2 (two), 22.3, 22.4, 22.5, 22.6, 22.9 (two); 1 refuted in
  part, below). Added by the read: 22.1, 22.7, 22.8, and most items
  of 22.3, 22.5 and 22.9. Then every file of the slice, whole,
  against checklist T.
  - Refuted in part: "`test_output_names_refiltered` may never
    exercise the drop it describes"
    (`tests/test_prms_translate_flow_graph.py:242`). The ucb control
    requests ten segment names; `PRMSChannel` declares four of them
    (`seg_inflow`, `seg_outflow`, `seg_lateral_inflow`,
    `seg_upstream_inflow`) and the channel node type declares the
    first two only. So the graph kit drops two names and the list
    the test adds is not empty (by reading; not printed). What is
    left is in 22.5 item 3: the expected list is computed by the
    rule under test, and no dropped name is written out.
  - Outside the slice, through CodeGraph and direct reads:
    `pws_phoenix/prms_translate/assemble.py`, `assemble_mpi.py`,
    `control.py`, `parameters.py`, `preprocess.py`, `dyn_param.py`,
    `prms_units.py` and `cbh.py`, whole;
    `pws_phoenix/atmosphere/prms_atmosphere.py:884-896`;
    `pws_phoenix/clock.py:76-84`;
    `pws_phoenix/hydrology/prms_soilzone_ag.py:2081-2119`;
    `tests/conftest.py:36-195`; `tests/prms_oracle.toml`;
    `tests/run_tests.sh`;
    `examples/01_prms_legacy_translation.py:81-123`;
    `.github/workflows/ci.yaml:35-52`; `docs/PORTS.md:552-600`,
    `:636-655`.
  - Before the review: `coverage_serial.txt:104-118`; the findings
    file of slice 14, whole; the notes for slice 22 at the end of
    the files of slices 10, 15, 16, 18, 19, 20 and 21; 15.10, 18.5,
    18.6, 19.9, 20.1, 20.5, 20.11, 21.1, 21.7.
- Run, in env pwpx2: the five serial files with
  `--error-for-skips`: 73 passed in 30.9 s. The two MPI files under
  `mpirun -n 4`: `test_prms_translate_mpi.py` 4 passed on each rank
  in 16.6 s, `test_prms_translate_ag_mpi.py` 6 passed on each rank
  in 17.3 s. No test was changed to see whether it then fails, and
  no data value was computed: a finding that depends on one says so
  and names the run that would settle it (the last section).

The pieces of the layer are compared exactly with independent
sources where a test exists: the class resolution with written-out
classes; three drb parameters, `den_init`, `hru_in_to_cf`, six Ag
parameters, the precipitation file and the OpenET file with
pywatershed's converted files; the partial parameter file with a
direct parse of its text; the dynamic-parameter reader with
pywatershed's; `transp_on` with the Fortran answers over two years,
for the static and the dynamic frost dates. The gaps are these. No
model that the layer assembles is compared with PRMS answers on
anything but `transp_on`; the assembled models run 2 to 5 days and
are checked for finite values (22.1). Under MPI a raise on rank 0
hangs the launch, and the comparisons are one day, one rank's block
of the output file, and dynamic inputs that do not change in the
window (22.2, 22.3). The artifact file is never refused by the
assembly in a test (22.4). Several expected values come from the
code under test or a copy of it (22.5), and one comparison is zero
against zero (22.6). The findings are ordered by consequence.

## Findings

### 22.1 No assembled model is compared with PRMS answers except on `transp_on`; the models from `model_from_control` run 2 to 5 days and are checked for finite values

- Where: `tests/test_prms_translate.py:337-360`;
  `tests/test_prms_translate_ag.py:17-22`, `:321-349`;
  `pws_phoenix/prms_translate/assemble.py:358-362`;
  `examples/01_prms_legacy_translation.py:101-111`;
  `.github/workflows/ci.yaml:37-52`; `docs/PORTS.md:575-582`
- Code, the test:

      model.run(np.float64(86400.0), np.int32(3))
      seg_tave = model.model_dict["prms_stream_temp"]["seg_tave_water"]
      finite = np.isfinite(seg_tave.values)
      # 455 of 456: drb's single never-has-flow segment is NaN
      assert finite.sum() == 455

  the example:

      np.testing.assert_allclose(ours[both], ans_day[both], rtol=5e-3, atol=5e-3)

- Consequence:
  - What this layer adds to the ports is the wiring: which parameter
    reaches which class on which dims, which forcing reaches which
    consumer, the 13 Maps, the initial state from
    `prms_initial_state`, the humidity carrier. The port tests of
    slices 19-21 build `process_dict` by hand from pywatershed's
    converted `parameters_<Class>.nc`, so they do not run this
    wiring. A wrong wire gives finite numbers.
  - Compared with nothing in the slice: every flux and state of the
    drb, ucb and fgr models but `transp_on`; `tmax` and `tmin`; the
    `time` coordinate of any forcing; the supplied initial state
    (`assemble.py:358-362`: no test in the slice reads `gwres_stor`
    or `seg_inflow` from a kit; `coverage_serial.txt:105` shows
    every test file has both `gwstor_init` and `segment_flow_init`).
    If `prms_initial_state` returned an empty dict, groundwater and
    the channel would start from their `initialize()` defaults and
    all 73 tests would pass (predicted, not run).
  - `docs/PORTS.md:575-582` says the endpoint was "verified vs the
    PRMS answers (day-5 means match, 5e-3 elementwise, sentinel
    segment reproduced)". That check is in the example file: one
    variable, on day 5, behind `if answers_file.exists()`. The CI
    job lints and type-checks `examples/` and does not run it; no
    test imports it.
  - The two MPI files compare the parallel translated model with
    the serial translated model, so an error in the assembly is on
    both sides.
  - The docstring of `tests/test_prms_translate_ag.py:17-22` gives
    the snow reason for having no full-chain comparison on fgr. It
    does not apply to the atmosphere variables (it says they hold
    1e-5), and drb has `tests/test_prms_stream_temp_full_chain.py`
    with an outlier criterion for the same reason.
  - `model_from_control(nhm_stream_temp.control)` over the full
    window under the criteria of that full-chain test would close
    this for drb. Cheaper and exact: per class, every variable of
    `kit.process_dict[slot]["parameters"]` against
    `parameters_<Class>.nc` (whether that holds bit for bit for
    every parameter: to try).
- Source: checklist T (a comparison of only some output variables)
- Outcome: open

### 22.2 In the two MPI files a raise on rank 0 leaves ranks 1-3 in `comm.bcast`, and the rank-0 block holds a whole serial model run; all 18 MPI files put the shared files in a directory made by rank 0's `tempfile.mkdtemp()`

- Where: `tests/test_prms_translate_mpi.py:63-88`;
  `tests/test_prms_translate_ag_mpi.py:80-104`;
  `tests/run_tests.sh:9`
- Code:

      tmp = tempfile.mkdtemp() if comm.rank == 0 else None
      tmp = comm.bcast(tmp, root=0)
      ...
      if comm.rank == 0:
          kit = assemble_from_control(CONTROL_FILE)
          write_mpi_input_file(kit, input_file, n_days=N_DAYS)
          with model_from_control(
              CONTROL_FILE, control={"budget": "error"}
          ) as serial_model:
              serial_model.run(DT, np.int32(N_DAYS))
      ...
      serial = comm.bcast(serial, root=0)
      comm.Barrier()

- Consequence:
  - 19.9, 20.11 and 21.7 in two more files, with more inside the
    block: here rank 0 also assembles the kit and runs the serial
    reference (200 days of the Ag model with `budget = "error"` in
    the Ag file). Any raise there (a budget, a missing file, an
    assembly guard) ends rank 0's fixture while ranks 1-3 wait in
    `comm.bcast`; the launch has no time limit (15.13).
  - After the barrier `mpi_model_from_control` reads the legacy
    files and rebuilds the kit on every rank (14.9). A raise there
    on one rank alone leaves the others at the first collective call
    of the build.
  - The directory: `tempfile.mkdtemp()` runs on rank 0, the path is
    broadcast, and every rank opens `mpi_input.nc` under it. All 18
    files `tests/*_mpi.py` do this. `tests/run_tests.sh:9` gives
    `MPI_CMD="srun -n 4"` for a cluster. Where the temporary
    directory is local to a node, the ranks on another node do not
    find the file and raise alone. Not run on a cluster in this
    session; whether it plays a part in the two-node abort seen on
    Hovenweep was not looked at.
  - A try / except around the rank-0 block that broadcasts the
    error and raises on every rank, and a directory under a path
    taken from the environment, would close both.
- Source: /code-review (two candidates)
- Outcome: open

### 22.3 Under MPI the translated run is compared on one day; the streamed NetCDF values on rank 0's block only; the dynamic inputs take one value in the window

- Where: `tests/test_prms_translate_mpi.py:43`, `:100-107`,
  `:131-171`; `tests/test_prms_translate_ag_mpi.py:45-58`, `:111`,
  `:116-118`;
  `pws_phoenix/prms_translate/assemble_mpi.py:78-79`, `:104-114`,
  `:139-145`; `coverage_serial.txt:106`
- Code:

      def test_control_output_request_injected(self, mpi_run):
          if MPI.COMM_WORLD.rank != 0:
              return
          aa, bb = mpi_run["decomp"]
          with xr.load_dataset(mpi_run["output_file"]) as ds_nc:
              ...
              sroff_last = ds_nc["sroff_out"].values[-1, aa:bb]
          ...
          np.testing.assert_array_equal(sroff_last, mpi_run["local_sroff"])

- Consequence:
  - The file `mpi_output.nc` holds every rank's block. The test
    reads columns `aa:bb` of rank 0 and compares them with rank 0's
    buffer, on the last step. The blocks that ranks 1-3 wrote are
    compared with nothing, and on ranks 1-3 the test returns with no
    assert. A block written at a wrong offset passes. The fixture
    already broadcasts the whole serial `sroff`; rank 0 could
    compare the whole row.
  - The other streamed variables are checked by name (`sroff`,
    `gwres_flow`, a count above 2, `hru_storage` absent). The zarr
    store is checked for two names and its `time` size.
  - drb: `sroff` and `seg_tave_water` on 1979-01-05, the last of 5
    days. Whether `sroff` is nonzero anywhere on that day was not
    read; the Ag file has `test_iteration_is_live` for this
    question and the drb file has no counterpart.
  - fgr: five variables on day 200, bit for bit per rank block
    (10.5, 20.5). The streamed `sroff` is never read back.
  - The dynamic-parameter files have one record each Jan 1
    (`dyn_ag_frac.param` 2000-2020, the two frost files 1987-2021),
    and the run is 2000-01-01 plus 200 days. So `ag_frac`,
    `spring_frost` and `fall_frost` are streamed as 200 equal rows.
    The comment "transp_on covers the dynamic frost INPUTS under
    streaming" holds for an input that does not change. A change of
    a dynamic parameter under MPI (day 367) is in no test; with
    10.1 and 20.1 that is the same day no serial test reaches for
    the coupled Ag pair.
  - Never run by either file: `write_mpi_input_file` with
    `n_days=None`; the raise for a control without `input_file` or
    `output_parallel_netcdf` (`:104-114`); the injection that leaves
    the serial-grid names out when no zarr store is given
    (`:141-145` with `"output_serial_zarr" not in control`).
  - `mpi_model_from_control` takes a control file, not a kit. A kit
    changed after assembly (a spliced FlowGraph, `cbh_paths=`,
    `preprocessed=`) has no route to `ModelMPI` through the layer,
    so there is nothing to test (14.9, 18.6).
- Source: /code-review (the rank-0 block); checklist T (only some
  time steps and elements)
- Outcome: open

### 22.4 No test gives `assemble_from_control` an artifact file it should refuse, and the test of a preprocessed assembly passes if the argument is ignored

- Where: `tests/test_preprocess.py:85-108`, `:111-127`;
  `pws_phoenix/prms_translate/assemble.py:202-207`, `:233-241`;
  `pws_phoenix/prms_translate/preprocess.py:132`, `:175-176`,
  `:190-195`; `coverage_serial.txt:111`
- Code:

      pre = assemble_from_control(CONTROL_FILE, preprocessed=artifacts_path)
      plain = assemble_from_control(CONTROL_FILE)
      for slot in ("prms_atmosphere", "prms_snow", "prms_runoff"):
          ...
              np.testing.assert_array_equal(
                  pre_ds[name].values, plain_ds[name].values
              )

- Consequence:
  - The artifacts are bit-identical to the in-chain derivations (the
    first test shows it). So `pre == plain` holds whether the
    assembly takes the arrays from the file or derives them again.
    Delete `verify_preprocessed(artifacts, params)` at
    `assemble.py:207`, or make every `artifacts is not None` branch
    fall through to the derivation, and the four tests pass
    (predicted, not run).
  - The two must-raise tests call `verify_preprocessed` directly.
    One perturbs `hru_slope`, one of the eight stamped inputs; the
    other changes one value of `hru_in_to_cf`.
  - 14.8 has no test: no artifact without a `digest`, without
    `derived_from_*` attributes, or with a variable missing. The
    raise for a derivation input found nowhere (`:190-195`) is never
    run.
  - `write_preprocessed` is run on the stream-temperature control
    only (`132->155` never): the file for a control without stream
    temperature, five variables, is never written or read.
  - A case that hands `assemble_from_control` the tampered file and
    expects the `ValueError`, and one that hands it a file whose
    `segment_order` is a different valid array with matching stamps
    and expects that array in the kit, would show both that the
    file is verified and that it is used.
- Source: /code-review, extended by the read; 14.8
- Outcome: open

### 22.5 Expected values that come from the code under test, or from a copy of it

- Where and code, item by item:
  1. The forward fill. `tests/test_prms_translate.py:461-465`:

         filled = forward_fill(dyn, times)
         idx = np.searchsorted(theirs_dates, times, side="right") - 1
         idx = np.clip(idx, 0, len(theirs_dates) - 1)
         np.testing.assert_array_equal(filled.values, dp.data[idx, :])

     These are lines `:76-77` of
     `pws_phoenix/prms_translate/dyn_param.py`. `times` starts
     1999-10-01, 92 days before the file's first record, so the rule
     of 14.6 (the first row is served before the first date) is run
     and compared with itself. `tests/test_prms_translate_ag.py:275-278`
     calls `forward_fill` to build the expected value: it shows
     which file reaches which slot, nothing about the fill.
     What is independent: `transp_on`, exact over the full window
     in the analysis shape, depends on the frost dates filled across
     the record of 2001-01-01. `ag_frac` filled across that record
     is compared with no answer (20.1).
  2. The volume weights. `tests/test_prms_translate.py:290-298`
     builds `expected` with the six lines of `volume_map_weights`
     (`pws_phoenix/prms_translate/parameters.py:151-156`);
     `tests/conftest.py:180-186` has a third copy. A wrong rule
     (the orientation, `hru_segment == 0`) is the same on both
     sides. No test outside the slice calls `volume_map_weights`;
     the hand-built channel and graph tests, which do reach
     answers, use the conftest copy.
  3. `tests/test_prms_translate_flow_graph.py:235-244` computes
     `available` and the kept and dropped lists with the
     comprehension of `assemble.py:555-561` (without
     `include_budget=True`, which changes nothing for PRMS names).
     No dropped name is written out; `"seg_upstream_inflow" in
     graph.dropped_output_var_names` would pin the case by reading.
  4. `test_tables_are_vocabulary` (`tests/test_prms_units.py:78-83`)
     repeats `_check_table()`, which runs when `prms_units` is
     imported (`prms_units.py:164-171`). A table value outside the
     vocabulary stops the import of the test module, so the test
     itself cannot fail.
  5. `test_drb_kit_inputs_carry_vocabulary_units`
     (`tests/test_prms_units.py:124-160`): for a parameter,
     `package_parameters` has already raised on a disagreement
     (`parameters.py:106-113`) before the kit exists, and `agree`
     with a declared vocabulary key implies `stamped in VOCABULARY`.
     The test can fail only for the three forcings of `nhm.control`
     (`prcp`, `tmax`, `tmin`); `assert judged > 100` counts the
     parameters.
  6. `test_drb_parameters_translated`
     (`tests/test_prms_units.py:116-121`): the comment says "an
     unmapped one keeps them", and the one assert on `raw` is
     `"seg_length" not in raw`, already implied by
     `params["seg_length"].attrs["units"] == "m"` four lines up. No
     unmapped parameter is named or checked for its PRMS string.
  7. `assert (soilzone["iter_count"].values >= 1).all()`
     (`tests/test_prms_translate_ag.py:331-332`): `_iter_diag`
     writes the pass count of the step to every HRU
     (`prms_soilzone_ag.py:2116`), and the loop runs at least once.
     On 2000-01-03 it shows that the diagnostics kernel was called.
- Consequence: 14.6 was not caught because the test holds the same
  two lines. Items 2 to 7 are asserts that a wrong rule passes.
- Source: checklist T (the expected value comes from the code under
  test); /code-review (item 6; item 3 in part)
- Outcome: open

### 22.6 `test_ucb_one_liner_runs` compares zeros with zeros, and `test_multi_parameter_file` never overrides a value

- Where: `tests/test_prms_translate_ag.py:189-212`, `:335-349`;
  `pws_phoenix/atmosphere/prms_atmosphere.py:892-896`;
  `pws_phoenix/clock.py:82-84`;
  `ucb_2yr/nhm_transp_frost.control`, `ucb_2yr/transp_frost.param`,
  `ucb_2yr/myparam.param`
- Code:

      model.run(DT, np.int32(5))
      answers = xr.load_dataarray(
          UCB_DIR / "output_transp_frost" / "transp_on.nc"
      )
      np.testing.assert_array_equal(
          model.model_dict["prms_atmosphere"]["transp_on"].values,
          answers.values[4, :],
      )

  and the kernel:

      if (jsol >= spring_frost[ii]) and (jsol <= fall_frost[ii]):
          transp_on[ii] = 1.0
      else:
          transp_on[ii] = 0.0

- Consequence:
  - The control starts 1979-01-01. On day 5 `jsol` is 5 + 10 = 15.
    The smallest of the 3,851 values of `spring_frost` in
    `transp_frost.param` is 62. So the kernel writes 0.0 to every
    HRU on each of the 5 days, and row 4 of the answers is all zero
    if PRMS did the same (the file was not opened). A model that
    read wrong frost dates from the merge, with every date above
    15, matches. The docstring's "transp_on exact vs the generated
    answers" is true and shows nothing about the second parameter
    file. A run to a day inside the window (day 60 has `jsol` 70)
    and `assert answers.values[idx].any()` would.
  - `test_multi_parameter_file` says the partial file "merges over
    the full first one". `spring_frost` and `fall_frost` occur only
    in `transp_frost.param`; `myparam.param` has neither. The test
    shows that a partial file adds parameters. Which file wins for
    a name in both is in no test.
  - The exact two-year comparisons of `transp_on` on fgr
    (`:289-313`) are not affected: they cover the frost classes, not
    the multiple-parameter-file path.
- Source: /code-review, confirmed in the parameter and control files
- Outcome: open

### 22.7 Comparisons of only some variables, steps or elements

- Where: `tests/test_prms_translate.py:191-236`, `:314-346`,
  `:363-419`, `:468-489`; `tests/test_prms_translate_ag.py:220-249`,
  `:321-332`; `tests/test_prms_translate_flow_graph.py:38`,
  `:175-211`; `tests/test_prms_units.py:124-173`
- Code:

      assert ds["gwflow_coef"].dtype == np.float64
      np.testing.assert_array_equal(
          ds["gwflow_coef"].values, gw["gwflow_coef"].values
      )

- Consequence:
  - Parameters. `test_parameters_exact_vs_pywatershed` compares
    three variables (`gwflow_coef`, `tmax_allsnow`, `hru_segment`)
    under a docstring that says the parse "== pywatershed's
    converters, bitwise". `test_package_parameters` adds `den_init`
    and `hru_in_to_cf`, and checks the NAMES of every packaged
    parameter. `test_spinup_kit_vs_oracles` compares 6 of the 13 Ag
    parameters. The one transposed dim order checked is
    `(nmonths, nhru)`; a `(nmonths, nsegment)` parameter and the
    1-D parameters on other dims (`snarea_curve`) are compared with
    nothing.
  - Forcings. `prcp` whole; `rhavg` on 10 days; `aet_observed`
    whole; `tmax`, `tmin` not. No test compares the `time`
    coordinate of a loaded forcing with the control's window; the
    window is seen through `sizes["time"] == 10` and
    `model.ntime == 731`.
  - Kits. `len(cfg.classes) == 9`, 10 slots, 13 Maps, two
    derivation strings, three key lookups. Which variable each of
    the 13 Maps carries is not asserted.
  - Output. The store has `seg_outflow` and 2 time steps. No value
    in it, and no other kept name, is read.
  - `test_legacy_control_keys_load` writes five entries and reads
    three back.
  - One-liners: `ag_soil_moist` and `hru_actet` finite after 3
    January days (also noted in the files of slices 8 and 10).
  - FlowGraph kit: 30 days; `node_outflows` on the segments outside
    the walk against the plain channel at 1e-10; three identities at
    the reservoir. Reservoir storage, release and spill are compared
    with no reference, as the module docstring says. `assert 0 <
    unaffected.sum() < n_seg` does not show that segment 44409 is in
    `unaffected` (18.5 item 1, second copy).
  - Units. Two kits are built under `control["units"] = "check"`:
    drb `nhm.control` and the ucb graph kit. The stream-temperature
    kit, the two fgr kits and the ucb frost kit are never built
    under it, so the stamps on `humidity_hru`, `aet_observed`,
    `ag_frac` (tiled or filled), `spring_frost`, `fall_frost` and on
    the parameters of the stream-temperature and Ag classes reach
    the Model's check in no test. For the parameters
    `package_parameters` has judged them; for the five inputs
    nothing has.
- Source: checklist T
- Outcome: open

### 22.8 Guards and branches with no test

- Where: `coverage_serial.txt:105-112`;
  `pws_phoenix/prms_translate/assemble.py:219-223`, `:231-232`,
  `:384-391`, `:478-482`, `:520-523`, `:531-533`;
  `pws_phoenix/prms_translate/control.py:281-286`, `:321-322`;
  `pws_phoenix/prms_translate/dyn_param.py:35-36`, `:41-44`,
  `:49-54`, `:57-58`;
  `pws_phoenix/prms_translate/parameters.py:81-85`, `:106-113`,
  `:123-129`, `:134-139`;
  `pws_phoenix/prms_translate/cbh.py:53-56`;
  `pws_phoenix/prms_translate/prms_units.py:36-38`
- Code:

      assemble.py     94%  164->166, 166->170, 220, 231->233, 353->351,
                           385, 479, 522, 532-533
      control.py      98%  282, 322->317
      dyn_param.py    85%  36, 44, 50, 58
      parameters.py   90%  82, 107, 124, 135, 143->80

- Consequence:
  - Raises no test shows: stream temperature without the humidity
    file (`assemble.py:220`); an external input with no source
    (`:385`); a splice without `nhm_seg` (`:479`);
    `init_vars_from_file = 1` (`control.py:282`); a row of the wrong
    length and a file with no rows (`dyn_param.py:50`, `:58`); a CBH
    file with more than one variable (`cbh.py:54`); all four raises
    of `package_parameters` (no grid, units that disagree, a
    declared scalar that varies, a rank that differs).
  - Guards tested: an unported module (four slots), the combined
    stream-temperature flags, four Ag cases, a partial parameter
    file given alone, a missing `soltab_potsw`, the unwired
    humidity leaf, a kit without `prms_channel`, a stream-temperature
    kit given to `insert_flow_graph`, a stale and a tampered
    artifact, a placeholder without its flag, `precip_units = 1` in
    `resolve`.
  - Branches no test takes: a parameter file without `gwstor_init`,
    `segment_flow_init` or `nhm_seg`; an output list whose
    `*OutON_OFF` flag is 0 (`322->317`: every test control has 2);
    the 4-digit header rule and a blank line of the
    dynamic-parameter reader; the fill of a new node's nan state
    from the channel's value (`:522`); a Map that does not target
    `nsegment` in `insert_flow_graph` (`:532-533`); `elev_units = 0`
    through a file (`test_resolve` has it for `elev_units = 1`
    only).
  - The inputs slice 14 asked about. None of these is in any test
    file or test control:
    - a flag the layer does not read, set (14.4);
    - a `dyn_*_flag` pyPRMS does not know, or a name line with
      trailing whitespace (14.3):
      `test_drop_unknown_control_entries` has neither, and its one
      unknown entry is a harmless one;
    - `precip_units = 1` or `temp_units = 1` in a parameter file
      (14.1): `test_resolve_metric_precip_not_implemented` calls
      `resolve("rain_cbh_adj", "precip_units", {"precip_units": 1})`,
      a pairing written by the test, so it does not show that any
      parameter of a real file carries that string;
    - a forcing file shorter than the window, or with a gap (14.2);
    - a dynamic-parameter file out of order, with a date twice, or
      with a header that has no `####` line (14.6, 14.7): all three
      fgr files end the header with `####` and have one record each
      Jan 1;
    - an artifact file without attrs (14.8);
    - an explicit `seg_close` (13.1), `hru_type` 0 or 2 (7.2).
- Source: coverage; checklist T (a guard with no test)
- Outcome: open

### 22.9 Comments and docstrings that do not match the code, conventions, side effects

- Where and code, item by item:
  1. The lists of needed files do not match what the tests open.
     `_drb_needed` (`tests/test_prms_translate.py:55-65`) lacks
     `nhm.control`, `parameters_dis_hru.nc`, `tmax.cbh`, `tmin.cbh`;
     `test_legacy_control_keys_load` (`:468`) reads
     `DRB_DIR / "nhm.control"` with no mark. `_fgr_needed`
     (`tests/test_prms_translate_ag.py:71-84`) lacks
     `ag_frac_static.nc` (`:245`). `_ucb_needed`
     (`tests/test_prms_translate_flow_graph.py:49-54`) lacks
     `tmax.cbh` and `tmin.cbh`. All seven files carry `skipif`
     marks though `tests/run_tests.sh` turns a skip into an error
     (15.12, 21.9 item 12).
  2. `tests/test_prms_translate.py:445`:
     `sys.path.insert(0, str(PYWS_ROOT))` inside a test, never
     removed. Every later test of the session imports with the
     pywatershed clone first on the path.
     `monkeypatch.syspath_prepend` removes it.
  3. `tests/test_prms_translate_flow_graph.py:135-136`: the two
     `xr.open_zarr(...)` of the module fixture are never closed
     (21.9 item 13). `test_assemble_no_stream_temp_kit`,
     `test_model_from_control_runs`, `test_fgr_one_liner_runs` and
     `test_ucb_one_liner_runs` build a Model and do not finalize
     it; none has an output store, so nothing is left open.
  4. `tests/test_prms_translate_ag_mpi.py:45-46`: "the AET
     iteration and irrigation are active (asserted in the fixture)".
     The assert is in `test_iteration_is_live`, not in the fixture.
     `:51`: "transp_on covers the dynamic frost INPUTS under
     streaming" (22.3).
  5. `tests/test_prms_translate_ag.py:191-192`: "merges over the
     full first one" (22.6). `:337-338`: "transp_on exact vs the
     generated answers" (22.6).
  6. `tests/test_prms_translate.py:193`: "== pywatershed's
     converters, bitwise" for three variables (22.7). `:460`:
     "forward-fill parity with the established test recipe": the
     recipe is the function's own two lines (22.5 item 1).
  7. `tests/test_prms_units.py:1-4`: "on the drb kit, that every
     translated parameter and forcing a process declares carries a
     vocabulary key": the kit of `nhm.control`, 7 of the 19 classes
     `resolve_classes` can return (22.7). `:115`: "an unmapped one keeps
     them" (22.5 item 6).
  8. `tests/test_prms_translate_mpi.py:152-156`: a test that
     returns with no assert on three of four ranks. `CLAUDE.md`: "A
     parametrization that does not apply asserts something true of
     that case."
  9. `tests/prms_oracle.toml:7`: "Only the answer sets the tests
     read are pinned". For this slice the three answer directories
     read (`fgr_ag_2yr/output_spinup`, `fgr_ag_2yr/output_analysis`,
     `ucb_2yr/output_transp_frost`) are pinned. The converted files
     the slice uses as its reference (`parameters_*.nc`, `prcp.nc`,
     `cbh.nc`, `aet_observed.nc`, `ag_frac_static.nc`) sit in the
     domain directories; whether `.oracle_ikey` covers them was not
     determined. `starfit/` (the reservoir parameters of the
     FlowGraph kit) has no marker and no pin (15.10).
- Consequence: a reader is misled about what is compared (items 4
  to 7). Item 2 can change what a later test imports. Item 1 turns a
  missing file into a `FileNotFoundError` inside a test body under
  bare `pytest`.
- Source: /code-review (items 1, 2); the read (the rest)
- Outcome: open

## Code findings of slice 14: why did no test catch this?

"No test" means no test in the 7 files, by reading.

- 14.1: no parameter file with `precip_units` or `temp_units` of 1.
  The rule is tested in `resolve` on a pairing the test wrote
  (22.8). `load_cbh` is called with no flags and no test asks what
  units the forcings would carry under metric flags.
- 14.2: every forcing file of the three domains covers its control
  window, and no test compares a `time` coordinate with the window
  (22.7).
- 14.3: the unknown entry in both tests is `cbh_binary_flag` or a
  made-up harmless name; `readers.py` has 100% line coverage on
  those inputs.
- 14.4: `resolve_classes` is tested with flag dicts that hold only
  the flags it reads. No control sets a flag outside `_FLAG_NAMES`.
- 14.5: no test lists the parameters of a file that reached no
  class. `test_package_parameters` asserts the other direction
  (every declared parameter is packaged).
- 14.6: the test's expected value is the function's own two lines
  (22.5 item 1); no file out of order.
- 14.7: every file has the `####` line (`dyn_param.py:44` never
  run).
- 14.8: no artifact without stamps (22.4).
- 14.9: no guard exists for a mismatched `input_file`; the tests
  write the file and read it in one fixture.
- 14.10: scale. The largest test domain is ucb (3,851 HRUs).
- 14.11: items 1 to 4 have no consequence on the test domains.
  Item 5 (classes never packaged) is why the units of
  `seg_humidity`, `segshade_*` and `depth_*` are judged by no run.
- 14.12: `dropped_output_var_names` is asserted in serial
  (`"hru_storage"` dropped). Under MPI the test checks that
  `hru_storage` is not streamed; nothing reports it, and the case
  without a zarr store is never run (22.3).
- 14.13: no test runs the download (it needs the network).
- 14.14: text and dead code.

## Questions handed to this slice

- Slice 14, the list from `coverage_serial.txt:104-118`: 22.8. Its
  seven questions about the test inputs: all answered "no" in 22.8.
  "Is the reader compared with anything but pywatershed's?" For
  `dyn_ag_frac.param`, no. The two frost files are read by no
  parity test, and their values reach the Fortran answers through
  `transp_on` (22.5 item 1).
- Slice 15 (`tests/prms_oracle.toml` against the directories read):
  22.9 item 9.
- Slice 16 (does `tests/test_prms_units.py` pin the value of more
  conversions than the three of `test_affine_and_same`?): no. The
  file tests the mapping of strings to vocabulary keys and `agree`;
  it holds no conversion and no number.
- Slice 18: `tests/test_prms_translate_flow_graph.py` is the one
  graph fed by Maps. The padded weights are run for 30 days and the
  segments outside the walk agree with the plain channel at 1e-10,
  serial only (22.3, last item, for MPI). The walk does not assert
  that segment 44409 stays in (22.7).
- Slice 19 (PRMSAtmosphereTranspFrostDyn has no MPI run): it has
  one. `tests/test_prms_translate_ag_mpi.py` runs `analysis.control`
  and compares `transp_on` on day 200 per rank block, with frost
  dates that do not change in the window (22.3).
- Slice 20: the translation tests do not compare runoff with
  answers across a change of `ag_frac` either (22.1, 22.5 item 1).
  The Ag MPI file is the only MPI run of PRMSSoilzoneAgObsET: five
  variables, the last step.
- Slice 21: the package's `HumidityCarrier` and
  `derive_aggregation_weights` are run by `model_from_control` for
  3 days (serial) and 5 days (MPI). Stream temperature is compared
  with no answer in this slice; the serial test counts 455 finite
  values. The MPI test masks with the SERIAL run's finite set and
  first asserts that the two finite sets are equal, so it does not
  have the fault of 21.1. No test passes an explicit `seg_close`.
- Slice 10 and slice 8: confirmed as written there (the last step
  only under MPI; 3 days and finiteness in serial).

## Checklist T, item by item

- A raise or a branch that no test reaches: 22.8; 22.3 and 22.4 for
  `assemble_mpi.py` and `preprocess.py`.
- A test that cannot fail: 22.4 (the preprocessed assembly), 22.5
  (seven items), 22.6 (zeros against zeros), 22.9 item 8 (three
  ranks of four).
- A tolerance looser than the standard in `docs/PORTS.md`: none.
  Exact everywhere but two places: 1e-10 for the graph against the
  plain channel (pywatershed's scalar-node standard) and 1e-9 for
  `seg_tave_water` under MPI against serial (`docs/PORTS.md`
  "aggregated ones to ~1e-9 by Allreduce order").
- A comparison where nan on both sides passes: every
  `assert_array_equal` and `assert_allclose` of the slice treats
  nan on both sides as equal. Where both sides are this layer's
  output (MPI against serial; the preprocessed kit against the
  plain kit) a nan produced by the layer is on both sides. The
  serial one-liners assert finiteness for two Ag variables only;
  the MPI files assert none for `sroff` and the Ag variables.
  `test_supplied_channel_state_carried_to_graph` asserts the nan
  pattern of `lake_storage_sub` on purpose.
- A comparison of only some output variables, time steps or
  elements: 22.1, 22.3, 22.7.
- A serial test with no MPI counterpart where the MPI code differs:
  `assemble_mpi.py` is run for two of the six control files the
  serial tests use (`nhm_stream_temp.control`, `analysis.control`).
  The others go through the same two functions; the branches they
  would add are in 22.3. A spliced kit has no MPI route (22.3).
- A guard with no test showing that it raises: 22.8, 22.4.

## Notes for later slices

- This is the last slice: every slice of the plan is `reviewed`.
- Fix phase, runs that settle what this slice did not read:
  - Make `prms_initial_state` return `{}` and run the five serial
    files: 22.1 predicts 73 passed.
  - Delete `verify_preprocessed(artifacts, params)` at
    `assemble.py:207` and run `tests/test_preprocess.py`: 22.4
    predicts 4 passed.
  - On `ucb_2yr/output_transp_frost/transp_on.nc`: the sum of row 4
    (22.6 predicts 0) and the first row with a nonzero value.
  - On the drb serial run of `tests/test_prms_translate_mpi.py`:
    the count of nonzero `sroff` on 1979-01-05 (22.3).
  - `kit.process_dict[slot]["parameters"]` of the drb
    stream-temperature kit against every variable of the matching
    `parameters_<Class>.nc`, with `assert_array_equal` (22.1,
    22.7); the same for `tmax` and `tmin` against `tmax.nc` and
    `tmin.nc`.
  - `model_from_control(nhm_stream_temp.control)` for 731 days
    under the criteria of
    `tests/test_prms_stream_temp_full_chain.py` (22.1).
  - Add `assert False` as the first line of the rank-0 block of one
    `mpi_run` fixture, under `timeout` (22.2, with 19.9, 20.11 and
    21.7).
  - One MPI file with `MPI_CMD="srun -n 4"` over two nodes, with
    the temporary directory printed on every rank (22.2).
  - `graph.dropped_output_var_names` of
    `test_output_names_refiltered`, printed (22.5 item 3), and
    `unaffected[wh_44409]` in the walk (22.7, 18.5 item 1).
  - The stream-temperature kit, the two fgr kits and the ucb frost
    kit built with `control={"units": "check"}` (22.7).
