<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->

- [Some general ground rules](#some-general-ground-rules)
- [Project context](#project-context)
- [Environment (tests and tooling)](#environment-tests-and-tooling)
- [python assumptions/conventions](#python-assumptionsconventions)
- [Prime directive: memory](#prime-directive-memory)
- [pws_phoenix package design notes](#pws_phoenix-package-design-notes)
  - [Object model](#object-model)
  - [Variable taxonomy: parameters vs inputs](#variable-taxonomy-parameters-vs-inputs)
  - [Serial path (`Model`)](#serial-path-model)
  - [MPI path (`ModelMPI`)](#mpi-path-modelmpi)
  - [Global state: `Time` and options](#global-state-time-and-options)
  - [Units mode](#units-mode)
  - [Budgets](#budgets)
  - [Parameters: owned by a grid, or computed at init](#parameters-owned-by-a-grid-or-computed-at-init)
  - [Initial state](#initial-state)
  - [Backlog](#backlog)
  - [Porting pywatershed processes](#porting-pywatershed-processes)
  - [FlowGraph](#flowgraph)
  - [Schedule and Maps](#schedule-and-maps)
  - [Open design topics](#open-design-topics)
  - [Input structuring: serial vs MPI, multi-file / datatree (June 2026)](#input-structuring-serial-vs-mpi-multi-file--datatree-june-2026)
  - [Prior art: xarray-simlab & Landlab (from the retired xr design summary, Apr 2026)](#prior-art-xarray-simlab--landlab-from-the-retired-xr-design-summary-apr-2026)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->

Hi Claude,

# Some general ground rules

0. Never look at files in directories above the directory containin this file
   (this is the "project" directory).
1. Never run git. Never run any git commands that edit history or remove
   uncommitted files. If you want to run "git diff", please ask first.
2. Do not run any code without my explicit permission. I generally like to run
   codes and copy and paste the result to you. There can be exceptions but you
   must ask permission.
3. Before you make very many edits, I like to have a plan that you and I have
   worked out. I like to discuss the plan with you and to be certain of the
   plan before having you make many edits. Please check in with me if anything
   is not clear, you cant find something, or your're unsure what I'm talking
   about. It is always best for you to check in with me!
4. Number 3 above applies at any point in our work. If there is an issue and
   I suggest something, I want you to discuss with me and not rush off trying
   to fix it (unless it's less than about 10 lines of code).
5. I want you to default to SHORT summaries. I'd like a
   concise summary from you directly and it would be nice to ask if i'd like
   additional detail with the summary. Please do not cretae summary files
   without explicit permission.
6. I want you to ask for permission before spawning additional and/or parallel
   agents. I want to be sure the overhead is justified before hand.
7. Use precise, non-jargony language -- to the point of showing code rather
   than describing it. E.g. instead of "the `indices` parameter is shadowed",
   quote the two offending lines. Prefer plain statements over idiom:
   "the read-driven mode is what pws_phoenix uses", not "the read-driven
   mode is the load-bearing path for us". Spell out names ("mpix_meta",
   not "meta-root").

I'm looking forward to working with you, this will be fun. Please give a quick
acknowledgement of these ground rules before we start. Thank you!

# Project context

`pws_phoenix` is a rewrite of pywatershed, a physically-based hydrological model.

The goals of the rewrite are to:

1. integrate closely with the xarray dataset model
2. improve performance as much as possible. to that end
   a. integrate with the mpixarray package
   b. leverage numba to the fullest extent possible
   c. optimize IO, particularly output
   d. explore vectorization
   e. focus on accelerating the embarassingly parallel nature of (non-cascading)
   HRUS to start.
3. Use numpy refs underlying xarray to the fullest extent to keep the memory
   footprint low
4. Provide a reasonable pathway to port existing pywatershed concrete Process
   implementations into pws_phoenix.

More design design considerations are writen down in the top-level README.md,
please read that.

Explicitly solved hydrologic models like `pws_phoenix` advances one timestep at a time (Markov dependency via `var_previous`). The spatial dimension is typically an unstructured vector (HRUs), occasionally 2D (x,y). Time × space is therefore the natural chunking shape for scaling studies.

If additional context arises about this project which is useful to add, please let me know

# Environment (tests and tooling)

Two envs (Nov 17, 2026): **`pwpx`** (serial, the default) from
`pws_phoenix/environment.yaml`, and **`pwpx_mpi`** from
`pws_phoenix/environment_mpi.yaml` = the same file plus the MPI +
parallel-IO stack in its marked `BEGIN/END parallel-io` block
(`tests/test_environment_files.py` checks they agree outside it: edit
both together). The full sweep (`tests/run_tests.sh`) needs
`pwpx_mpi`. The mpixarray ecosystem is pip-installed into `pwpx_mpi`
in dependency order (see README Installation) -- **mpixarray
branch `1.0.0`, mpix `main`** (Oct 2026; the old `pws` branch API is
gone). Both envs have pytest, mypy, ruff, and the pywatershed import-chain
deps for the parity tests (pywatershed itself is used from the mpix-root
clone via sys.path). Test data = this repo's `test_data/` (gitignored
except `generate/`), populated + derived from the pws-prms-oracle by
`test_data/generate/oracle_populate.py`, STARFIT data by
`starfit_fetch.py` (Nov 2026); `PWS_TEST_DATA` overrides the root
(`tests/conftest.py`); answer keys are PINNED in
`tests/prms_oracle.toml` (macos-arm64 only so far) and checked at
session start -- a regenerated oracle = a reviewed key bump, never a
silent shift. Run tests from the repo root:
`./tests/run_tests.sh` (serial + MPI, no skips allowed;
`--serial-only` / `--parallel-only` for one half).

# python assumptions/conventions

1. please use pyton 3.14 syntax, particularly for typehinting.
2. Please read the ruff.toml for line length setting.
3. Avoid single-letter variable names. For throwaway loop variables, prefer doubled letters, e.g. `cc` instead of `c`, `kk` instead of `k`.
4. Example notebooks are py:percent `.py` files written for USERS —
   follow `.claude/skills/notebooks/SKILL.md` (format mechanics, the
   required how-to-open header, and the pywatershed-numbered-notebook
   tone) whenever writing or editing anything under an `examples/`
   directory.
5. Every float `DataArrayMeta` declares `units=` from the closed
   vocabulary in `pws_phoenix/units.py` (int/bool fields may omit it);
   `tests/test_units.py` enforces it. A new unit = a new key in that
   table with its pint expression (`None` if pint cannot express it).
   FlowGraph fields in the graph's io units declare the placeholders
   `io flow units` / `io flow units x s` / `io storage units`,
   resolved at composition.

# Prime directive: memory

Keep the memory footprint lean and OBVIOUS. Concretely:

1. Reference, don't copy: an array handed to the framework (process_dict,
   Input, Map, Output) IS the working buffer. Never deepcopy anything
   that can hold data -- copy structure only (e.g. a two-level dict copy).
2. Every allocation must be one of: (a) model state, allocated once at
   assembly; (b) a declared, reused per-step window buffer
   (Input.current_values, Map.target_values, Output chunk buffers);
   (c) a temporary inside a numba kernel. Anything else is a bug, or
   carries a comment justifying it.
3. Watch for hidden copies and call them out in review: deepcopy,
   np.asarray/astype on existing arrays, fancy indexing, xarray ops that
   materialize (selection on lazy datasets -- see test_ref_behaviors.py).
4. The same principle in TIME: a process holds its fields' ndarray
   references and never does `self._obj[name].values` inside a step
   (`xr.Dataset.__getitem__` builds a DataArray per call, ~8-20 us; the
   lookups were measured at 82-99% of every process step). Implemented
   Oct 2026 as `Process._refs` (captured once at bind; `refs[name]` in
   every step method) -- `DEVELOPER.md` "Per-step data access"
   has the numbers, the one-ndarray-per-name invariant (serial and MPI)
   and the rules it imposes.

# pws_phoenix package design notes

These notes hold the RULES and the current mechanics. The reasons
behind each design are in `docs/design_description.md` (one entry per
design, with a table of them at the top). Port detail is in
`docs/PORTS.md`, known hazards in `docs/MAINTENANCE.md`, performance
rules in `DEVELOPER.md`.

The package `pws_phoenix/pws_phoenix/`:

- `clock.py`: `Time`.
- `data_io.py`: serial IO (`Input`, `Output`).
- `discretization.py`: `Discretization`.
- `maps.py`: `Map`, `MapMPI`.
- `process.py`: `DataArrayMeta` and the `Process` ABC.
- `model.py`: `Model` (serial) and `ModelMPI` (streaming).
- `config.py`: a minimal yaml -> `(process_dict, control, maps,
  discretizations)` loader.
- `budget.py`, `units.py`, `flow_graph.py`, `flow_graph_build.py`,
  `model_contract_graph.py`.
- `processes_concrete.py`: the toy Upper / Lower processes.
- `hydrology/`, `atmosphere/`: the pywatershed process ports, one
  process per module.
- `prms_translate/`: PRMS files -> model inputs. The core never
  imports it.

Import order: `model.py` is the top (it imports `data_io`,
`discretization`, `clock`, `process`); `config.py` sits beside it;
`maps.py` is foundational (numpy and xarray only); `process.py`
imports only `clock.py`.

## Object model

Reasons: `docs/design_description.md` "One shared dataset per grid,
the same structure in serial and MPI".

- The discretization (grid) is the unit of MPI decomposition. It owns
  ONE shared `xr.Dataset` holding every variable of its processes.
- Buffer sharing is STRUCTURAL: a same-named variable is added to a
  grid's dataset once, so processes that name it share it
  (`param_shared_name`, `Upper.flow -> Lower.flow`).
- The dataset is flat, not a DataTree. Two processes on one grid
  cannot each have a private variable of the same name: same names
  share, silently (a collision check is on the backlog).
- A process binds directly to its grid's dataset (`cls(grid_ds)`). It
  cannot tell a serial dataset from one rank's block.
- A serial run uses no MPI and no mpixarray. The two paths differ
  only inside `Discretization` and in the Model's run loop (the table
  below).
- `Discretization` is one uniform class, with no subclasses and no
  registry. Its identity is its key in the Model's `discretizations`
  dict.
- `finalize` RELEASES EXTERNAL RESOURCES; it does not delete data.
  Serial keeps its in-memory datasets for inspection; MPI closes
  `ds_mpi`. Do not make serial delete its data.

```mermaid
graph TD
    Model["Model — time loop + streaming · schedule"]
    Time["Time — the clock"]
    D1["Discretization: hru<br/>owns dataset <br/>(its processes' vars) <br/>+ decomposition"]
    D2["Discretization: segment<br/>owns dataset <br/>(its processes' vars) <br/>+ decomposition"]
    Map["Map: hru ⇄ segment<br/>fwd/rev transforms (e.g. aggregate)"]
    P1["Process: Runoff (on hru)"]
    P2["Process: Routing (on segment)"]

    Model -->|advances| Time
    Model -->|owns| D1
    Model -->|owns| D2
    Model -->|owns| Map
    D1 -->|hosts / owns data| P1
    D2 -->|hosts / owns data| P2
    P1 -.->|computes on| D1
    P2 -.->|computes on| D2
    Map -.->|couples| D1
    Map -.->|couples| D2
```

"hosts" = the grid owns the process's data and holds the process
object. The Model keeps the schedule (execution order across grids)
separately.

|                       | serial                      | MPI                                 |
| --------------------- | --------------------------- | ----------------------------------- |
| Discretization `comm` | `None`                      | a real comm                         |
| backend / extent      | plain xr, full extent       | mpixarray, decomposed               |
| `decompose()`         | identity                    | `parallelize`                       |
| a Process's `_obj`    | `disc.dataset` (persistent) | per-step streaming window (rebound) |
| time loop             | `for tt in range(n)`        | `for step in iterate()`           |
| input feed            | `Input` objects → dataset   | streaming `src` refill              |
| output / `finalize`   | zarr; keeps its data        | mpixarray NetCDF; releases the ds   |

Under MPI, assembly interleaves the grid and the Model, because
mpixarray requires `as_iterable` before buffers are declared:
`decompose` (grid, -> `ds_mpi`) -> `as_iterable` (Model, ->
`ds_mpi_stream`) -> declare buffers. Serial assembly is the grid's
alone.

## Variable taxonomy: parameters vs inputs

A field's `kind` and its time axis, set against MODEL TIME (daily,
fixed, known at init), decide how the framework treats it:

- Static parameter (`kind="parameter"`, no time axis): loaded once,
  resident, read-only.
- Time-varying parameter (`kind="parameter"`, a time axis that is NOT
  model time, such as `month` or day of year): resident, read-only.
  The process looks up the current slice, for example
  `param_up_1[time.month - 1]`.
- Input (`kind="input"`, or `"mutable_input"` when a process edits it
  in place; time axis == model time): one model-time slice is served
  per step.
- Internal parameter (`kind="parameter_internal"`): computed at init,
  never supplied.

Rules:

- A `parameter` declared on the model `time` axis is a misdeclaration
  and raises in `ModelMPI._build`: a variable on model time is an
  input.
- The process holds `time` and does the lookup. `_calculate` receives
  raw numpy and scalars, never the `Time` object (the numba
  boundary).
- Calendar fields are 1-based: a positional lookup uses `field - 1`.

## Serial path (`Model`)

- The Model assembles ONE shared `xr.Dataset` per grid from its
  processes' field declarations (`Model._add_process_fields`) and
  binds each process to it.
- The Model copies only the STRUCTURE of `process_dict` (a two-level
  dict copy, NO deepcopy). The caller's in-memory arrays ARE the
  model's working buffers, so the model's read-only flags
  (parameters, read-only inputs) land on them
  (`test_zero_copy_inputs`).
- The selective in-place `parameters[pp].load()` before a parameter
  is wired into the grid dataset is required for file-backed
  parameters (`tests/test_ref_behaviors.py`).
- An unresolved process input raises at assembly
  (`Model._validate_inputs_resolved`). Execution order is the order
  of `process_dict`.
- A time-varying input is given as a `(time, grid)` DataArray, the
  path of a file that holds it, or the path of ONE file that holds
  several inputs (each is the variable of its own name; the file is
  opened once). A file-backed input stays on disk and one time row is
  read per step, unless `control["load_all"]` is set. The per-step
  buffer is float64 whatever the data hold.
- An input is on `("time", grid)` or `(grid, "time")`, in serial and
  under MPI: the order is taken from the dim names, per input, and
  the answers are the same bit for bit. Rules:
  - Never transpose or copy what was read. The step takes a row or a
    column by an explicit branch (`Input.advance`, `ModelMPI.run`).
  - A slow order warns, it does not raise: ONE `UserWarning` per
    build (rank 0 under MPI) for inputs stored without chunks whose
    order takes at least 100 times the pieces of the other
    (`data_io.slow_order_note`).
  - `(time, grid)` is what the translation writes. The other order is
    a copy: `utils.transpose_netcdf`,
    `translate_domain(cbh_transpose=True)`,
    `write_mpi_input_file(transpose=True)`.
  - Reasons: `docs/design_description.md` "An input on either order
    of its two dims"; the read costs: `machine_probes/README.md`.
- `control["start_time"]` / `control["end_time"]` (each optional,
  both included) restrict the run: every input is sliced to them (a
  view, not a copy), and a bound that is not a time in an input
  raises. Without them the run covers the inputs' whole time axis.
  `ModelMPI` takes the same two keys (see "MPI path").
- Derived parameters and map weights (solar tables, `hru_in_to_cf`,
  segment order, the weights) ALWAYS come from a preprocessed file,
  serial and MPI (JLM, Nov 30, 2026; `preprocess.resolve_preprocessed`).
  Rules:
  - `assemble_from_control` / `model_from_control` /
    `mpi_model_from_control` take `preprocessed=` as a REQUIRED path,
    never `None`. A missing file is derived, written and read.
  - `write_preprocessed_file=False` derives in memory and warns
    (`PreprocessedNotWrittenWarning`) at every build: for a parameter
    set that changes a derivation input. Never make it a default.
  - Under MPI rank 0 alone checks and writes; a failed write raises
    on every rank. A yaml with `preprocessed_file: null` raises with
    the `translate_domain --only preprocessed` command; a block build
    never writes.
  - Reasons: `docs/design_description.md` "Pre-processing" (every
    MPI rank deriving was 7.7 GB per rank on CONUS).
- A domain translated ahead of time builds through
  `prms_translate.assemble_from_translation(yaml, control,
  processes=None, hru_block=None, transposed=False,
  write_preprocessed_file=True)`
  (`model_from_translation` is the one-liner). Rules:
  - `processes=` names the control file's `process_dict` slots to
    KEEP (`assemble_from_control` takes it too). A grid left without
    a process is not built, and the Maps are built only when both of
    their grids are. It is a general choice: no argument is specific
    to the channel.
  - `hru_block=(start, stop)` builds the hrus `[start, stop)` alone
    and reads only those. Every kept process must be on `nhru`. The
    forcing is in memory over the run's window, in the file's dtype
    and dim order.
  - In that path nothing on `nhru` is held at the domain's extent
    after the build: a new read there is a read of the block, and an
    array read whole for a check is not cached
    (`xr.open_dataset(..., cache=False)`; a cached one makes the
    block's cut a view of it).
  - A block build checks nothing that needs the whole domain. Those
    checks (the preprocessed file's stamps, the forcing files'
    extent) are made ONCE by `prms_translate.verify_translation(yaml)`,
    in one process, before the runs that read blocks.
    `prms_parameter_defaults` is judged on the whole domain in both.
  - `transposed=True` reads the `(nhru, time)` forcing file. The
    caller chooses the file; no code picks it.
  - The package knows nothing of ranks or of calibration: the caller
    picks each process's block
    (`tests/test_hru_block_from_translation.py`). Reasons:
    `docs/design_description.md` "A domain translated ahead of
    time".
  - `prms_translate.cut_translation.cut_translation(yaml, out_dir,
    hru_positions=... or nhm_ids=...)` writes a translated domain of
    SOME of the hrus (in the source's order), read by the same
    entries. It holds hrus only: everything off the hru grid is
    dropped, and a build that keeps a process off it raises (the
    yaml's `cut_from` marks the domain). Its derived arrays are cut
    from the source's and stamped again, never derived again, so a
    model of the cut gives those hrus' columns of the source's model
    bit for bit (`tests/test_cut_translation.py`). The cut does not
    record its hrus' positions in the source: `nhm_id`, cut with the
    other parameters, is what names an hru in both. Segments and
    Maps in a cut: later (JLM, Nov 23, 2026).
- `Process._registry` (filled by `__init_subclass__`) resolves a
  process class named as a string; `config.load_model_yaml` uses it
  (import the defining module first).
- Output: `data_io.Output`, a buffered, time-chunked ZARR writer. One
  store at `control["output_serial_zarr"]` (a `.zarr` path, used
  verbatim), created once at init and pre-sized along `time`. Each
  full buffer is a region write, with the partial tail at
  `finalize`. Peak memory = the chunk buffers.
  `control["output_serial_zarr_compressor"]` is `"lz4"` (default),
  `"zstd"` or `None`, each lossless (`data_io.zarr_compressors`).
  `ModelMPI`'s rank-0 store takes the same key, judged on every rank
  (`tests/test_output_compressor.py`).
- `control["discretization_ids"] = {grid: xr.DataArray}` gives a
  grid's ids: 1-D, integer, named for what it holds (`nhm_id`), on
  the grid's own dim at the model's full extent. Rules:
  - Every output store of the grid writes them as a coordinate on
    the grid dim, beside the dim coordinate, which is ALWAYS the
    positions 0 to n-1: `ds.swap_dims(nhru="nhm_id")` selects by id.
  - Judged at build in the Model (under MPI on every rank): a grid no
    process is on, another dim, not integer, a name that is `time`,
    a grid, a process field or another grid's id name, a repeated id,
    a wrong length. Held by reference.
  - The translation fills the key from the parameter file
    (`nhm_id` on `nhru`, `nhm_seg` on `nsegment`) for the grids it
    builds; a block of hrus and a cut hold their own. The caller's
    own key is used as given (`{}` = no ids).
  - The flow graph's `nnodes` grid follows the same rule: its node
    ids (`nhm_seg`, then each new node's `node_id`) are
    `FlowGraphKit.node_ids`, written as the coordinate `node_id`.
    `insert_flow_graph` ALWAYS puts them in the key (they are
    constructed there) and drops the `nsegment` ids; a caller of
    `splice_flow_graph` passes `{"nnodes": kit.node_ids}`.
  - Tests: `tests/test_discretization_ids.py`,
    `tests/test_discretization_ids_translation.py`.

## MPI path (`ModelMPI`)

Uses the mpixarray 1.0.0 streaming API, with `comm=` passed
explicitly to every call and no `initialize_mpi` block (its exit
would build a prng and write `seed.json` on rank 0):
`open_dataset -> parallelize(dims=[mpi_grid]) -> as_iterable("time")
-> open_writer -> declare buffers -> create -> iterate -> write`.

- ONE distributed grid (`control["mpi_grid"]`, default `"space"`).
  One decomposed dataset (`ds_mpi`) carries every process's state,
  parameters, per-step input buffers and streaming outputs.
  `disc.decompose(ds)` does the space split; `as_iterable` (time)
  stays in `ModelMPI` (`ds_mpi` -> `ds_mpi_stream`).
- Any number of SERIAL grids, each built and held on every rank;
  their data never enter the mpixarray dataset. A Map from the
  distributed grid to a serial grid is a `MapMPI`: each rank's
  partial product, then `Allreduce(SUM)`. A Map from a serial grid to
  the distributed grid is not implemented.
- A serial grid's processes and inputs RUN on rank 0 only (Nov 24,
  2026): nothing on the distributed grid reads them, and rank 0
  writes their output and their restart state. On the other ranks
  their variables keep the values of the build: read a serial grid's
  state on rank 0. Every Map is still applied on every rank (a
  `MapMPI` ends in an `Allreduce`). `control["serial_grids_all_ranks"]`
  (default False) runs them on every rank; rank 0's values and both
  outputs are the same bit for bit (`tests/test_two_grid_mpi.py`).
- Processes bind directly (`cls(ds_mpi)`) and are rebound to each
  window the loop yields.
- `control["start_time"]` / `control["end_time"]` work as in serial:
  the opened input file is sliced to them BEFORE `decompose` (a lazy
  slice, nothing is read), and so is every serial-grid input. The
  model's time axis is that slice: step 0 is `start_time`, and the
  clock, the restart index and both outputs are on it. A restart's
  state time outside it raises. `_release()` closes the opened file,
  not the slice (`tests/test_time_window_mpi.py`).
- `control["mpi_window_steps"]` (default 1; `None` = the whole
  stream) is the depth of the time window, passed to `as_iterable`
  as `chunk_size`. mpixarray has ONE window: it is the depth of the
  read AND of the write. `run` reads each streamed input once per
  window, runs the window's steps in an inner loop, and writes the
  streamed outputs once per window. Each rank holds depth x its
  block of every streamed input (the file's dtype) and of every
  streamed output (the output's dtype, below). The answers are bit
  for bit the same at any depth (`tests/test_window_depth_mpi.py`).
- Inputs: a time-dimensioned file variable is windowed by
  `as_iterable` and shadowed by a `(grid,)` buffer, refilled each
  step with one day of the window read from `step.mpi.src`.
  mpixarray hands the window back in the FILE's order, `(depth,
  block)` or `(block, depth)` (`tests/test_transposed_stream_mpi.py`).
  Static parameters stay whole on `ds_mpi`, loaded into memory so
  their buffers are shared by reference.
- A distributed-grid parameter comes from `input_file` or from the
  process's `process_dict` entry (`"parameters"`, an `xr.Dataset` at
  full extent, as in serial); given in both, it raises. From
  `process_dict` each rank keeps a COPY of its block (a view would
  keep the full-extent array alive on every rank); a dataset still on
  disk is read by block. `input_file` then holds only the streamed
  inputs (`tests/test_parameters_in_process_dict_mpi.py`).
- `input_file` must hold a coordinate for the distributed grid
  (`write_mpi_input_file` and `write_cbh_netcdf` write the positions,
  `np.arange`). A file without one raises at build; the model never
  adds it.
- A domain translated ahead of time runs through
  `prms_translate.mpi_model_from_translation(yaml, control,
  transposed=False)`: the stream is the translation's forcing file
  (`transposed=True` = its `(nhru, time)` copy), the hru parameters
  come from `process_dict`. The caller chooses the file; no code
  picks it (`tests/test_mpi_model_from_translation_mpi.py`).
- Initial state is NOT in the input file (see "Initial state").
- Output is routed by OWNING grid. Distributed-grid variables stream
  through the mpixarray NetCDF writer
  (`control["output_parallel_netcdf"]`); serial-grid variables go to
  a rank-0 zarr `Output` (`control["output_serial_zarr"]`). The
  rank-0 branch holds no collectives, so it cannot hang.
- Output is optional, and a store exists only when a name is routed
  to it. No `control["output_var_names"]` (or an empty list): nothing
  is written, no writer is opened and no `(depth, block)` output
  buffer is declared. Names on one grid only: only that grid's store
  is created. A name without its grid's store raises; a store without
  the `output_var_names` key raises. mpixarray's `create()` is called
  only with an open writer (it raises without one)
  (`tests/test_no_output_mpi.py`).
- The hru NetCDF file holds the coordinates `time`, the grid
  (positions) and the grid's ids (`control["discretization_ids"]`),
  and no others: `create(coords=[...])` names them. The ids are put
  on the opened dataset at full extent before `decompose`; mpixarray
  splits and writes them. An id named as a variable the input file
  holds raises. The coordinates the missing-dims workaround adds
  (`nmonth`, ...) stay on the stream dataset alone
  (`tests/test_discretization_ids_mpi.py`,
  `tests/test_mpi_model_from_translation_mpi.py`).
- The streamed NetCDF variables are declared with
  `"fill_time": "never"`, always: otherwise HDF5 writes the whole
  file once with zeros at the build. Their dtype is
  `control["output_parallel_netcdf_dtype"]`, `"float64"` (default)
  or `"float32"`: the dtype on disk AND of each rank's `(depth,
  block)` output buffers. The state stays float64; a step's row is
  rounded as it is recorded. Another name raises on every rank
  before the writer is opened (`tests/test_output_dtype_mpi.py`).
  Reasons: `docs/design_description.md` "MPI NetCDF output: never
  filled at creation, float64 or float32".
- Do NOT unify the serial zarr writer and the MPI NetCDF stream
  behind one writer: the difference is intended.
- A raise must be collective: the ranks agree first (Allreduce), then
  all raise. One rank raising alone hangs the others at the next
  collective.
- The one exception: what rank 0 runs alone (a serial grid's
  processes and inputs) cannot raise collectively. `ModelMPI.run`
  makes those calls through `_call_alone`, which prints the traceback
  and ends the MPI job (`comm.Abort`). A new call that only one rank
  makes goes through it (`tests/test_rank0_alone_abort.py`, a serial
  test that launches the ranks itself).
- A build that raises closes what it opened: `ModelMPI.__init__`
  calls `_release()` (the input file, the NetCDF writer, the rank-0
  zarr `Output`), the same method `finalize()` calls. A new resource
  opened in `_build` is closed THERE, reached through an attribute
  set before anything after it can raise
  (`tests/test_bad_build_mpi.py`). The serial `Model.__init__` does
  the same (`Model._release()`, `tests/test_bad_build.py`). Both
  assign `self.output` only once its zarr store exists.
- `control["progress"]` (default False) turns on mpixarray's rank-0
  progress bar. It counts windows, not steps.

Known mpixarray limits:

- `as_iterable` requires the streaming dim to be a real
  dim-coordinate.
- A derived buffer with a second dimension cannot be declared: buffer
  creation decomposes EVERY dim, and only the grid dim is safely
  decomposable.
- A non-`time` extra dim on a resident variable (a `(month, space)`
  parameter) survives `as_iterable` untouched and stays
  space-decomposed.
- More than one streamed `(time, grid)` output variable needs the
  `MPI_Dataset.__setitem__` fix, which is upstream (merged into the
  local clone Nov 20, 2026). `tests/test_prms_groundwater_mpi.py`
  streams two.
- At every window mpixarray slices the opened file (the "parent") by
  EVERY dim of the stream dataset (`MPI_Object.src`:
  `parent.isel(outer_slice_dict)`). A variable put on the stream
  dataset from memory, on a dim the file lacks, makes `iterate` raise
  `Dimensions {...} do not exist`: a `(nmonth, nhru)` parameter from
  `process_dict` with a file of `time` and `nhru` only. WORKAROUND in
  `ModelMPI._build`: before `decompose`, the opened dataset gets a
  coordinate (`np.arange(size)`) for each dim that only the supplied
  parameters have. It holds no parameter data. Reported upstream
  Nov 20, 2026; the fix asked for there is
  `isel(..., missing_dims="ignore")`. Remove the workaround when
  mpixarray has it.
- Uneven decomposition works (765 hrus over 4 ranks).

## Global state: `Time` and options

- `Time` (`clock.py`) is the model clock: daily, fixed, known at
  init. It is PASSED to `calculate(dt, time)`; `advance()` takes no
  time.
- It exposes `.current` (a `datetime64`), `set_index(i)`, and the
  calendar fields `year`, `month`, `day_of_month`, `doy`, `dowy`
  (day of water year, from Oct 1), `jsol`, `current_epiweek`. All are
  1-based and match pywatershed's formulas.
- Serial: the Model drives the loop and calls `time.set_index(tt)`.
  MPI: mpixarray owns the loop, and `Time` is set from each streaming
  `step`. A process reads it identically either way.
- Into a `@staticmethod _calculate` pass raw scalars (a month index):
  numba cannot take the `Time` object.
- Options are construction-time configuration, consumed at build and
  never needed by a process at run time. The Model's `control` dict
  plays this role; there is no `Options` class yet.
  `config.load_model_yaml` is a first probe of reading it from a
  file.
- Threads: the main kernel of every hru-grid process is ALWAYS
  compiled `parallel=True` (one kind of kernel, so the numba cache
  cannot serve the other kind). `control["numba_n_threads"]` (default
  1; per rank under MPI) is the count: the Model calls
  `numba.set_num_threads` at build and at the top of `run()`, and
  does not restore it. The `NUMBA_NUM_THREADS` environment variable
  is only the maximum; a count above it raises (collectively under
  MPI). A kernel called without a Model runs on whatever was last
  set. Rules and numbers: `DEVELOPER.md` "Numba threading".

## Units mode

Reasons: `docs/design_description.md` "Units mode: closed vocabulary,
two boundaries, kernel tests". How the kernel-test harness works:
the docstring of `tests/kernel_units.py`.

Declaring:

- Every float `DataArrayMeta` declares `units=` from the CLOSED
  vocabulary `units.VOCABULARY` (key -> pint expression, `None` where
  pint cannot express it). A new unit = a new key. pint touches
  strings only; arrays stay plain numpy.
- `fraction` = a proportion; `none` = a dimensionless flag stored as
  float. A temperature difference is `delta_degF` / `delta_degC`. A
  rate coefficient keeps its physical `1/day` though a daily kernel
  applies it per step.
- A FlowGraph field in the graph's io units declares a placeholder
  (`io flow units`, `io flow units x s`, `io storage units`),
  resolved at composition.
- `tests/test_units.py` enforces all of this twice: by a source scan
  of literal `DataArrayMeta(` calls, and over the resolved fields of
  every registered class. A `_meta` helper takes `units` as a
  REQUIRED argument.

Two boundaries, deliberately separate:

- PRMS boundary (`prms_translate/prms_units.py`): PRMS's metadata
  words -> vocabulary keys, with a by-name table for PRMS strings
  that are wrong or vague. `package_parameters` RAISES when a
  declaration and the translation disagree: a table or declaration
  bug, never data. Metric precipitation raises (the kernels are
  imperial).
- Model boundary (`control["units"]`, judged at build): `None`
  (default; pint is never imported) | `"check"` | `"convert"`.
  `control["units_patch"] = {name: key}` overrides a supplied
  array's attrs.
- What "convert" converts, and where:
  - A PARAMETER is the model's working buffer: converted in place,
    once, at build (`units.reconcile`).
  - Anything the model COPIES is converted in the model's copy, and
    the supplied data are never edited (`units.conversion`): supplied
    initial state, restart files, and every INPUT (in memory,
    file-backed, or streamed under MPI).
  - An input's one-step buffer is converted after each refill
    (`Input.advance`, `ModelMPI.run`): the row is widened to float64
    first, then one multiply (and one add for a temperature) per
    converted input per step. Nothing runs when the units agree.
  - One buffer serves every consumer of an input: consumers that
    declare different units for it raise at build.
- Restart state held in python attributes is not checked.
- Budget units are compared as strings, which is exact with a closed
  vocabulary.

Kernel units tests (`tests/test_kernel_units.py`): a kernel's
undecorated body runs on pint Quantity arrays built from the
declarations, and its magnitudes are compared bit for bit with the
compiled run.

- Kernel argument names == field names. The exceptions are listed in
  the harness: `ARG_FIELDS` (an argument fed a derived `_`-field) and
  `NON_FIELD_UNITS`.
- A zero or a threshold of a working unit is a named module float
  (`_ZERO_INCHES = 0.0`, `_NEARZERO_ACRES`), never a bare literal.
  pint rejects a bare number assigned into a dimensional array, and
  a bare sentinel in `==` / `!=` is silently False / True.
- Helper njit functions are patched to their `.py_func`. Every patch
  has a must-fail test.
- Every line of the kernel and of its patched helpers must execute in
  the Quantity run. A line no input can reach carries
  `# units-test: unreachable (<reason>)`.
- The harness multiplies the `PER_DAY` coefficients by `1 day` before
  the call. A `UnitStrippedWarning` is an error.
- One kernel per PR. Done: groundwater, canopy, channel (and its init
  derivation), soilzone, runoff, and the Ag families. Not yet: snow,
  atmosphere, the stream-temperature group, the FlowGraph node types.

## Budgets

Conservation checks are DATA on the process (`budget.py`,
`Process.budgets`). Reasons: `docs/design_description.md` "Budgets as
data in the owning Process". Which process declares what:
`docs/PORTS.md`. Hazards kept verbatim: `docs/MAINTENANCE.md`.

- Declare `budgets = {"mass": {"inputs": (...), "outputs": (...),
  "storage_changes": (...), ["exchanges": (...)]}}`. Every term
  carries `DataArrayMeta.units`, and one budget's units must agree.
  Mass and energy are separate named budgets.
- A variant REDECLARES the whole dict.
- The generated `{Class}_{budget}_*` fields are
  `kind="budget_variable"`: reported by `get_budget_variables()`, and
  by `get_variables()` only with `include_budget=True`.
- Balance: `inputs + exchanges == outputs + storage_changes` within
  `budget_rtol` / `budget_atol` (default 1e-10). nan counts as an
  imbalance.
- The process owns the declaration, the fields, the kernel and
  `check_budgets()`. The Model owns when (right after each
  `calculate`) and the reaction: `control["budget"]` = None | "warn"
  | "error". Under MPI the ranks agree first, then all raise.
- USER RULE: only the Model checks budgets. Drive a lone process as a
  one-process Model, never by hand.
- PRMSChannel declares none: per segment it would be an identity (see
  its module docstring).

## Parameters: owned by a grid, or computed at init

- `Discretization(dims, parameters=<dataset or Path>)` owns grid
  parameters (`hru_area`, `tosegment`, ...). Assembly takes a
  declared parameter from the grid first, then from the process's
  `parameters`. A process still DECLARES every grid parameter it
  reads. Under MPI the distributed grid's parameters come from the
  input file or from `process_dict` (see "MPI path"); a
  `Discretization` with parameters is for serial grids only.
- `Discretization.topological_order` replicates pywatershed's
  construction EXACTLY (networkx): a different valid order changes
  float accumulation downstream.
- Three init hooks, each run over ALL processes before the next,
  after binding and before the run loop; all LOCAL (no collectives).
  Reasons: `docs/design_description.md` "Three init hooks".
  - `allocate()`: once per model. Private arrays and tuples of array
    references. The ONLY hook that may allocate.
  - `init_from_params()`: the `kind="parameter_internal"` fields
    (allocated like variables, frozen read-only after ALL processes'
    hooks have run), private parameter-derived values, parameter
    checks that raise. Writes NO variable, takes no `Time`. Safe to
    run again.
  - `init_state(time)`: the cold-start default of every variable and
    of private state, clock at index 0. Runs after the freeze: a
    write to a `parameter_internal` raises. Reads no input (under
    MPI inputs exist only inside the time loop). Safe to run again.
  - `tests/test_init_replay.py` checks a process against these
    contracts (state replay, parameter replay).
- pywatershed's channel init edits `seg_slope` in place. That is not
  replicated (grid parameters are read-only); see `prms_channel.py`.

## Initial state

Reasons: `docs/design_description.md` "Initial state: the restart
variables, supplied under their own names".

- Starting state = the `restart=True` variables. The order in both
  paths: allocate -> `init_state(time)` sets each default -> supplied
  state (an array in the process's `process_dict` entry under the
  variable's OWN name) or `control["restart_read"]` overrides it.
  Both together raise.
- A process never consumes state from a parameter. PRMS's
  `gwstor_init` / `segment_flow_init` are translated only in
  `prms_translate.prms_initial_state`.
- No nan check: nan is legitimate state.
- `Process.state_groups`: supplying only part of a group raises.
- `Process.required_initial_state`: restart variables with no
  default. The Model raises when one is neither supplied nor
  restarted. `check_initial_state()` returns messages and the Model
  raises, on every rank.
- STARFIT's `lake_storage_sub` is required, in MCM in a cfs graph
  too. The requirement is by class: a graph with a STARFIT type and
  no reservoir rows supplies an all-nan array.
- Still fed from parameters, by decision: the `*_init_frac`
  parameters (soil zone and ag) and runoff's `dprst_frac_init`.
- KNOWN GAP: one first-step block overwrites supplied state on a
  cold start (a restart resumes past it): StarfitDailyFlowNode's
  first substep.
- Under MPI the initial state is NOT in the input file: it is
  supplied at full extent and each rank writes its own block.

## Backlog

- An `Options` class (the `control` dict serves for now) and
  `Model.from_yaml()`.
- The full `Discretization` class: its topology role, and whether
  `as_iterable` aligns across two or more grids.
- A lazy input lifecycle (`ModelInputs`, `resolve_inputs()`).
- Time-varying parameters on a coarser linear axis (per year, per
  year and month).
- `Output` beyond one spatial dimension (it fails loudly today).
- A check for name collisions at assembly.

## Porting pywatershed processes

Every NHM process is ported (July 2026), serial and MPI: groundwater,
channel, runoff, soilzone, canopy, snow, atmosphere (solar geometry
is a parameter factory, not a Process), the NoDprst and Ag variants,
hydraulic geometry and stream temperature.

**Read `docs/PORTS.md` before port work**: the inventory with each
process's tolerance, the conventions, the snow story, domain facts,
the Ag ports, the stream-temperature chain, restart, the backlog.
The reasons behind the designs are in `docs/design_description.md`
("Ports and variants"). What each port kept, dropped or guarded is in
its module docstring.

Rules:

- Names verbatim (parameters, inputs, variables). A flux mapped onto
  another grid gets a new name (`seg_sroff_vol`).
- A kernel is an explicit element loop with scalar temporaries,
  output buffers first, written in place, in pywatershed's order of
  operations per element. Its scalar helper functions stay separate
  njit functions with verbatim signatures.
- No fastmath. Not ported: adapters, `calc_method`, `verbose`, unused
  declared parameters.
- Frozen parameters are never edited. Where upstream edits a true
  parameter, prove the edit a no-op and comment it, or guard with
  `NotImplementedError`.
- Upstream quirks are preserved and commented, not fixed. A
  deliberate departure is logged in `docs/MAINTENANCE.md` (three so
  far: snow `freeh2o`, SourceSinkFlowNode's harvested outflow,
  PRMSRunoffAg's areas from the current step's `ag_frac`).
- A PRMS "dynamic parameter" is an INPUT and is handled as one
  (`ag_frac`): what a process derives from it is a result of the
  current step, not state.
- Tolerance: pywatershed's OWN autotest standard for that process
  (1e-13 groundwater to 1e-3 snow). Do not chase tighter than the
  process's precision floor. Tests downstream of snow use an
  outlier-fraction criterion, because the answers come from
  pywatershed's fastmath path.
- A variant extends a minimal base class only when its interface is
  a strict superset; otherwise it is a sibling class sharing
  module-level njit helpers.
- NO SKIPS: `tests/run_tests.sh` passes `--error-for-skips`. A
  parametrization that does not apply asserts something true of that
  case.
- Tests load and close netCDF files (`xr.load_dataset`), except
  `tests/test_ref_behaviors.py`, which pins lazy-open behavior.
- pywatershed's output files use the dim `nhm_id`, its parameter
  files `nhru`: rename to the grid dim. A mismatched input dim raises
  at build.
- `dt` is SECONDS (86400.0) for real models.
- The pywatershed repo lives at the mpix meta-repo root; its answers
  are in `test_data/<domain>/output*/`.

## FlowGraph

`flow_graph.py` (the `make_flow_graph` class factory and the njit
graph kernel), `flow_graph_build.py` (`splice_flow_graph`, `NewNode`,
`FlowGraphKit`), node types in `hydrology/*_flow_node.py`. Every
pywatershed node type is ported (July 2026): channel, pass-through,
obsin, source_sink, starfit, starfit_source_sink, starfit_daily.
The reasons are in `docs/design_description.md` ("FlowGraph"). Each
node type's module docstring records what was ported verbatim and
what was not.

Rules:

- A FlowGraph is a Process on its own `nnodes` grid. That grid owns
  `to_graph_index` (0-based, -1 = outlet; PRMS's `tosegment` is
  1-based, 0 = outlet: `topological_order(one_based=...)`).
- Adding a node type = its `fields` plus the contract functions:
  numpy init and advance, and njit `prepare(inode, state)`,
  `substep(istep, inode, state, tctx, n_sub)`,
  `finalize(inode, n_sub, state)`. NO kernel edit.
- An njit type function writes only through `state`, the namedtuple
  of the graph's arrays passed as an ARGUMENT: numba makes an array
  captured by a closure read-only.
- A type's fields are `(nnodes,)` arrays in the union of all types'
  fields. Write OWN rows only (`node_type_names` locates them); nan
  marks "does not apply".
- Parameters freeze at assembly: data preparation is the caller's,
  and a node type raises on bad values in its own rows.
- `n_substeps` and `io_in_cfs` belong to the graph. No unit branches
  in njit code: the STARFIT family multiplies by per-node factors
  that are 1.0 in a cms graph.
- Say "node TYPE", never "kind" (`DataArrayMeta.kind`).
- No FlowGraph MPI code: under MPI the graph's grid is a replicated
  serial grid fed by MapMPI.
- Lateral inflows are three Map-fed inputs summed in the kernel; an
  inserted node is a zero row in the weights.
- Do not "fix" these: the obsin latch (a negative observation holds
  the first substep's inflow all day), and STARFIT daily mode's
  one-day lag (it cannot match the STARFIT reference; the hourly
  node with `n_substeps=1` does).
- Tolerances: 1e-10 against drb `seg_outflow` (pywatershed's own
  scalar-node standard); 1e-7 against the STARFIT reference means;
  daily mode by parity with pywatershed's own node, which needs
  pywatershed importable.
- The mixed channel + STARFIT test domain is ucb_2yr (Big Sandy), NOT
  drb.

## Schedule and Maps

Reasons: `docs/design_description.md` "Maps: a per-variable
correspondence between grids, applied once per step".

- Execution order is the order of `process_dict`. Every `advance()`
  runs before any `calculate()`, so a read of another process's
  `*_prev` is the prior step's value.
- A Map couples two grids for ONE variable through static weights:
  `Map(weights=..., grid={"hru": "segment"},
  variable={"flow": "flow"})` (keyword-only, `{source: target}`
  dicts). A Map never ORIGINATES a quantity: a calculation belongs to
  a process on the grid where its inputs live.
- Maps are required, and never placed in the order. Each is applied
  exactly ONCE per step, immediately before its FIRST consumer
  (`Model._resolve_maps` assigns it, `calculate` applies it). Later
  consumers re-read the target buffer.
- A mapped value is a per-step constant after its apply. That is
  guaranteed at build: the source variable has one owner, and every
  declared writer on the source grid (a `mutable_input` declarer
  included) precedes the first consumer. There is no run-time
  tracking.
- A Map HOLDS only the nonzero entries of its weights:
  `maps.SparseWeights(rows, cols, vals, shape)`, the row index,
  column index and value of each entry. `weights=` takes that or a
  full `(n_target, n_source)` array, which is converted at
  construction and not kept. Never build the full matrix for a real
  domain (54 GB for the NHM): `mm.weights.dense()` is for tests and
  small domains.
- Weights in a file are three 1-D variables, `<name>_rows` /
  `<name>_cols` / `<name>_vals` (`SparseWeights.to_dataset`): in the
  pre-processing file, and accepted beside a full matrix by the
  model yaml's `weights:`.
- `_resolve_maps` also raises on a weights shape that does not fit
  the grid sizes, an unknown grid, a missing source variable, and an
  unused Map.
- Explicit, one-pass coupling only. Iterative coupling between grids
  is out of scope.
- A mapped flux has a NEW name on the target grid (`seg_sroff_vol`).
  Fluxes are mapped separately and summed in the consumer's kernel.
- Weights for a pywatershed aggregation are derived by probing its
  kernel with basis vectors (`derive_aggregation_weights`). It still
  fills full matrices: not usable on a large domain yet.

## Open design topics

- Process composition (a Process that has a sub-Process, as in
  pywatershed's development branch): encapsulated (the outer declares
  the union of inputs and outputs, the inner is hidden from the
  schedule) or transparent. FlowGraph's answer for its own case:
  sub-units compose as DATA (type codes, union fields, per-type
  kernel functions), not as contained objects.
- A reverse direction for a Map (disaggregation), and a Map from a
  serial grid to the distributed grid.
- A default process order, subsetted to the active processes.
- A buffer-ownership rule (one owner, the others view).
- Whether one process class can appear twice in a model.
- The assumption of one `dt` for every process.
- mpixarray's planned streaming DataTree (child datasets with
  different spatial dims, streamed together, with mapping between
  them) is expected to take over the roles of the replicated serial
  grids and of `MapMPI`, at the `Discretization` and `Map` seams.
  Until then a DataTree is at most an output view over the flat
  datasets.

## Input structuring: serial vs MPI, multi-file / datatree (June 2026)

Design discussion -- **not yet implemented.** Dislike of the "kitchen sink"
all-in-one MPI input file, which gets worse as processes grow. This is the
input-side **mirror of the flat-dataset decision** in "Object model" (same
logical-vs-physical split); one naming/namespacing convention should serve all three:
input grouping <-> runtime var names <-> output groups.

**The asymmetry today:**

- **Serial is already structured** -- the `file` path writes one NetCDF _per
  logical input_ (`parameters.nc`, `forcing_0.nc`, ...) and the Model dedups
  shared files. Multi-file input already works.
- **MPI is the kitchen sink** -- `make_toy_input(...).to_netcdf(one_file)`,
  then `open_dataset -> parallelize -> as_iterable`. The single file is
  forced by the _dataset-anchored_ streaming API: `as_iterable`/`iterate`
  drive **one** time loop over **one** dataset. So the gap is MPI-only.

**DataTree's honest fit:** attractive as _input packaging_ -- an on-disk
hierarchy (`/parameters/upper`, `/forcing`, ...) gives the structure +
namespacing wanted, and DataTree-on-zarr is a real format. But mpixarray
can't parallelize/stream a DataTree (serial-only there; no cross-node buffer
sharing), so **flatten it to flat Dataset(s) before handing it to mpixarray.**
That makes datatree _storage sugar_, not a runtime container -- which dodges
the mpixarray-fork problems.

**The lever -- split static vs streamed inputs:**

- _Static_ (params; space-only): trivially merged into the one `ds_mpi`
  after `parallelize`, load-once. Multi-file here is ~free and keeps the
  structural sharing. (ICs left the combined file Nov 2026 -- see "Initial
  state". JLM, Nov 2026: the same argument
  applies to parameters -- a combined file is "baked" to one parameter
  set, and calibration swaps parameters -- so forcings, parameters and
  ICs should be SEPARATE files; only streamed forcings need the one
  streamed dataset.)
- _Streamed_ (time-varying forcings; time x space): the **only** hard part --
  multiple streamed files = multiple `iterate` loops to co-step.

**Two strategies (the "merge or manage" framing):**

- **merge** -- combine into one stream; keeps structural buffer sharing, but
  the merge must stay stream-compatible.
- **manage** -- co-iterate N streams; keeps disk structured, but needs API
  support _and_ reintroduces cross-stream buffer sharing.

**Crux question for the mpixarray dev:** can >= 2 parallelized + streamed
datasets be co-iterated (or merged) into one streaming view? (July 2026:
this is the streaming-DataTree goal -- see "Open design topics".)

**Near-term, low-risk path:** accept structured / multi-file (or a DataTree)
input, **merge/flatten the static parts into the one `ds_mpi` before
`parallelize`,** and defer multi-_streamed_-forcing to the dev question above.
Keeps the current MPI path intact and makes input-authoring symmetric with
serial.

## Prior art: xarray-simlab & Landlab (from the retired xr design summary, Apr 2026)

Distilled from `incarnations/xr/design_summary.md` (retired -- full text in git
history). These comparisons still inform the direction.

**xarray-simlab** (https://xarray-simlab.readthedocs.io)

- _Variable declaration:_ simlab uses class-level, attrs-style declarations with
  `intent` (`xs.variable(dims='x', intent='inout')`, `xs.foreign(Other, 'v',
intent='in')`). Our `DataArrayMeta` fields are the same spirit; `xs.foreign` is
  the explicit, build-time-checked equivalent of our by-name inter-process input
  wiring (we resolve at runtime).
- _Dependency resolution:_ simlab builds an explicit DAG and topologically sorts;
  we use process order -- equivalent for linear chains, less safe for diamonds
  (see the schedule notes above).
- _Data sharing:_ simlab routes foreign vars through a state store each step
  (more copying); ours is zero-copy numpy-reference sharing -- faster but
  dependent on xarray/numpy internals (hence `tests/test_ref_behaviors.py`).
- _Interface:_ simlab is `xr.Dataset` in/out (notebook-friendly); ours is
  explicit config + separate streamed IO (better for long / MPI runs).
- _Net:_ simlab is more polished / compositional / ecosystem-integrated; ours
  makes more deliberate performance/memory choices and is more transparent about
  in-memory layout.

**Landlab** (https://landlab.readthedocs.io)

- _Sharing:_ Landlab components read/write a shared `ModelGrid` field dict
  (implicit sharing by field-name string -- a global namespace); we wire numpy
  buffers explicitly at init (asserted) -- more transparent in the framework,
  less at the script level.
- _Grid-centricity:_ Landlab is deeply 2D-grid-centric; ours is
  dimension-agnostic (space is just an xarray dim -- natural for HRUs /
  sub-basins / 1D reaches; Landlab wins for gridded 2D PDEs).
- _Component interface:_ Landlab's `_input_var_names`/`_output_var_names` +
  `run_one_step(dt)` parallels our `get_inputs()`/`get_variables()`; we split
  `advance()` (state bookkeeping) from `calculate(dt)` (physics) -- cleaner when
  advance is non-trivial (saving `*_previous`).

**Architecture conclusion (Landlab coupling) -- feeds the Maps/Discretization
design.** From the summary's Section 9 (detail in
`external_repos/landlab/landlab_overview.md`):

- A formal **Discretization** (an `xr.Dataset` of HRU areas / connectivity /
  slopes) is worthwhile independent of Landlab and is the **natural unit of MPI
  partitioning** -- the core decision at the top of these notes.
- Keep coupled models on **separate grids**; compute **conservative mapping
  operators offline** as **sparse weight matrices**; use **BMI** as the runtime
  exchange layer (no shared grid object). Same shape as the bidirectional
  **Maps** in the forward-design section (fwd/rev transforms, cross-grid weights).

**Still-open items noted in the summary:** normalize paths (`.resolve()`) before
file dedup; cross-input time-consistency validation (relates to _Input
structuring_ above); finish or remove the from-file `get_mutable_inputs` path.
