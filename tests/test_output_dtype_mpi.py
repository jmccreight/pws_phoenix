"""The NetCDF file ModelMPI streams (control["output_parallel_netcdf"]):
its dtype is control["output_parallel_netcdf_dtype"], "float64" (the
default) or "float32", and its variables are never filled by HDF5
when they are created.

The two-grid toy (Upper distributed on "hru" -> MapMPI -> Lower
replicated on "segment") is run once per choice: the key absent,
"float64", "float32". Checked:

- each rank's output buffer and the file's variable have the dtype;
- the absent key and "float64" give the same values bit for bit;
- the "float32" file holds the float64 file's values rounded to
  float32, bit for bit (and the rounding changes some value, so the
  comparison can tell the two apart);
- the final state of every variable on every rank does not depend on
  the choice (the state stays float64);
- the variable's HDF5 fill time is "never" under every choice;
- another dtype raises on every rank and leaves no file.

All collective MPI ops live in the module-scoped fixture; tests are
pure asserts.

Run with:
    mpirun -n 4 pytest --with-mpi tests/test_output_dtype_mpi.py -v
"""

import pathlib as pl
import shutil
import tempfile
from typing import Any

import h5py
import numpy as np
import pytest
import xarray as xr
from mpi4py import MPI

from pws_phoenix.maps import MapMPI
from pws_phoenix.model import ModelMPI
from pws_phoenix.processes_concrete import Lower, Upper

NETCDF_NAME = "out.nc"
DT = np.float64(1.0)
NOT_GIVEN = "the key is absent"
CHOICES = (NOT_GIVEN, "float64", "float32")
EXPECTED_DTYPE = {
    NOT_GIVEN: np.float64,
    "float64": np.float64,
    "float32": np.float32,
}
OTHER_DTYPE = "float16"


@pytest.fixture(scope="module")
def tmp_dir():
    """One shared temp dir: rank 0 creates it, broadcasts it and
    removes it."""
    comm = MPI.COMM_WORLD
    tmp = tempfile.mkdtemp() if comm.rank == 0 else None
    tmp = comm.bcast(tmp, root=0)
    assert tmp is not None
    yield pl.Path(tmp)
    if comm.rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)


def _final_state(model: ModelMPI) -> dict[str, np.ndarray]:
    """This rank's values of every variable of every grid."""
    state: dict[str, np.ndarray] = {}
    for proc_name, proc in model.model_dict.items():
        grid = model._proc_grid[proc_name]
        dataset = model.discretizations[grid].dataset
        for name in type(proc).get_var_names(include_budget=True):
            state[f"{grid}/{name}"] = dataset[name].values.copy()
    return state


@pytest.fixture(scope="module")
def runs(tmp_dir, dimensions, make_two_grid_toy, two_grid_weights):
    """One build and run per choice, and the build that must raise;
    every collective lives here."""
    comm = MPI.COMM_WORLD
    toy = make_two_grid_toy(dimensions)
    data_dir = tmp_dir / "output_dtype"
    input_file = data_dir / "hru_input.nc"
    if comm.rank == 0:
        data_dir.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            data_vars=dict(
                forcing_up=toy["forcing_up"],
                param_up_0=toy["up_params"]["param_up_0"],
                param_up_1=toy["up_params"]["param_up_1"],
                param_shared_name=toy["up_params"]["param_shared_name"],
            ),
        ).to_netcdf(input_file)
    comm.Barrier()

    def build(run_dir: pl.Path, choice: str) -> ModelMPI:
        process_dict = {
            "upper": {
                "class": Upper,
                "discretization": "hru",
                "flow": toy["up_flow_initial"],
            },
            "lower": {
                "class": Lower,
                "discretization": "segment",
                "parameters": toy["low_params"],
                "forcing_low": toy["forcing_low"],
                "storage": toy["low_storage_initial"],
            },
        }
        maps = {
            "hru_to_seg": MapMPI(
                weights=two_grid_weights,
                grid={"hru": "segment"},
                variable={"flow": "flow"},
            )
        }
        control: dict[str, Any] = {
            "input_file": input_file,
            "mpi_grid": "hru",
            "mpi_window_steps": 7,
            "output_var_names": ["flow"],
            "output_parallel_netcdf": run_dir / NETCDF_NAME,
        }
        if choice != NOT_GIVEN:
            control["output_parallel_netcdf_dtype"] = choice
        return ModelMPI(process_dict, control, maps=maps)

    def run_dir_of(tag: str) -> pl.Path:
        run_dir = data_dir / tag
        if comm.rank == 0:
            run_dir.mkdir(parents=True)
        comm.Barrier()
        return run_dir

    results: dict[str, dict[str, Any]] = {}
    for ii, choice in enumerate(CHOICES):
        run_dir = run_dir_of(f"choice_{ii}")
        model = build(run_dir, choice)
        buffer_dtype = model._ds_mpi_stream["flow_out"].dtype
        model.run(DT)
        state = _final_state(model)
        model.finalize()
        results[choice] = {
            "file": run_dir / NETCDF_NAME,
            "buffer_dtype": buffer_dtype,
            "state": state,
        }

    other_dir = run_dir_of("other_dtype")
    message = ""
    try:
        build(other_dir, OTHER_DTYPE)
    except ValueError as err:
        message = str(err)
    comm.Barrier()
    listing = None
    if comm.rank == 0:
        listing = sorted(pp.name for pp in other_dir.iterdir())
    return {
        "results": results,
        "other_message": message,
        "other_files": comm.bcast(listing, root=0),
    }


@pytest.mark.mpi(min_size=2)
class TestOutputDtype:
    @pytest.mark.parametrize("choice", CHOICES)
    def test_buffer_has_the_dtype(self, runs, choice):
        """Every rank: the (time, hru) buffer the steps record into."""
        buffer_dtype = runs["results"][choice]["buffer_dtype"]
        assert buffer_dtype == EXPECTED_DTYPE[choice]

    @pytest.mark.parametrize("choice", CHOICES)
    def test_file_has_the_dtype_and_is_never_filled(self, runs, choice):
        if MPI.COMM_WORLD.rank != 0:
            return
        with h5py.File(runs["results"][choice]["file"], "r") as h5:
            dset = h5["flow_out"]
            assert dset.dtype == EXPECTED_DTYPE[choice]
            fill_time = dset.id.get_create_plist().get_fill_time()
            assert fill_time == h5py.h5d.FILL_TIME_NEVER

    def test_float64_is_the_default(self, runs):
        if MPI.COMM_WORLD.rank != 0:
            return
        default = xr.load_dataset(runs["results"][NOT_GIVEN]["file"])
        named = xr.load_dataset(runs["results"]["float64"]["file"])
        assert default["flow_out"].dtype == np.float64
        assert np.isfinite(default["flow_out"].values).all()
        assert (
            named["flow_out"].values.tobytes()
            == default["flow_out"].values.tobytes()
        )

    def test_float32_is_the_float64_values_rounded(self, runs):
        if MPI.COMM_WORLD.rank != 0:
            return
        wide = xr.load_dataset(runs["results"]["float64"]["file"])
        narrow = xr.load_dataset(runs["results"]["float32"]["file"])
        np.testing.assert_array_equal(
            narrow["time"].values, wide["time"].values
        )
        values = wide["flow_out"].values
        rounded = values.astype(np.float32)
        # the rounding changes some value: the two files differ
        assert (rounded.astype(np.float64) != values).any()
        assert narrow["flow_out"].dtype == np.float32
        assert narrow["flow_out"].values.tobytes() == rounded.tobytes()

    @pytest.mark.parametrize("choice", CHOICES)
    def test_final_state_does_not_depend_on_the_dtype(self, runs, choice):
        """Every variable of both grids, this rank's values."""
        state = runs["results"][choice]["state"]
        reference = runs["results"][NOT_GIVEN]["state"]
        assert state.keys() == reference.keys()
        for name, values in reference.items():
            assert values.dtype == np.float64
            np.testing.assert_array_equal(state[name], values, err_msg=name)

    def test_another_dtype_raises_and_leaves_no_file(self, runs):
        """Every rank raised (the fixture caught it on each), before
        the writer was opened."""
        assert "output_parallel_netcdf_dtype" in runs["other_message"]
        assert OTHER_DTYPE in runs["other_message"]
        assert runs["other_files"] == []
