"""control["discretization_ids"] under ModelMPI: the checks of the
build raise on every rank, and good ids build and run.

The two-grid toy: Upper on the distributed "hru" grid, Lower on the
serial "segment" grid, coupled by a MapMPI. Five builds, in this
order, on ONE pair of output paths:

- one id too few on the distributed grid: raised before the split,
  when only the input file is open (no NetCDF file exists yet);
- one id too many on the serial grid: raised after the NetCDF writer
  is open;
- a repeated id: raised before anything is opened;
- ids named as a variable the input file already holds (a second
  input file, the first plus that variable): raised before the split;
- good ids on both grids: built, run and finalized. Its NetCDF file
  is the one the second build left, written again whole: it holds
  the hru grid's ids as a coordinate, and no coordinate but `time`,
  `hru` and the ids. Rank 0's zarr store of the segment grid holds
  that grid's ids as a coordinate, and not the hru grid's.

Each rank records its own error, so a test that passes on every rank
shows that every rank raised.

All collective MPI ops live in the module-scoped fixture; tests are
pure asserts.

Run with:
    mpirun -n 4 pytest --with-mpi tests/test_discretization_ids_mpi.py -v
"""

import pathlib as pl
import shutil
import tempfile
from typing import Any

import numpy as np
import pytest
import xarray as xr
from mpi4py import MPI

from conftest import N_HRU, N_SEG, write_two_grid_mpi_files
from pws_phoenix.maps import MapMPI
from pws_phoenix.model import ModelMPI
from pws_phoenix.processes_concrete import Lower, Upper


def _ids(n_ids: int, grid: str) -> xr.DataArray:
    return xr.DataArray(
        np.arange(101, 101 + n_ids, dtype=np.int64),
        dims=[grid],
        name=f"{grid}_id",
    )


@pytest.fixture(scope="module")
def builds(dimensions, make_two_grid_toy, two_grid_weights):
    """The five builds; every collective lives here."""
    comm = MPI.COMM_WORLD
    tmp = tempfile.mkdtemp() if comm.rank == 0 else None
    tmp = comm.bcast(tmp, root=0)
    assert tmp is not None
    data_dir = pl.Path(tmp) / "data"
    # deterministic toy: every rank builds the same segment data
    toy = make_two_grid_toy(dimensions)
    if comm.rank == 0:
        write_two_grid_mpi_files(data_dir, toy, two_grid_weights)
        # the same file plus a variable no process declares
        with xr.load_dataset(data_dir / "hru_input.nc") as ds_in:
            ds_in.assign(
                already_there=("hru", np.zeros(N_HRU, dtype=np.int64))
            ).to_netcdf(data_dir / "hru_input_more.nc")
    comm.Barrier()
    netcdf_file = data_dir / "hru_output.nc"
    zarr_store = data_dir / "segment_output.zarr"
    control = {
        "input_file": data_dir / "hru_input.nc",
        "output_var_names": ["flow", "storage"],
        "output_parallel_netcdf": netcdf_file,
        "output_serial_zarr": zarr_store,
        "time_chunk_size": 10,
        "mpi_grid": "hru",
    }

    def build(
        ids: dict[str, xr.DataArray], input_file: str = "hru_input.nc"
    ) -> ModelMPI:
        # new each time: a MapMPI is bound to its model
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
        return ModelMPI(
            process_dict,
            control
            | {
                "discretization_ids": ids,
                "input_file": data_dir / input_file,
            },
            maps=maps,
        )

    def error_of(
        ids: dict[str, xr.DataArray], input_file: str = "hru_input.nc"
    ) -> str:
        """This rank's error, "" when the build raised none (the
        model is then finalized, on every rank alike)."""
        try:
            model = build(ids, input_file)
        except (ValueError, TypeError) as err:
            return f"{type(err).__name__}: {err}"
        model.finalize()
        return ""

    result: dict[str, Any] = {
        "netcdf_file": netcdf_file,
        "zarr_store": zarr_store,
    }

    result["short_hru_error"] = error_of({"hru": _ids(N_HRU - 1, "hru")})
    result["netcdf_after_short_hru"] = netcdf_file.exists()

    result["long_segment_error"] = error_of(
        {"segment": _ids(N_SEG + 1, "segment")}
    )

    repeated = _ids(N_HRU, "hru")
    repeated.values[1] = repeated.values[0]
    result["repeated_error"] = error_of({"hru": repeated})

    result["name_in_file_error"] = error_of(
        {"hru": _ids(N_HRU, "hru").rename("already_there")},
        input_file="hru_input_more.nc",
    )

    good = {"hru": _ids(N_HRU, "hru"), "segment": _ids(N_SEG, "segment")}
    model = build(good)
    result["held_by_reference"] = all(
        model._discretization_ids[gg] is good[gg] for gg in good
    )
    result["grids_with_ids"] = sorted(model._discretization_ids)
    result["hru_ids"] = good["hru"].values
    result["segment_ids"] = good["segment"].values
    model.run(np.float64(1.0))
    model.finalize()
    comm.Barrier()  # the output file is complete before any read

    yield result
    if comm.rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.mpi(min_size=2)
class TestDiscretizationIdsMPI:
    def test_short_ids_on_the_distributed_grid_raise(self, builds):
        error = builds["short_hru_error"]
        assert error.startswith("ValueError: control['discretization_ids']")
        assert f"has {N_HRU - 1} ids; the grid has {N_HRU} elements" in error
        # raised before the writer was opened
        assert not builds["netcdf_after_short_hru"]

    def test_long_ids_on_the_serial_grid_raise(self, builds):
        error = builds["long_segment_error"]
        assert error.startswith("ValueError: control['discretization_ids']")
        assert f"has {N_SEG + 1} ids; the grid has {N_SEG} elements" in error

    def test_repeated_id_raises(self, builds):
        error = builds["repeated_error"]
        assert error.startswith("ValueError: control['discretization_ids']")
        assert "repeats an id" in error

    def test_good_ids_build_and_run(self, builds, dimensions):
        assert builds["grids_with_ids"] == ["hru", "segment"]
        assert builds["held_by_reference"]
        if MPI.COMM_WORLD.rank != 0:
            return
        # the file the second build created, written again whole
        with xr.load_dataset(builds["netcdf_file"]) as ds_out:
            assert ds_out["flow_out"].shape == (dimensions["n_time"], N_HRU)
            assert np.isfinite(ds_out["flow_out"].values).all()

    def test_id_named_as_a_variable_of_the_input_file_raises(self, builds):
        error = builds["name_in_file_error"]
        assert error.startswith("ValueError: control['discretization_ids']")
        assert "the input file already holds a variable of that name" in error

    def test_hru_netcdf_holds_the_hru_ids(self, builds):
        if MPI.COMM_WORLD.rank != 0:
            return
        with xr.load_dataset(builds["netcdf_file"]) as ds_out:
            assert sorted(map(str, ds_out.data_vars)) == ["flow_out"]
            assert sorted(map(str, ds_out.coords)) == ["hru", "hru_id", "time"]
            assert ds_out["hru_id"].dims == ("hru",)
            assert ds_out["hru_id"].dtype == np.int64
            np.testing.assert_array_equal(
                ds_out["hru_id"].values, builds["hru_ids"]
            )
            assert "hru_id" in ds_out["flow_out"].coords
            # the dim coordinate: the positions
            np.testing.assert_array_equal(
                ds_out["hru"].values, np.arange(N_HRU)
            )
            # a value is found by its id
            by_id = ds_out["flow_out"].swap_dims(hru="hru_id")
            np.testing.assert_array_equal(
                by_id.sel(hru_id=builds["hru_ids"][3]).values,
                ds_out["flow_out"].values[:, 3],
            )
            # the segment grid's ids belong to the zarr store
            assert "segment_id" not in ds_out.variables

    def test_segment_store_holds_the_segment_ids(self, builds):
        if MPI.COMM_WORLD.rank != 0:
            return
        ds_out = xr.open_zarr(builds["zarr_store"], consolidated=False)
        assert sorted(ds_out.data_vars) == ["storage"]
        assert "segment_id" in ds_out["storage"].coords
        assert ds_out["segment_id"].dims == ("segment",)
        np.testing.assert_array_equal(
            ds_out["segment_id"].values, builds["segment_ids"]
        )
        # the dim coordinate: the positions
        np.testing.assert_array_equal(
            ds_out["segment"].values, np.arange(N_SEG)
        )
        # the hru grid's ids belong to the NetCDF file
        assert "hru_id" not in ds_out.variables
