"""control["discretization_ids"] = {grid: xr.DataArray}: the checks
of the serial Model's build (Model._set_discretization_ids,
Model._raise_if_bad_ids_length), on the Upper/Lower toy model, whose
one grid is "space".

Each bad value raises its own error; good ids are held by reference
and written to the zarr store as a coordinate on the grid's dim: read
back by xr.open_zarr they ARE a coordinate (not a data variable), so
a variable is selected by id after swap_dims. A model of two grids
writes both grids' ids to its one store.
"""

from typing import Any

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import N_HRU, N_SEG
from pws_phoenix.maps import Map
from pws_phoenix.model import Model
from pws_phoenix.processes_concrete import Lower, Upper

PARAM_NAMES = ["param_up_0", "param_up_1", "param_low_0", "param_shared_name"]
GRID = "space"


def _process_dict(toy_ds: xr.Dataset) -> dict[str, dict[str, Any]]:
    return {
        "upper": {
            "class": Upper,
            "forcing_up": toy_ds["forcing_up"],
            "flow": toy_ds["flow_initial"],
            "parameters": toy_ds[PARAM_NAMES],
        },
        "lower": {
            "class": Lower,
            "forcing_low": toy_ds["forcing_low"],
            "storage": toy_ds["storage_initial"],
            "parameters": toy_ds[PARAM_NAMES],
        },
    }


def _ids(
    n_ids: int,
    *,
    name: str | None = "element_id",
    dim: str = GRID,
    dtype: Any = np.int64,
) -> xr.DataArray:
    return xr.DataArray(
        np.arange(1000, 1000 + n_ids).astype(dtype), dims=[dim], name=name
    )


def _repeated(n_ids: int) -> xr.DataArray:
    ids = _ids(n_ids)
    ids.values[1] = ids.values[0]
    return ids


# label -> (the control value for a grid of n elements, error, message)
BAD_IDS: dict[str, tuple[Any, type[Exception], str]] = {
    "not_a_dict": (lambda nn: _ids(nn), TypeError, "must be a dict"),
    "unknown_grid": (
        lambda nn: {"segment": _ids(nn, dim="segment")},
        ValueError,
        "match no process's home grid",
    ),
    "numpy_array": (
        lambda nn: {GRID: np.arange(nn)},
        TypeError,
        "must be an xr.DataArray",
    ),
    "another_dim": (
        lambda nn: {GRID: _ids(nn, dim="hru")},
        ValueError,
        "must be on",
    ),
    "float_ids": (
        lambda nn: {GRID: _ids(nn, dtype=np.float64)},
        TypeError,
        "must be integer",
    ),
    "no_name": (
        lambda nn: {GRID: _ids(nn, name=None)},
        ValueError,
        "needs a name",
    ),
    "named_as_the_grid": (
        lambda nn: {GRID: _ids(nn, name=GRID)},
        ValueError,
        "needs a name",
    ),
    "named_time": (
        lambda nn: {GRID: _ids(nn, name="time")},
        ValueError,
        "needs a name",
    ),
    "named_as_a_process_field": (
        lambda nn: {GRID: _ids(nn, name="flow")},
        ValueError,
        "needs a name",
    ),
    "repeated_id": (
        lambda nn: {GRID: _repeated(nn)},
        ValueError,
        "repeats an id",
    ),
    "one_too_few": (
        lambda nn: {GRID: _ids(nn - 1)},
        ValueError,
        "ids; the grid has",
    ),
}


@pytest.mark.parametrize("label", list(BAD_IDS))
def test_bad_ids_raise(label, dimensions, make_toy_input):
    make_value, error, message = BAD_IDS[label]
    n_space = dimensions["n_space"]
    control = {"discretization_ids": make_value(n_space)}
    with pytest.raises(error, match=message) as raised:
        Model(_process_dict(make_toy_input(dimensions)), control)
    assert "control['discretization_ids']" in str(raised.value)
    if label == "one_too_few":
        assert f"has {n_space - 1} ids; the grid has {n_space} elements" in (
            str(raised.value)
        )


@pytest.mark.parametrize("dtype", [np.int64, np.int32])
def test_good_ids_are_held_by_reference(dtype, dimensions, make_toy_input):
    ids = _ids(dimensions["n_space"], dtype=dtype)
    values = ids.values
    with Model(
        _process_dict(make_toy_input(dimensions)),
        {"discretization_ids": {GRID: ids}},
    ) as model:
        assert list(model._discretization_ids) == [GRID]
        assert model._discretization_ids[GRID] is ids
        # the caller's array, not a copy
        assert model._discretization_ids[GRID].values is values
        assert values.dtype == dtype


@pytest.mark.parametrize("control", [{}, {"discretization_ids": None}])
def test_without_ids_the_model_holds_none(control, dimensions, make_toy_input):
    with Model(_process_dict(make_toy_input(dimensions)), control) as model:
        assert model._discretization_ids == {}


def _run_with_output(toy_ds, control, store, n_time) -> xr.Dataset:
    control = control | {
        "output_var_names": ["flow", "storage"],
        "output_serial_zarr": store,
        "time_chunk_size": 61,
    }
    with Model(_process_dict(toy_ds), control) as model:
        model.run(np.float64(1.0), np.int32(n_time))
    return xr.open_zarr(store, consolidated=False)


def test_store_holds_the_ids_as_a_coordinate(
    dimensions, make_toy_input, tmp_path
):
    n_space, n_time = dimensions["n_space"], dimensions["n_time"]
    ids = _ids(n_space)
    ids.attrs["long_name"] = "the id of the element"
    ds_out = _run_with_output(
        make_toy_input(dimensions),
        {"discretization_ids": {GRID: ids}},
        tmp_path / "out.zarr",
        n_time,
    )
    # a coordinate of the store and of each variable, not a data variable
    assert "element_id" in ds_out.coords
    assert sorted(map(str, ds_out.data_vars)) == ["flow", "storage"]
    for name in ("flow", "storage"):
        assert "element_id" in ds_out[name].coords
    assert ds_out["element_id"].dims == (GRID,)
    assert ds_out["element_id"].dtype == np.int64
    assert ds_out["element_id"].attrs["long_name"] == "the id of the element"
    np.testing.assert_array_equal(ds_out["element_id"].values, ids.values)
    # by id: the column of that element
    by_id = ds_out.swap_dims({GRID: "element_id"})
    position = 3
    np.testing.assert_array_equal(
        by_id["flow"].sel(element_id=int(ids.values[position])).values,
        ds_out["flow"].values[:, position],
    )
    assert ds_out["flow"].shape == (n_time, n_space)
    # CF: each written variable names the ids itself, in the store
    group = zarr.open_group(tmp_path / "out.zarr", mode="r")
    for name in ("flow", "storage"):
        assert group[name].attrs["coordinates"] == "element_id"


def test_store_without_ids_holds_no_id_variable(
    dimensions, make_toy_input, tmp_path
):
    ds_out = _run_with_output(
        make_toy_input(dimensions),
        {},
        tmp_path / "out.zarr",
        dimensions["n_time"],
    )
    assert sorted(map(str, ds_out.data_vars)) == ["flow", "storage"]
    assert sorted(str(nn) for nn in ds_out.coords) == [GRID, "time"]
    group = zarr.open_group(tmp_path / "out.zarr", mode="r")
    for name in ("flow", "storage"):
        assert "coordinates" not in group[name].attrs


def test_dim_coordinate_is_the_positions_whatever_the_inputs_carry(
    dimensions, make_toy_input, tmp_path
):
    """Inputs that carry labels on the grid dim: the store's dim
    coordinate is the positions all the same. Labels reach a store
    only as control["discretization_ids"]."""
    toy_ds = make_toy_input(dimensions)
    n_grid = toy_ds.sizes[GRID]
    labels = 500 + 3 * np.arange(n_grid)
    toy_ds = toy_ds.assign_coords({GRID: labels})
    assert toy_ds["forcing_up"].coords[GRID].values[0] == 500
    ds_out = _run_with_output(
        toy_ds,
        {
            "discretization_ids": {
                GRID: xr.DataArray(labels, dims=[GRID], name="label")
            }
        },
        tmp_path / "out.zarr",
        dimensions["n_time"],
    )
    np.testing.assert_array_equal(ds_out[GRID].values, np.arange(n_grid))
    np.testing.assert_array_equal(ds_out["label"].values, labels)


def _two_grid_model(toy, weights, control) -> Model:
    process_dict = {
        "upper": {
            "class": Upper,
            "discretization": "hru",
            "parameters": toy["up_params"],
            "forcing_up": toy["forcing_up"],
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
        "hru_to_seg": Map(
            weights=weights,
            grid={"hru": "segment"},
            variable={"flow": "flow"},
        )
    }
    return Model(process_dict, control, maps=maps)


def test_two_grids_ids_in_one_store(
    dimensions, make_two_grid_toy, two_grid_weights, tmp_path
):
    store = tmp_path / "out.zarr"
    ids = {
        "hru": _ids(N_HRU, name="hru_id", dim="hru"),
        "segment": _ids(N_SEG, name="segment_id", dim="segment"),
    }
    control = {
        "discretization_ids": ids,
        "output_var_names": ["flow", "storage"],
        "output_serial_zarr": store,
        "time_chunk_size": 61,
    }
    with _two_grid_model(
        make_two_grid_toy(dimensions), two_grid_weights, control
    ) as model:
        model.run(np.float64(1.0), np.int32(dimensions["n_time"]))
    ds_out = xr.open_zarr(store, consolidated=False)
    # flow is on hru, storage on segment: each has its grid's ids alone
    assert ds_out["flow"].dims == ("time", "hru")
    assert ds_out["storage"].dims == ("time", "segment")
    for name, grid in (("flow", "hru"), ("storage", "segment")):
        id_name = f"{grid}_id"
        assert id_name in ds_out[name].coords
        assert ds_out[id_name].dims == (grid,)
        np.testing.assert_array_equal(ds_out[id_name].values, ids[grid].values)
    assert "segment_id" not in ds_out["flow"].coords
    assert "hru_id" not in ds_out["storage"].coords
    # a grid whose variables carry no coordinate gets its positions
    np.testing.assert_array_equal(ds_out["segment"].values, np.arange(N_SEG))
    assert sorted(map(str, ds_out.data_vars)) == ["flow", "storage"]


def test_two_grids_ids_of_one_name_raise(
    dimensions, make_two_grid_toy, two_grid_weights
):
    ids = {
        "hru": _ids(N_HRU, name="element_id", dim="hru"),
        "segment": _ids(N_SEG, name="element_id", dim="segment"),
    }
    with pytest.raises(ValueError, match="another grid's ids"):
        _two_grid_model(
            make_two_grid_toy(dimensions),
            two_grid_weights,
            {"discretization_ids": ids},
        )
