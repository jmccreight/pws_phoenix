"""control["discretization_ids"] filled by the translation, on
drb_2yr's nhm.control (765 hrus): the kit's control holds the
parameter file's nhm_id for the nhru grid and nhm_seg for the
nsegment grid.

- From a control file and from a domain translated ahead of time.
- Only the grids that are built: `processes=` on nhru alone gives no
  segment ids.
- The caller's own key is used as given: an empty dict means none.
- A block of hrus holds the block's ids, a cut domain the cut's.
- The zarr store of a run over the whole record holds them as
  coordinates: the whole domain's (both grids in one store), and a
  block's.

The stores under MPI: tests/test_mpi_model_from_translation_mpi.py.
The flow graph's kit: tests/test_prms_translate_flow_graph.py. The
checks of the ids at build: tests/test_discretization_ids.py,
tests/test_discretization_ids_mpi.py.
"""

import numpy as np
import pytest
import xarray as xr
import yaml

from conftest import PWS_TEST_DATA
from pws_phoenix.prms_translate import (
    assemble_from_control,
    assemble_from_translation,
    model_from_translation,
)
from pws_phoenix.prms_translate.cut_translation import cut_translation
from pws_phoenix.prms_translate.parameters import SLOT_GRIDS
from pws_phoenix.prms_translate.translate_domain import translate_domain

NHM = PWS_TEST_DATA / "drb_2yr" / "nhm.control"
NHRU = 765
BLOCK = (100, 140)
POSITIONS = np.unique(np.concatenate([np.arange(3, NHRU, 7), [0, 1, 764]]))
HRU_SLOTS = [slot for slot, grid in SLOT_GRIDS.items() if grid == "nhru"]
ID_NAMES = {"nhru": "nhm_id", "nsegment": "nhm_seg"}
# the control file's dates: the whole record
N_TIME = 731
DT = np.float64(86400.0)
# one output variable of each grid
HRU_NAME = "gwres_flow"
SEG_NAME = "seg_outflow"


@pytest.fixture(scope="module")
def translation_yaml(tmp_path_factory):
    """nhm.control translated once."""
    return translate_domain(NHM, tmp_path_factory.mktemp("domain"))


@pytest.fixture(scope="module")
def file_ids(translation_yaml) -> dict[str, np.ndarray]:
    """The parameter file's ids, by grid."""
    info = yaml.safe_load(translation_yaml.read_text())
    params = xr.load_dataset(translation_yaml.parent / info["parameter_file"])
    assert params.sizes["nhru"] == NHRU
    return {grid: params[name].values for grid, name in ID_NAMES.items()}


def _raise_if_not_the_ids(kit, expected: dict[str, np.ndarray]) -> None:
    ids = kit.control["discretization_ids"]
    assert sorted(ids) == sorted(expected)
    for grid, values in expected.items():
        assert ids[grid].name == ID_NAMES[grid]
        assert ids[grid].dims == (grid,)
        assert np.issubdtype(ids[grid].dtype, np.integer)
        assert np.unique(ids[grid].values).size == values.size
        np.testing.assert_array_equal(ids[grid].values, values)


def test_kit_from_translation_holds_the_ids(translation_yaml, file_ids):
    _raise_if_not_the_ids(
        assemble_from_translation(translation_yaml), file_ids
    )


def test_kit_from_control_holds_the_ids(preprocessed_for, file_ids):
    kit = assemble_from_control(NHM, preprocessed=preprocessed_for(NHM))
    _raise_if_not_the_ids(kit, file_ids)


def test_only_the_grids_that_are_built(translation_yaml, file_ids):
    kit = assemble_from_translation(translation_yaml, processes=HRU_SLOTS)
    _raise_if_not_the_ids(kit, {"nhru": file_ids["nhru"]})


def test_the_callers_key_is_used_as_given(translation_yaml):
    kit = assemble_from_translation(
        translation_yaml, control={"discretization_ids": {}}
    )
    assert kit.control["discretization_ids"] == {}
    own = {
        "nhru": xr.DataArray(
            np.arange(NHRU, dtype=np.int64), dims=["nhru"], name="my_id"
        )
    }
    kit = assemble_from_translation(
        translation_yaml, control={"discretization_ids": own}
    )
    assert kit.control["discretization_ids"] is own


def test_a_block_holds_its_own_ids(translation_yaml, file_ids):
    kit = assemble_from_translation(
        translation_yaml, processes=HRU_SLOTS, hru_block=BLOCK
    )
    _raise_if_not_the_ids(kit, {"nhru": file_ids["nhru"][slice(*BLOCK)]})


def test_a_cut_holds_its_own_ids(translation_yaml, file_ids, tmp_path):
    cut_yaml = cut_translation(
        translation_yaml, tmp_path / "domain", hru_positions=POSITIONS
    )
    kit = assemble_from_translation(cut_yaml, processes=HRU_SLOTS)
    _raise_if_not_the_ids(kit, {"nhru": file_ids["nhru"][POSITIONS]})


def test_store_of_the_whole_domain_holds_both_grids_ids(
    translation_yaml, file_ids, tmp_path
):
    store = tmp_path / "whole.zarr"
    control = {
        "output_serial_zarr": store,
        "output_var_names": [HRU_NAME, SEG_NAME],
        "time_chunk_size": 365,
    }
    with model_from_translation(translation_yaml, control=control) as model:
        assert model.ntime == N_TIME
        model.run(DT, np.int32(N_TIME))

    with xr.open_zarr(store, consolidated=False) as ds_out:
        assert sorted(map(str, ds_out.data_vars)) == sorted(
            [HRU_NAME, SEG_NAME]
        )
        assert sorted(map(str, ds_out.coords)) == [
            "nhm_id",
            "nhm_seg",
            "nhru",
            "nsegment",
            "time",
        ]
        assert ds_out.sizes["time"] == N_TIME
        for grid, name in ID_NAMES.items():
            assert ds_out[name].dims == (grid,)
            np.testing.assert_array_equal(ds_out[name].values, file_ids[grid])
            # the dim coordinate: the positions
            np.testing.assert_array_equal(
                ds_out[grid].values, np.arange(file_ids[grid].size)
            )
        # each variable has its own grid's ids, not the other's
        assert "nhm_id" in ds_out[HRU_NAME].coords
        assert "nhm_seg" not in ds_out[HRU_NAME].coords
        assert "nhm_seg" in ds_out[SEG_NAME].coords
        assert "nhm_id" not in ds_out[SEG_NAME].coords
        # a column is found by its id
        position = 321
        values = ds_out[HRU_NAME].values
        assert np.isfinite(values).all()
        by_id = ds_out[HRU_NAME].swap_dims(nhru="nhm_id")
        np.testing.assert_array_equal(
            by_id.sel(nhm_id=file_ids["nhru"][position]).values,
            values[:, position],
        )


def test_store_of_a_block_holds_the_blocks_ids(
    translation_yaml, file_ids, tmp_path
):
    store = tmp_path / "block.zarr"
    kit = assemble_from_translation(
        translation_yaml,
        control={
            "output_serial_zarr": store,
            "output_var_names": [HRU_NAME],
            "time_chunk_size": 365,
        },
        processes=HRU_SLOTS,
        hru_block=BLOCK,
    )
    with kit.model() as model:
        assert model.ntime == N_TIME
        model.run(DT, np.int32(N_TIME))

    n_block = BLOCK[1] - BLOCK[0]
    with xr.open_zarr(store, consolidated=False) as ds_out:
        assert ds_out[HRU_NAME].shape == (N_TIME, n_block)
        assert sorted(map(str, ds_out.coords)) == ["nhm_id", "nhru", "time"]
        np.testing.assert_array_equal(
            ds_out["nhm_id"].values, file_ids["nhru"][slice(*BLOCK)]
        )
        np.testing.assert_array_equal(
            ds_out["nhru"].values, np.arange(n_block)
        )
