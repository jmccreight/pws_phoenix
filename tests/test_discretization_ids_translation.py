"""control["discretization_ids"] filled by the translation, on
drb_2yr's nhm.control (765 hrus): the kit's control holds the
parameter file's nhm_id for the nhru grid and nhm_seg for the
nsegment grid.

- From a control file and from a domain translated ahead of time.
- Only the grids that are built: `processes=` on nhru alone gives no
  segment ids.
- The caller's own key is used as given: an empty dict means none.
- A block of hrus holds the block's ids, a cut domain the cut's.

Kits only: the ids in each output store are tested with the stores
(tests/test_discretization_ids.py, tests/test_discretization_ids_mpi.py).
The flow graph's kit: tests/test_prms_translate_flow_graph.py.
"""

import numpy as np
import pytest
import xarray as xr
import yaml

from conftest import PWS_TEST_DATA
from pws_phoenix.prms_translate import (
    assemble_from_control,
    assemble_from_translation,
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
