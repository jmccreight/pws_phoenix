"""The preprocessed-file rule (JLM, Nov 30, 2026;
prms_translate/preprocess.py resolve_preprocessed): the derived
parameters and map weights of an assembly always come from a
preprocessed file. A missing file is derived and written where the
build may write; ``write_preprocessed_file=False`` derives in memory
with a PreprocessedNotWrittenWarning; a yaml without a file raises.

drb_2yr's nhm.control, legacy and translated. The MPI half (rank 0
writes) is tests/test_preprocessed_rule_mpi.py."""

import contextlib
import shutil
import warnings

import numpy as np
import pytest
import xarray as xr
import yaml

from conftest import PWS_TEST_DATA
from pws_phoenix.prms_translate import (
    PreprocessedNotWrittenWarning,
    assemble_from_control,
    assemble_from_translation,
    verify_translation,
    write_preprocessed,
)
from pws_phoenix.prms_translate.parameters import SLOT_GRIDS
from pws_phoenix.prms_translate.translate_domain import translate_domain

DRB_DIR = PWS_TEST_DATA / "drb_2yr"
NHM = DRB_DIR / "nhm.control"
HRU_SLOTS = [slot for slot, grid in SLOT_GRIDS.items() if grid == "nhru"]
BLOCK = (200, 400)
# the soltabs as a kit holds them, for the comparisons
SOLTAB = ("prms_atmosphere", "soltab_potsw")

_needed = [NHM, DRB_DIR / "myparam.param", DRB_DIR / "prcp.cbh"]
_missing = [str(ff) for ff in _needed if not ff.exists()]
pytestmark = pytest.mark.skipif(
    bool(_missing),
    reason="drb_2yr legacy files missing: " + ", ".join(_missing[:3]),
)


def _soltab(kit) -> np.ndarray:
    slot, name = SOLTAB
    return kit.process_dict[slot]["parameters"][name].values


@contextlib.contextmanager
def _no_warning():
    """A context in which a PreprocessedNotWrittenWarning raises."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", PreprocessedNotWrittenWarning)
        yield


@pytest.fixture(scope="module")
def reference_file(tmp_path_factory):
    """The preprocessed file of nhm.control, written by
    write_preprocessed."""
    path = tmp_path_factory.mktemp("reference") / "preprocessed.nc"
    return write_preprocessed(NHM, path)


@pytest.fixture(scope="module")
def translation_yaml(tmp_path_factory):
    return translate_domain(NHM, tmp_path_factory.mktemp("domain"))


@pytest.fixture
def moved_yaml(translation_yaml, tmp_path):
    """A copy of the translated domain that a test may edit."""
    moved = tmp_path / "moved"
    shutil.copytree(translation_yaml.parent, moved)
    return moved / translation_yaml.name


def _edit_yaml(yaml_path, **entries) -> None:
    with open(yaml_path) as ff:
        info = yaml.safe_load(ff)
    with open(yaml_path, "w") as ff:
        yaml.safe_dump(info | entries, ff, sort_keys=False)


def _preprocessed_of(yaml_path):
    with open(yaml_path) as ff:
        return yaml_path.parent / yaml.safe_load(ff)["preprocessed_file"]


# -- a control file --


def test_preprocessed_is_required():
    with pytest.raises(TypeError, match="preprocessed"):
        assemble_from_control(NHM)  # type: ignore[call-arg]


def test_missing_file_is_written_then_read(tmp_path, reference_file):
    path = tmp_path / "preprocessed.nc"
    with _no_warning():
        kit = assemble_from_control(NHM, preprocessed=path)
    assert path.exists()
    assert not path.with_name(path.name + ".partial").exists()
    written = xr.load_dataset(path)
    reference = xr.load_dataset(reference_file)
    # the control file's parameter file, as from_control resolves it
    # (test_data links into the oracle)
    assert written.attrs["source_files"] == str(
        (DRB_DIR / "myparam.param").resolve()
    )
    for name in reference.data_vars:
        np.testing.assert_array_equal(
            written[name].values, reference[name].values
        )
    np.testing.assert_array_equal(
        _soltab(kit), reference["soltab_potsw"].values
    )
    # the next build reads it: the file is not written again
    mtime = path.stat().st_mtime_ns
    with _no_warning():
        again = assemble_from_control(NHM, preprocessed=path)
    assert path.stat().st_mtime_ns == mtime
    np.testing.assert_array_equal(_soltab(again), _soltab(kit))


def test_file_with_other_stamps_raises(tmp_path, reference_file):
    """A file whose artifact does not match its own digest raises,
    with either value of write_preprocessed_file."""
    path = tmp_path / "preprocessed.nc"
    ds = xr.load_dataset(reference_file)
    ds["soltab_potsw"].values[0, 0] += 1.0
    ds.to_netcdf(path)
    for write in (True, False):
        with pytest.raises(ValueError, match="own digest"):
            assemble_from_control(
                NHM, preprocessed=path, write_preprocessed_file=write
            )


def test_not_written_derives_in_memory_and_warns(tmp_path, reference_file):
    path = tmp_path / "preprocessed.nc"
    with pytest.warns(PreprocessedNotWrittenWarning, match="AGAIN"):
        kit = assemble_from_control(
            NHM, preprocessed=path, write_preprocessed_file=False
        )
    assert not path.exists()
    np.testing.assert_array_equal(
        _soltab(kit), xr.load_dataset(reference_file)["soltab_potsw"].values
    )


def test_not_written_reads_an_existing_file(reference_file):
    with _no_warning():
        kit = assemble_from_control(
            NHM, preprocessed=reference_file, write_preprocessed_file=False
        )
    np.testing.assert_array_equal(
        _soltab(kit), xr.load_dataset(reference_file)["soltab_potsw"].values
    )


# -- a translated domain --


def test_yaml_without_a_file_raises(moved_yaml):
    _edit_yaml(moved_yaml, preprocessed_file=None)
    with open(moved_yaml) as ff:
        original = yaml.safe_load(ff)["control_file"]
    for call in (
        lambda: assemble_from_translation(moved_yaml),
        lambda: assemble_from_translation(
            moved_yaml, write_preprocessed_file=False
        ),
        lambda: assemble_from_translation(
            moved_yaml, processes=HRU_SLOTS, hru_block=BLOCK
        ),
        lambda: verify_translation(moved_yaml),
    ):
        with pytest.raises(FileNotFoundError) as caught:
            call()
        # the command names the ORIGINAL control file, not the copy
        assert "--only preprocessed" in str(caught.value)
        assert original in str(caught.value)


def test_translation_missing_file_is_written(moved_yaml, translation_yaml):
    path = _preprocessed_of(moved_yaml)
    path.unlink()
    with _no_warning():
        kit = assemble_from_translation(moved_yaml)
    assert path.exists()
    source = xr.load_dataset(_preprocessed_of(translation_yaml))
    written = xr.load_dataset(path)
    assert written.attrs["source_files"] == source.attrs["source_files"]
    for name in source.data_vars:
        np.testing.assert_array_equal(
            written[name].values, source[name].values
        )
    np.testing.assert_array_equal(_soltab(kit), source["soltab_potsw"].values)
    # translate_domain takes the file as its own: no raise, no rewrite
    with open(moved_yaml) as ff:
        original = yaml.safe_load(ff)["control_file"]
    mtime = path.stat().st_mtime_ns
    translate_domain(original, moved_yaml.parent, only=["preprocessed"])
    assert path.stat().st_mtime_ns == mtime


def test_block_does_not_write(moved_yaml, translation_yaml):
    path = _preprocessed_of(moved_yaml)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="block of hrus"):
        assemble_from_translation(
            moved_yaml, processes=HRU_SLOTS, hru_block=BLOCK
        )
    with pytest.raises(FileNotFoundError, match="does not exist"):
        verify_translation(moved_yaml)
    assert not path.exists()

    with pytest.warns(PreprocessedNotWrittenWarning, match="this block"):
        derived = assemble_from_translation(
            moved_yaml,
            processes=HRU_SLOTS,
            hru_block=BLOCK,
            write_preprocessed_file=False,
        )
    assert not path.exists()
    read = assemble_from_translation(
        translation_yaml, processes=HRU_SLOTS, hru_block=BLOCK
    )
    for slot in HRU_SLOTS:
        for name, da in read.process_dict[slot]["parameters"].items():
            np.testing.assert_array_equal(
                derived.process_dict[slot]["parameters"][name].values,
                da.values,
            )
