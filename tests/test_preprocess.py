"""The pre-processing suite: execute-stamp-verify (drb legacy data).

The guarantees under test: saved artifacts are BIT-identical to the
derivation in memory (write_preprocessed_file=False), so a build that
reads the file is the same model as one that does not;
verification passes on aligned inputs and raises loudly on a drifted
input (staleness) or a tampered artifact (self-digest)."""

import warnings

import numpy as np
import pytest
import xarray as xr

from conftest import PWS_TEST_DATA
from pws_phoenix.maps import SparseWeights
from pws_phoenix.prms_translate import (
    PreprocessedNotWrittenWarning,
    assemble_from_control,
    load_parameters,
    verify_preprocessed,
    write_preprocessed,
)

DRB_DIR = PWS_TEST_DATA / "drb_2yr"
CONTROL_FILE = DRB_DIR / "nhm_stream_temp.control"

_needed = [
    CONTROL_FILE,
    DRB_DIR / "myparam.param",
    DRB_DIR / "prcp.cbh",
    DRB_DIR / "rhavg.cbh",
]
_missing = [str(ff) for ff in _needed if not ff.exists()]
pytestmark = pytest.mark.skipif(
    bool(_missing),
    reason="drb_2yr legacy files missing: " + ", ".join(_missing[:3]),
)


@pytest.fixture(scope="module")
def artifacts_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("preprocess") / "preprocessed.nc"
    return write_preprocessed(CONTROL_FILE, path)


@pytest.fixture(scope="module")
def in_memory_kit(tmp_path_factory):
    """The kit whose derived pieces are derived in memory, no file
    read or written (its warning is the rule's, tested in
    test_preprocessed_rule.py)."""
    path = tmp_path_factory.mktemp("in_memory") / "not_written.nc"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PreprocessedNotWrittenWarning)
        kit = assemble_from_control(
            CONTROL_FILE, preprocessed=path, write_preprocessed_file=False
        )
    assert not path.exists()
    return kit


def test_write_verify_and_bit_identity(artifacts_path, in_memory_kit):
    """Roundtrip verifies clean, and the artifacts equal the
    derivation in memory bit-for-bit."""
    artifacts = xr.load_dataset(artifacts_path)
    params = load_parameters(DRB_DIR / "myparam.param")
    verify_preprocessed(artifacts, params)  # aligned: no raise

    expected = {
        "soltab_potsw",
        "soltab_horad_potsw",
        "hru_in_to_cf",
        "segment_order",
    } | {
        # each weights matrix as its nonzero entries
        f"weights_{key}_{part}"
        for key in ("vol", "flow", "swrad", "met", "humid")
        for part in ("rows", "cols", "vals")
    }
    assert set(artifacts.data_vars) == expected
    # a stamp: the derivation + one digest per named input + own digest
    attrs = artifacts["soltab_potsw"].attrs
    assert "compute_soltabs" in attrs["derivation"]
    for nn in ("hru_slope", "hru_aspect", "hru_lat"):
        assert attrs[f"derived_from_{nn}"].startswith("sha256:")
    assert attrs["digest"].startswith("sha256:")

    # bit-identity vs the kit derived in memory
    kit = in_memory_kit
    np.testing.assert_array_equal(
        artifacts["soltab_potsw"].values,
        kit.process_dict["prms_atmosphere"]["parameters"][
            "soltab_potsw"
        ].values,
    )
    np.testing.assert_array_equal(
        SparseWeights.from_dataset(artifacts, "weights_vol").dense(),
        kit.maps["sroff_vol"].weights.dense(),
    )
    np.testing.assert_array_equal(
        SparseWeights.from_dataset(artifacts, "weights_met").dense(),
        kit.maps["seg_tave_air"].weights.dense(),
    )
    # a stamp on each of a matrix's three variables
    for part in ("rows", "cols", "vals"):
        attrs = artifacts[f"weights_vol_{part}"].attrs
        assert "volume_map_weights" in attrs["derivation"]
        assert attrs["derived_from_hru_segment"].startswith("sha256:")
        assert attrs["digest"].startswith("sha256:")


def test_assemble_with_preprocessed_is_the_same_model(
    artifacts_path, in_memory_kit
):
    """A preprocessed assembly supplies bit-identical pieces -- same
    arrays, same model."""
    pre = assemble_from_control(CONTROL_FILE, preprocessed=artifacts_path)
    plain = in_memory_kit
    for slot in ("prms_atmosphere", "prms_snow", "prms_runoff"):
        pre_ds = pre.process_dict[slot]["parameters"]
        plain_ds = plain.process_dict[slot]["parameters"]
        assert set(pre_ds.data_vars) == set(plain_ds.data_vars)
        for name in pre_ds.data_vars:
            np.testing.assert_array_equal(
                pre_ds[name].values, plain_ds[name].values
            )
    for name in pre.maps:
        np.testing.assert_array_equal(
            pre.maps[name].weights.dense(), plain.maps[name].weights.dense()
        )
    pre_dis = pre.discretizations["nsegment"].parameters
    plain_dis = plain.discretizations["nsegment"].parameters
    assert pre_dis is not None and plain_dis is not None
    np.testing.assert_array_equal(
        pre_dis["segment_order"].values,
        plain_dis["segment_order"].values,
    )


def test_stale_input_raises(artifacts_path):
    """A drifted derivation input (calibration, ensembles over static
    parameters) flags every artifact derived from it."""
    artifacts = xr.load_dataset(artifacts_path)
    params = load_parameters(DRB_DIR / "myparam.param")
    perturbed = params.copy()
    perturbed["hru_slope"] = perturbed["hru_slope"] * 1.0001
    with pytest.raises(ValueError, match="STALE.*hru_slope"):
        verify_preprocessed(artifacts, perturbed)


def test_tampered_artifact_raises(artifacts_path):
    artifacts = xr.load_dataset(artifacts_path)
    params = load_parameters(DRB_DIR / "myparam.param")
    artifacts["hru_in_to_cf"].values[0] += 1.0
    with pytest.raises(ValueError, match="own digest"):
        verify_preprocessed(artifacts, params)
