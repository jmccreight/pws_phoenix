"""The preprocessed-file rule under MPI (prms_translate/assemble_mpi.py
_preprocessed_before_build): a missing preprocessed file is written by
rank 0 alone while the other ranks wait, then every rank reads it;
``write_preprocessed_file=False`` makes every rank derive in memory and
rank 0 alone warn, with the cost; a yaml without a file, or a write
that fails on rank 0, raises on EVERY rank (no rank is left waiting).

drb_2yr's nhm.control. Run under mpirun (tests/run_tests.sh):

    mpirun -n 4 pytest --with-mpi tests/test_preprocessed_rule_mpi.py
"""

import pathlib as pl
import shutil
import tempfile
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import xarray as xr
import yaml
from mpi4py import MPI

from conftest import PWS_TEST_DATA
from pws_phoenix.prms_translate import (
    PreprocessedNotWrittenWarning,
    assemble_from_control,
    mpi_model_from_control,
    mpi_model_from_translation,
    write_mpi_input_file,
)
from pws_phoenix.prms_translate.translate_domain import translate_domain

DRB_DIR = PWS_TEST_DATA / "drb_2yr"
NHM = DRB_DIR / "nhm.control"
# a short run window: the builds are what is tested
CONTROL = {"start_time": "1979-01-01", "end_time": "1979-01-10"}

_needed = [NHM, DRB_DIR / "myparam.param", DRB_DIR / "prcp.cbh"]
_missing = [str(ff) for ff in _needed if not ff.exists()]
pytestmark = pytest.mark.skipif(
    bool(_missing),
    reason="drb_2yr legacy files missing: " + ", ".join(_missing[:3]),
)


def _yaml_copy(yaml_path: pl.Path, name: str, **entries) -> pl.Path:
    """A copy of the domain's yaml beside it, with entries changed
    (rank 0 only)."""
    with open(yaml_path) as ff:
        info = yaml.safe_load(ff)
    copy = yaml_path.with_name(f"{name}_translation.yaml")
    with open(copy, "w") as ff:
        yaml.safe_dump(info | entries, ff, sort_keys=False)
    return copy


def _build(call) -> tuple[bool, list[str]]:
    """Build, then finalize; whether it built and the messages of
    the PreprocessedNotWrittenWarnings it gave on this rank."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = call()
    model.finalize()
    MPI.COMM_WORLD.Barrier()
    return True, [
        str(ww.message)
        for ww in caught
        if issubclass(ww.category, PreprocessedNotWrittenWarning)
    ]


def _raised(call) -> str:
    """The type and message of what `call` raised on this rank."""
    try:
        call()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no raise"


@pytest.fixture(scope="module")
def results() -> Iterator[dict[str, Any]]:
    """Every build of the module (all collective); rank 0 prepares
    the files."""
    comm = MPI.COMM_WORLD
    tmp = tempfile.mkdtemp() if comm.rank == 0 else None
    tmp = comm.bcast(tmp, root=0)
    data_dir = pl.Path(tmp)
    domain_dir = data_dir / "domain"
    paths: dict[str, pl.Path] | None = None
    if comm.rank == 0:
        yaml_path = translate_domain(NHM, domain_dir)
        with open(yaml_path) as ff:
            preprocessed = domain_dir / yaml.safe_load(ff)["preprocessed_file"]
        # the domain's own file, kept aside for the comparison
        reference = data_dir / "reference_preprocessed.nc"
        shutil.copy(preprocessed, reference)
        paths = {
            "yaml": yaml_path,
            "preprocessed": preprocessed,
            "reference": reference,
            "not_written": _yaml_copy(
                yaml_path,
                "not_written",
                preprocessed_file="not_written_preprocessed.nc",
            ),
            "null": _yaml_copy(yaml_path, "null", preprocessed_file=None),
            # a directory that does not exist: rank 0's write fails
            "unwritable": _yaml_copy(
                yaml_path,
                "unwritable",
                preprocessed_file="no_such_directory/preprocessed.nc",
            ),
            "combined": write_mpi_input_file(
                assemble_from_control(NHM, preprocessed=reference),
                data_dir / "mpi_input.nc",
            ),
            "control_preprocessed": data_dir / "control_preprocessed.nc",
        }
        preprocessed.unlink()
    paths = comm.bcast(paths, root=0)
    assert paths is not None

    out: dict[str, Any] = {}
    # the domain's yaml, its file deleted: rank 0 writes it
    out["written"] = _build(
        lambda: mpi_model_from_translation(paths["yaml"], CONTROL)
    )
    # a file that does not exist, not to be written
    out["not_written"] = _build(
        lambda: mpi_model_from_translation(
            paths["not_written"], CONTROL, write_preprocessed_file=False
        )
    )
    # a legacy control file and a path that does not exist
    out["control"] = _build(
        lambda: mpi_model_from_control(
            NHM,
            CONTROL | {"input_file": paths["combined"]},
            preprocessed=paths["control_preprocessed"],
        )
    )
    out["null"] = _raised(lambda: mpi_model_from_translation(paths["null"]))
    out["unwritable"] = _raised(
        lambda: mpi_model_from_translation(paths["unwritable"])
    )
    comm.Barrier()

    exists = None
    if comm.rank == 0:
        exists = {
            name: paths[key].exists()
            for name, key in (
                ("written", "preprocessed"),
                ("control", "control_preprocessed"),
            )
        } | {
            "not_written": (
                domain_dir / "not_written_preprocessed.nc"
            ).exists()
        }
        same = all(
            np.array_equal(
                xr.load_dataset(paths["preprocessed"])[name].values,
                da.values,
            )
            for name, da in xr.load_dataset(paths["reference"]).items()
        )
        exists["same_as_translate_domain"] = same
    out["files"] = comm.bcast(exists, root=0)
    out["all_ranks"] = comm.allgather(
        {
            key: out[key]
            for key in (
                "written",
                "not_written",
                "control",
                "null",
                "unwritable",
            )
        }
    )
    yield out
    comm.Barrier()
    if comm.rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.mpi(min_size=2)
class TestPreprocessedRuleMPI:
    def test_rank_0_writes_the_missing_file(self, results):
        assert results["files"]["written"]
        assert results["files"]["same_as_translate_domain"]
        for rank in results["all_ranks"]:
            assert rank["written"] == (True, [])

    def test_control_file_path_written(self, results):
        assert results["files"]["control"]
        for rank in results["all_ranks"]:
            assert rank["control"] == (True, [])

    def test_not_written_warns_on_rank_0_alone(self, results):
        assert not results["files"]["not_written"]
        size = MPI.COMM_WORLD.size
        rank_0, *others = results["all_ranks"]
        built, messages = rank_0["not_written"]
        assert built and len(messages) == 1
        assert f"EVERY one of the {size} ranks" in messages[0]
        for rank in others:
            assert rank["not_written"] == (True, [])

    def test_yaml_without_a_file_raises_on_every_rank(self, results):
        for rank in results["all_ranks"]:
            assert rank["null"].startswith("FileNotFoundError")
            assert "--only preprocessed" in rank["null"]

    def test_failed_write_raises_on_every_rank(self, results):
        rank_0, *others = results["all_ranks"]
        assert rank_0["unwritable"] != "no raise"
        assert not rank_0["unwritable"].startswith("RuntimeError")
        for rank in others:
            assert rank["unwritable"].startswith(
                "RuntimeError: rank 0 could not write"
            )
