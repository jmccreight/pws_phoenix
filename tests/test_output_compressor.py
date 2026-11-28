"""control["output_serial_zarr_compressor"]: "lz4" (the default),
"zstd" or None for the zarr store data_io.Output writes.

The toy model is run once per choice. Each store must hold the codec
asked for, and every choice must read back the same float64 values
bit for bit (each is lossless). An unknown name raises at the build.
"""

import numpy as np
import pytest
import xarray as xr
import zarr
import zarr.codecs
from pws_phoenix.model import Model
from pws_phoenix.processes_concrete import Lower, Upper

PARAM_NAMES = ["param_up_0", "param_up_1", "param_low_0", "param_shared_name"]
TIME_CHUNK_SIZE = 61  # full chunks and a partial tail
NOT_GIVEN = "the key is absent"
CHOICES = (NOT_GIVEN, "lz4", "zstd", None)


def _process_dict(toy_ds):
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


def _control(store, choice):
    control = {
        "output_var_names": ["flow", "storage"],
        "output_serial_zarr": store,
        "time_chunk_size": TIME_CHUNK_SIZE,
    }
    if choice != NOT_GIVEN:
        control["output_serial_zarr_compressor"] = choice
    return control


@pytest.fixture(scope="module")
def stores(dimensions, make_toy_input, tmp_path_factory):
    """One run of the toy model per choice: {choice: store path}."""
    n_time = dimensions["n_time"]
    assert n_time % TIME_CHUNK_SIZE > 0, "needs a partial trailing chunk"
    out_dir = tmp_path_factory.mktemp("output_compressor")
    paths = {}
    for ii, choice in enumerate(CHOICES):
        paths[choice] = out_dir / f"choice_{ii}.zarr"
        process_dict = _process_dict(make_toy_input(dimensions))
        with Model(process_dict, _control(paths[choice], choice)) as model:
            model.run(np.float64(1.0), np.int32(n_time))
    return paths


@pytest.mark.parametrize("choice", CHOICES)
def test_store_holds_the_codec_asked_for(stores, choice):
    group = zarr.open_group(stores[choice], mode="r")
    for name in ("flow", "storage"):
        array = group[name]
        assert isinstance(array, zarr.Array)
        compressors = array.compressors
        if choice is None:
            assert compressors == ()
        elif choice == "zstd":
            assert [type(cc) for cc in compressors] == [zarr.codecs.ZstdCodec]
        else:  # "lz4", and the default
            (codec,) = compressors
            assert isinstance(codec, zarr.codecs.BloscCodec)
            assert str(codec.cname) == "lz4"
            assert str(codec.shuffle) == "shuffle"
            assert codec.typesize == 8


@pytest.mark.parametrize("choice", CHOICES)
def test_every_choice_reads_back_the_same_values(stores, choice):
    with xr.open_zarr(stores[choice], consolidated=False) as ds:
        got = ds.load()
    with xr.open_zarr(stores[None], consolidated=False) as ds:
        uncompressed = ds.load()
    for name in ("flow", "storage"):
        assert got[name].dtype == np.float64
        assert np.isfinite(got[name].values).all()
        assert got[name].values.tobytes() == (
            uncompressed[name].values.tobytes()
        )


def test_unknown_compressor_raises(dimensions, make_toy_input, tmp_path):
    process_dict = _process_dict(make_toy_input(dimensions))
    store = tmp_path / "out.zarr"
    with pytest.raises(ValueError, match="output_serial_zarr_compressor"):
        Model(process_dict, _control(store, "gzip"))
    assert not store.exists()
