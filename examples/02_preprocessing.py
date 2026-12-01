# %% [markdown]
# # Pre-processing: derive once, stamp, verify
#
# **To open this file as a notebook** in JupyterLab: right-click it
# in the file browser and choose **Open With -> Notebook** (requires
# the `jupytext` extension in the JupyterLab environment). It also
# runs top-to-bottom as a plain Python script.
#
# The input contract (see `00_input_contract.py`) marks some
# requirements as DERIVABLE: the solar tables, the segment routing
# order, a units-conversion field, and the map-weights matrices are
# all required by the model but generatable from other supplied
# quantities. They are always read from a PREPROCESSED FILE: every
# build is given its path (`preprocessed=`). When the file does not
# exist, the build derives the arrays once and writes it; every later
# build reads it. On a large domain the derivation is the expensive
# part of a build (on the 114,958-HRU NHM, 7.7 GB per MPI rank when
# each rank derived them), so it is done once, not once per run.
#
# The danger of a saved file is STALENESS: reusing it after the
# inputs it was derived from have changed. We'll see how the saved
# artifacts carry provenance stamps that make staleness impossible to
# miss.
#
# ## Prerequisites
#
# The `pwpx` environment and the drb_2yr test domain's legacy PRMS
# files (as in `01_prms_legacy_translation.py`).

# %%
import pathlib as pl

import numpy as np
import xarray as xr

# as a script __file__ locates us; in a Jupyter kernel the cwd is the
# notebook's directory (JupyterLab default). The package itself is
# installed (`pip install -e .`); this only finds the data.
try:
    _here = pl.Path(__file__).parent
except NameError:
    _here = pl.Path.cwd()
_repo = _here.parent
assert (_repo / "pyproject.toml").exists(), (
    f"expected to run from pws_phoenix/examples, not {_here}"
)

from pws_phoenix.prms_translate import write_preprocessed

MPIX_ROOT = _repo.parent
DOMAIN_DIR = MPIX_ROOT / "pywatershed" / "test_data" / "drb_2yr"
CONTROL_FILE = DOMAIN_DIR / "nhm_stream_temp.control"

# %% [markdown]
# ## 1. Derive and save
#
# One call executes every derivation the configuration needs and
# writes the artifacts to a single NetCDF in this notebook's data
# directory.

# %%
data_dir = _here / "02_preprocessing"
data_dir.mkdir(exist_ok=True)
artifacts_path = write_preprocessed(CONTROL_FILE, data_dir / "preprocessed.nc")
artifacts = xr.load_dataset(artifacts_path)
print("artifacts:", ", ".join(str(nn) for nn in artifacts.data_vars))

# %% [markdown]
# ## 2. The provenance stamps
#
# Each artifact records HOW it was made (the derivation, straight
# from the contract) and fingerprints of WHAT it was made from -- a
# sha256 digest of each named input, plus its own digest. Let's look
# at one.

# %%
for key, val in artifacts["soltab_potsw"].attrs.items():
    print(f"{key}: {val[:64]}{'...' if len(val) > 64 else ''}")

# %% [markdown]
# ## 3. Use the artifacts
#
# Passing the file as `preprocessed=` to the assembler (or the
# one-liner) uses the saved artifacts -- AFTER verifying every stamp
# against the parameters of THIS run. Because digests match only
# bit-identical arrays, what we get is provably the same model.
#
# To check that, we build a second kit that derives the arrays in
# memory and writes nothing: `write_preprocessed_file=False`, given a
# path that does not exist. It warns, loudly, because every build
# made that way pays for the derivation again.

# %%
import warnings

from pws_phoenix.prms_translate import assemble_from_control

kit_pre = assemble_from_control(CONTROL_FILE, preprocessed=artifacts_path)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    kit_chain = assemble_from_control(
        CONTROL_FILE,
        preprocessed=data_dir / "not_written.nc",
        write_preprocessed_file=False,
    )
print(f"{caught[0].category.__name__}: {str(caught[0].message)[:100]}...")
np.testing.assert_array_equal(
    kit_pre.process_dict["prms_atmosphere"]["parameters"][
        "soltab_potsw"
    ].values,
    kit_chain.process_dict["prms_atmosphere"]["parameters"][
        "soltab_potsw"
    ].values,
)
np.testing.assert_array_equal(
    kit_pre.maps["seg_tave_air"].weights.dense(),
    kit_chain.maps["seg_tave_air"].weights.dense(),
)
print("the kit from the file and the kit derived in memory are bit-identical")

# %%
model = kit_pre.model()
model.run(np.float64(60.0 * 60.0 * 24.0), np.int32(3))
seg_tave = model.model_dict["prms_stream_temp"]["seg_tave_water"]
finite = np.isfinite(seg_tave.values)
print(
    f"3-day run from preprocessed artifacts: seg_tave_water finite "
    f"on {finite.sum()} of {finite.size} segments"
)

# %% [markdown]
# ## 4. Staleness is loud
#
# Now the point of the stamps. Suppose a calibration (or an ensemble
# member) changes `hru_slope` after the artifacts were saved -- the
# solar tables on disk no longer belong to the model being built.
# Let's simulate exactly that and verify against the perturbed
# parameters.

# %%
from pws_phoenix.prms_translate import load_parameters, verify_preprocessed

params = load_parameters(DOMAIN_DIR / "myparam.param")
perturbed = params.copy()
perturbed["hru_slope"] = perturbed["hru_slope"] * 1.0001
try:
    verify_preprocessed(artifacts, perturbed)
except ValueError as err:
    print(f"ValueError: {err}")

# %% [markdown]
# No silent wrong answers: the error names the stale artifact and the
# drifted input, and says what to do. A build given that file raises
# the same way. For calibration and ensembles that change a
# derivation input (`hru_slope`, `hru_aspect`, `hru_lat`, `hru_area`,
# `hru_segment`, `tosegment`, `seg_close`), give each parameter set
# its own `preprocessed=` path, or pass
# `write_preprocessed_file=False` to derive in memory every build.
#
# ## Where to go next
#
# - `00_input_contract.py` shows WHERE the derivations come from: the
#   contract's derivable parameters and map weights each state theirs.
# - `01_prms_legacy_translation.py` builds and runs the model the
#   same way, the preprocessed file written by its first build.
