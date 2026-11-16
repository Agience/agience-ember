"""Shared test wiring for the ember suite.

The BLAS thread pin is the first statement below this docstring, and it has to be. `ember/__init__.py`
pins OpenBLAS to one thread, but of the 23 test modules here that import numpy, 22 import it before
they import ember. OpenBLAS sizes its worker pool when the library loads, so a pin applied by the
package arrives too late to bind. `conftest.py` is imported before the test modules in its directory,
which makes this the first in-process opportunity — see the note in `ember/__init__.py` for the
measurement and for why it is `setdefault` rather than an assignment.

Fixtures shared across modules live in `_fakes.py` and `_paths.py` beside this file, rather than in a
test module that others import. `tests/` has no `__init__.py`, so it is not a package and one test
module cannot import another. The `sys.path` line below makes the helpers importable as plain siblings
(`from _fakes import _FakeStore`) under any pytest import mode, including `importlib`, where the
default directory insertion does not happen.
"""
from __future__ import annotations
import os as _nb_os
_nb_os.environ.setdefault("AGIENCE_NOT_BEFORE_NO_POLL", "1")   # no Origin poller in tests

import os as _os

_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # must precede numpy; see the docstring
del _os

import sys
from pathlib import Path
# Every temporary file or folder this run makes, by `tempfile` (`mkdtemp()` included) or by a
# subprocess (`TMPDIR`), goes in one folder of its own, removed when the run ends. A CI host keeps its
# temp directory in memory, and a folder left by every run fills it.
import atexit as _tmp_atexit  # noqa: E402 (after the BLAS pin, as the imports above)
import shutil as _tmp_shutil  # noqa: E402
import tempfile as _tmp_tempfile  # noqa: E402
_RUN_TMP = _tmp_tempfile.mkdtemp(prefix="ember-tests-")
_tmp_tempfile.tempdir = _RUN_TMP
_nb_os.environ["TMPDIR"] = _RUN_TMP
_tmp_atexit.register(_tmp_shutil.rmtree, _RUN_TMP, ignore_errors=True)

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


# ── no operator payloads ────────────────────────────────────────────────────────────────────────
#
# This suite needs none, and that is deliberate. Ember EXECUTES operators at runtime — the engine
# resolves a group through `prism.runner` and runs a sha-verified payload — but the payloads are
# chorus's, built from chorus source, and a test suite that needed them made ember's CI depend on a
# repository above it in the DAG.
#
# The 117 tests that exercised operators through the runner now live in `agience-chorus`, beside the
# operators they are about. What is left here is ember: the cache, the read path, the mesh, the
# relay, identity, the ontology coordinate. It runs with no sibling checkout and no environment
# variable — `python -m pytest -q` is the whole command.


# ── the store environment this suite runs in ────────────────────────────────────────────────────
#
# ⛔ THE LINE ABOVE WAS NOT TRUE, AND ONLY CI COULD SEE IT. "No environment variable" described the
# intent; 10 tests actually required two variables that happened to be exported in the developer's
# shell and nowhere else. Measured 2026-09-16 on a clean runner: `test_console` (6),
# `test_invoke_remote_dispatch` (1) and `test_compose_answer` (3) all failed at store construction —
# `EMBER_STORE_BACKEND=sqlite requires EMBER_NODE_ID`, and a keys directory the store refuses to
# create. Every one of them passed locally. A suite that passes only on the machine that wrote it is
# not a suite, and the claim above is the thing this fixture makes honest.
#
# ⚠ SET UNCONDITIONALLY, NOT `setdefault`. Inheriting the developer's real values is the failure
# this is about: `EMBER_STORE_KEYS_DIR` would then point at a REAL keys directory holding a real
# `content.key`, and a test that writes would write there. Deterministic values also mean a test
# asserting on the origin gets the same answer on every machine.
#
# ⚠ SESSION-SCOPED, so a per-test `monkeypatch.setenv` still wins — `test_console.py`'s own
# `_clean_env` fixture is function-scoped and continues to override all of this, which is correct:
# that fixture isolates per-test state, this one only establishes a floor so nothing falls through
# to the developer's shell.
#
# ⭐ NOT A CI FIX. Setting these in `.github/workflows/ci.yml` would have turned the runner green
# and left the suite just as dependent on ambient state — the next person to clone it would see the
# same 10 failures, and the workflow would be carrying a fact about the tests that the tests do not
# state themselves.
import pytest as _pytest


@_pytest.fixture(autouse=True, scope="session")
def _suite_store_environment(tmp_path_factory):
    """Give the whole suite a store identity, a keys directory and a shard of its own."""
    mp = _pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("suite-shard")
    keys = root / "keys"
    keys.mkdir()

    # `(_origin, _seq)` is the store's only version identity, so the origin has to be stable across
    # the session rather than per-test: a value that changed between tests would fork this
    # observer's proper time inside a single run.
    mp.setenv("EMBER_NODE_ID", "test-node")
    mp.setenv("EMBER_STORE_KEYS_DIR", str(keys))

    # ⚠ THE SHARD TOO, BECAUSE A TEST CAN REACH ONE WITHOUT ASKING FOR IT. `test_compose_answer.py`
    # builds its own lattice at `tmp_path` and passes it in explicitly — and still failed here,
    # because `ontology.activation.compose()` resolves the DEFAULT store on its own. An explicit
    # subject does not mean nothing else opens a store, which is why this belongs in the session
    # floor rather than in the three modules that had each already discovered it separately
    # (`test_console`, `test_invoke_remote_dispatch`, `test_transducer` all set these themselves).
    #
    # ⛔ `EMBER_SQLITE_CREATE` IS THE DELIBERATE BOOTSTRAP THE STORE ASKS FOR, and it is safe ONLY
    # because the directory above is a fresh temp one. `open_lattice` creates-or-opens, so this flag
    # against a real `EMBER_SQLITE_DIR` is exactly the mistake the store refuses in order to
    # prevent — minting an empty shard that reports `ready() == True` while serving nothing. Set it
    # here, next to the temp path that makes it harmless, and never as an ambient export.
    #
    # Nothing in this suite asserts the refusal itself (checked 2026-09-16), so providing a store
    # cannot mask a test that exists to see it refused.
    mp.setenv("EMBER_SQLITE_DIR", str(root))
    mp.setenv("EMBER_SQLITE_DB", "lattice.db")
    mp.setenv("EMBER_SQLITE_CREATE", "1")
    yield
    mp.undo()


@_pytest.fixture(autouse=True, scope="session")
def _init_test_encryption_key():
    """A test value for the node's data key, which the lexical index derives its keyed tokens from
    (`ember.corpus.fts._token`), as mantle's suite sets it."""
    from cryptography.fernet import Fernet
    import prism.trust.key_manager as _km
    _km._encryption_key = Fernet.generate_key().decode()
