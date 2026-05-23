"""Environment smoke test for Milestone 0.

This test verifies that every third-party dependency listed in
``requirements.txt`` can be imported in the current Python environment,
and prints the resolved version of each one. It is intentionally the
simplest possible "did the install work?" check: if it passes, the
stack is at least sane enough to begin Milestone 1.

The test is parametrized one case per library so that a single failing
import is reported with a clear, library-specific test ID
(e.g. ``test_library_imports[open3d]``) rather than a generic failure.
"""

# Standard-library importlib is used (rather than top-level ``import``
# statements) so that a missing package surfaces as a *test failure*
# with a clean message, not a collection-time ImportError that aborts
# the whole pytest session before any reporting happens.
import importlib

import pytest


# Each tuple maps the *PyPI package name* (left, as it appears in
# requirements.txt) to its *Python import name* (right, the string you
# would pass to ``import``). They differ for ``opencv-contrib-python``,
# which installs as the ``cv2`` module — this is the most common
# source of confusion when reading an environment failure, so we keep
# the pairing explicit rather than guessing.
LIBRARIES_TO_VERIFY = [
    ("opencv-contrib-python", "cv2"),         # OpenCV with contrib modules; ships SIFT.
    ("numpy",                 "numpy"),       # n-d arrays underpinning every other lib here.
    ("matplotlib",            "matplotlib"),  # 2D plotting for keypoint/match visualization.
    # open3d is intentionally omitted from this list: as of this writing,
    # PyPI ships no Open3D wheel for CPython 3.13, which is the
    # interpreter in use here. Open3D first becomes load-bearing in
    # Milestone 3 (point cloud viewing); at that point we will either
    # downgrade to Python 3.11 (where 0.18.0 wheels exist) or build
    # Open3D from source. Until then, including it would make this
    # smoke test impossible to pass.
    ("pycolmap",              "pycolmap"),    # Python bindings to COLMAP's SfM core.
    ("pytest",                "pytest"),      # Test runner itself; sanity-check it can self-import.
]


@pytest.mark.parametrize(
    # ``ids`` controls how pytest labels each parametrized case in its
    # output. We use the PyPI package name so a failure line reads
    # ``test_library_imports[open3d]`` rather than an opaque integer
    # index — this is the entire point of parametrizing here.
    ("package_name", "import_name"),
    LIBRARIES_TO_VERIFY,
    ids=[package_name for package_name, _import_name in LIBRARIES_TO_VERIFY],
)
def test_library_imports(package_name: str, import_name: str) -> None:
    """Import ``import_name`` and print its version.

    The assertion is deliberately weak — we don't pin a version here
    (that's ``requirements.txt``'s job); we only need to prove the
    module loaded as a Python object. The ``print`` is what makes this
    test *useful* during install debugging: running with ``pytest -v -s``
    shows the exact installed version of each library, so a wheel
    mismatch is visible immediately.
    """
    # ``importlib.import_module`` raises ``ModuleNotFoundError`` if the
    # package is absent; we let that propagate as a normal test failure
    # rather than catching it, because a missing dependency *is* the
    # failure mode we want to surface clearly.
    imported_module = importlib.import_module(import_name)

    # Most well-behaved packages expose a ``__version__`` attribute, but
    # not all do (or it may be named differently in older releases). We
    # try the conventional attribute first and fall back to a sentinel
    # string so the test still passes — the import succeeding is the
    # primary signal; the version is informational only.
    module_version_string = getattr(imported_module, "__version__", "unknown")

    # ``print`` output is captured by pytest and shown when the test
    # fails, or when invoked with ``-s``. We prefix with the package
    # name (not the import name) because that's what the user sees in
    # ``requirements.txt`` and ``pip list``.
    print(f"{package_name} (imported as {import_name}): {module_version_string}")

    # Final assertion: the imported object exists. ``import_module``
    # only returns ``None`` in pathological edge cases; this guard
    # catches them and gives the test a real assertion to report.
    assert imported_module is not None, (
        f"importlib returned None for {import_name!r}"
    )
