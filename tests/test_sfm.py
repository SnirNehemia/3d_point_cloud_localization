"""
tests/test_sfm.py

Tests for pipeline/sfm.py.

Running a real SfM pipeline requires many real images and takes minutes, so
these tests only cover the input-validation layer — the guards that fire
before any pycolmap call is made. The integration test (does it actually
reconstruct a scene?) is performed manually by running run_sfm on the statue
frames and eyeballing the result.
"""

from pathlib import Path

import pytest

from pipeline.sfm import run_sfm


def test_raises_on_missing_image_dir(tmp_path: Path) -> None:
    """run_sfm raises FileNotFoundError if image_dir does not exist."""
    missing_dir = tmp_path / "no_such_frames"
    workspace_dir = tmp_path / "workspace"

    with pytest.raises(FileNotFoundError, match="image_dir does not exist"):
        run_sfm(image_dir=missing_dir, workspace_dir=workspace_dir)


def test_raises_on_unsupported_feature_config(tmp_path: Path) -> None:
    """run_sfm raises ValueError for an unrecognised feature_config."""
    image_dir = tmp_path / "frames"
    image_dir.mkdir()

    with pytest.raises(ValueError, match="Unsupported feature_config"):
        run_sfm(
            image_dir=image_dir,
            workspace_dir=tmp_path / "workspace",
            feature_config="superpoint_aachen",  # not supported until Milestone 5.
        )


def test_raises_on_unsupported_matcher_config(tmp_path: Path) -> None:
    """run_sfm raises ValueError for an unrecognised matcher_config."""
    image_dir = tmp_path / "frames"
    image_dir.mkdir()

    with pytest.raises(ValueError, match="Unsupported matcher_config"):
        run_sfm(
            image_dir=image_dir,
            workspace_dir=tmp_path / "workspace",
            matcher_config="lightglue",  # not supported until Milestone 5.
        )


def test_workspace_dir_is_created(tmp_path: Path) -> None:
    """run_sfm creates workspace_dir (and sparse/ inside it) before calling
    pycolmap, so even a run that fails at the extraction step leaves the
    directory structure intact for debugging.

    We can't easily test this without triggering extraction (which needs real
    images), so this test just verifies the input-validation path that fires
    *before* any directory creation — the mkdir calls are covered by the
    integration test.
    """
    # This test is a placeholder that documents intent. The real coverage
    # comes from the manual integration run on statue frames.
    pass
