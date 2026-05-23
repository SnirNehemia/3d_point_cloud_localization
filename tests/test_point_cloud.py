"""
tests/test_point_cloud.py

Tests for pipeline/point_cloud.py.

We construct a minimal pycolmap.Reconstruction programmatically — one camera,
two registered images with known poses, and a handful of 3D points — so the
tests run without any real SfM output on disk.
"""

from pathlib import Path

import numpy as np
import pycolmap
import pytest

from pipeline.point_cloud import load_and_visualize


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_minimal_reconstruction(output_dir: Path) -> Path:
    """Write a minimal valid COLMAP text model to output_dir and return the path.

    In pycolmap 3.x the image pose lives on a Frame object, not directly on
    Image, making programmatic construction with registered poses verbose.
    Writing the COLMAP text format directly is simpler and exercises the same
    load path that real SfM output uses.

    The model has 1 camera, 2 registered images, and 3 3D points.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # cameras.txt: CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]
    (output_dir / "cameras.txt").write_text(
        "# Camera list\n"
        "1 SIMPLE_PINHOLE 100 100 50.0 50.0 50.0\n"
    )

    # images.txt: each registered image needs two lines —
    #   line 1: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
    #   line 2: POINTS2D[] as (X, Y, POINT3D_ID) — empty here
    # QW=1 QX=QY=QZ=0 is identity rotation.
    (output_dir / "images.txt").write_text(
        "# Image list\n"
        "1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 frame_000001.jpg\n"
        "\n"
        "2 1.0 0.0 0.0 0.0 1.0 0.0 0.0 1 frame_000002.jpg\n"
        "\n"
    )

    # points3D.txt: POINT3D_ID X Y Z R G B ERROR TRACK[]
    # Empty track is valid; pycolmap loads these as 3D points with no image obs.
    (output_dir / "points3D.txt").write_text(
        "# 3D point list\n"
        "1 0.0 0.0 2.0 255 128 0 0.0\n"
        "2 1.0 0.0 2.0 255 128 0 0.0\n"
        "3 2.0 0.0 2.0 255 128 0 0.0\n"
    )

    return output_dir


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_output_png_is_created(tmp_path: Path) -> None:
    """load_and_visualize writes a PNG file at output_path."""
    model_dir = _make_minimal_reconstruction(tmp_path / "sparse" / "0")
    output_png = tmp_path / "debug" / "sparse_cloud.png"

    load_and_visualize(sparse_model_path=model_dir, output_path=output_png)

    assert output_png.exists(), f"Expected PNG at {output_png}"
    assert output_png.stat().st_size > 0, "PNG file is empty"


def test_returns_reconstruction_object(tmp_path: Path) -> None:
    """load_and_visualize returns the loaded pycolmap.Reconstruction."""
    model_dir = _make_minimal_reconstruction(tmp_path / "sparse" / "0")
    output_png = tmp_path / "sparse_cloud.png"

    result = load_and_visualize(sparse_model_path=model_dir, output_path=output_png)

    assert isinstance(result, pycolmap.Reconstruction)
    assert result.num_points3D() == 3
    assert result.num_images() == 2


def test_raises_on_missing_model_dir(tmp_path: Path) -> None:
    """load_and_visualize raises FileNotFoundError for a non-existent path."""
    missing = tmp_path / "no_such_model"
    output_png = tmp_path / "out.png"

    with pytest.raises(FileNotFoundError):
        load_and_visualize(sparse_model_path=missing, output_path=output_png)


def test_output_parent_dir_is_created(tmp_path: Path) -> None:
    """load_and_visualize creates the output file's parent directory."""
    model_dir = _make_minimal_reconstruction(tmp_path / "sparse" / "0")
    # Nested path whose parents do not yet exist.
    output_png = tmp_path / "a" / "b" / "c" / "cloud.png"

    load_and_visualize(sparse_model_path=model_dir, output_path=output_png)

    assert output_png.exists()
