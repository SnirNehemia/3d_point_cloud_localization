"""
tests/test_feature_extraction.py

Tests for pipeline/feature_extraction.py.

Synthetic test images (numpy arrays written to temp JPEG files) are used so
the tests run without any real data files. Two image types are tested:
  - A gradient image: has strong edges → SIFT will find keypoints.
  - A uniform (blank) image: no texture → SIFT finds nothing (empty output).
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.feature_extraction import extract_sift_features


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def gradient_image_path(tmp_path: Path) -> Path:
    """Write a 200×200 gradient JPEG and return its path.

    A linear ramp from black to white gives SIFT plenty of edges to detect.
    200 px is large enough that SIFT's scale-space pyramid has multiple
    octaves, so we exercise keypoint detection rather than trivially getting 0.
    """
    image_path = tmp_path / "gradient.jpg"

    # np.tile repeats the 1-D ramp across all 200 rows, producing a
    # left-to-right gradient.
    ramp = np.linspace(0, 255, 200, dtype=np.uint8)
    gray_gradient = np.tile(ramp, (200, 1))

    # Write as JPEG so the fixture exercises the imread→grayscale path.
    cv2.imwrite(str(image_path), gray_gradient)
    return image_path


@pytest.fixture
def uniform_image_path(tmp_path: Path) -> Path:
    """Write a 200×200 solid-grey JPEG and return its path.

    A uniform image has no gradients, so SIFT will detect zero keypoints.
    This exercises the empty-output code path.
    """
    image_path = tmp_path / "uniform.jpg"
    uniform_gray = np.full((200, 200), fill_value=128, dtype=np.uint8)
    cv2.imwrite(str(image_path), uniform_gray)
    return image_path


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_output_shapes_on_textured_image(gradient_image_path: Path) -> None:
    """keypoints_xy has shape (N, 2) and descriptors has shape (N, 128)."""
    keypoints_xy, descriptors = extract_sift_features(gradient_image_path)

    # Both arrays must have the same N (one descriptor per keypoint).
    assert keypoints_xy.shape[1] == 2, (
        f"keypoints_xy should have 2 columns, got shape {keypoints_xy.shape}"
    )
    assert descriptors.shape[1] == 128, (
        f"descriptors should have 128 columns, got shape {descriptors.shape}"
    )
    assert keypoints_xy.shape[0] == descriptors.shape[0], (
        "keypoints_xy and descriptors must have the same number of rows"
    )


def test_output_dtypes(gradient_image_path: Path) -> None:
    """Both output arrays must be float32 (required by FLANN KD-tree)."""
    keypoints_xy, descriptors = extract_sift_features(gradient_image_path)

    assert keypoints_xy.dtype == np.float32, (
        f"keypoints_xy dtype should be float32, got {keypoints_xy.dtype}"
    )
    assert descriptors.dtype == np.float32, (
        f"descriptors dtype should be float32, got {descriptors.dtype}"
    )


def test_max_features_cap(gradient_image_path: Path) -> None:
    """Returned keypoint count does not exceed max_features."""
    max_features = 5
    keypoints_xy, descriptors = extract_sift_features(
        gradient_image_path, max_features=max_features
    )
    assert keypoints_xy.shape[0] <= max_features, (
        f"Got {keypoints_xy.shape[0]} keypoints with max_features={max_features}"
    )


def test_empty_output_on_uniform_image(uniform_image_path: Path) -> None:
    """A featureless image returns empty arrays with the correct shapes."""
    keypoints_xy, descriptors = extract_sift_features(uniform_image_path)

    assert keypoints_xy.shape == (0, 2), (
        f"Expected shape (0, 2), got {keypoints_xy.shape}"
    )
    assert descriptors.shape == (0, 128), (
        f"Expected shape (0, 128), got {descriptors.shape}"
    )


def test_raises_on_missing_file(tmp_path: Path) -> None:
    """extract_sift_features raises FileNotFoundError for a non-existent path."""
    missing_path = tmp_path / "no_such_image.jpg"

    with pytest.raises(FileNotFoundError):
        extract_sift_features(missing_path)
