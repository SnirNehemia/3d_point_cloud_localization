"""
pipeline/feature_extraction.py

Second stage of the SfM pipeline: image file → SIFT keypoints + descriptors.

SIFT (Scale-Invariant Feature Transform) detects points that are distinctive
across a range of scales by building a Difference-of-Gaussians pyramid and
finding local extrema across both spatial position and blur level. Each
detected point is described by a 128-dimensional vector encoding local
gradient orientations in a 4×4 grid of cells (8 orientation bins each).

This module exposes a single function that takes an image path and returns
two numpy arrays — pixel coordinates and descriptors — in the exact shapes
expected by the downstream matching stage.
"""

from pathlib import Path

import cv2
import numpy as np


def extract_sift_features(
    image_path: Path,
    max_features: int = 8000,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect SIFT keypoints and compute descriptors for a single image.

    Returns (keypoints_xy, descriptors):
      - keypoints_xy: shape (N, 2), float32, pixel coordinates (x, y).
      - descriptors:  shape (N, 128), float32, one row per keypoint.

    N is at most ``max_features`` (or 0 if no keypoints are found).

    Parameters
    ----------
    image_path:
        Path to the image file. Loaded in BGR by OpenCV, then converted to
        grayscale internally — SIFT operates on intensity, not colour.
    max_features:
        Upper bound on the number of keypoints SIFT will return. Higher
        values increase matching recall at the cost of runtime. 8 000 is a
        reasonable default for 1600-px images.

    Raises
    ------
    FileNotFoundError
        If ``image_path`` does not exist or OpenCV cannot read it.
    """
    # cv2.imread returns None for missing or unreadable files; it does not
    # raise an exception. We raise explicitly so callers get a clear message.
    bgr_image = cv2.imread(str(image_path))
    if bgr_image is None:
        raise FileNotFoundError(f"cv2.imread could not read: {image_path}")

    # SIFT operates on single-channel intensity. Converting explicitly here
    # makes the pipeline stage boundary visible rather than hiding it inside
    # the detector.
    gray_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    # nfeatures caps the total keypoints returned; the detector internally
    # ranks by response strength and keeps the top nfeatures. Setting it to
    # 0 means "no limit" — we always pass the caller's value.
    sift_detector = cv2.SIFT_create(nfeatures=max_features)

    # detectAndCompute runs both detection and description in a single pass
    # over the scale pyramid, which is faster than calling them separately.
    # The second argument is an optional detection mask (None = full image).
    keypoints_list, descriptor_array = sift_detector.detectAndCompute(gray_image, None)

    # No keypoints found (blank/uniform image or extreme parameter settings).
    # Return empty arrays with the correct shape and dtype so downstream code
    # can always assume shape (..., 2) and (..., 128) without special-casing.
    if len(keypoints_list) == 0:
        keypoints_xy = np.empty((0, 2), dtype=np.float32)
        descriptors = np.empty((0, 128), dtype=np.float32)
        return keypoints_xy, descriptors

    # cv2.KeyPoint objects carry (pt.x, pt.y) in pixel coordinates. We extract
    # them into a (N, 2) float32 array so the matching stage works with plain
    # numpy arrays and has no OpenCV type dependency.
    keypoints_xy = np.array(
        [[kp.pt[0], kp.pt[1]] for kp in keypoints_list],
        dtype=np.float32,
    )

    return keypoints_xy, descriptor_array
