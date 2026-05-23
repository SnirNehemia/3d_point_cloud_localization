"""
utils/visualization.py

Shared debug visualizations for the SfM pipeline.

All functions write images to disk (to data/debug/ by convention) and return
nothing. They are intentionally side-effect-only: the pipeline stages return
data; this module turns that data into files a human can inspect.
"""

from pathlib import Path

import cv2
import numpy as np


def draw_matches(
    image_a: np.ndarray,
    keypoints_a: np.ndarray,
    image_b: np.ndarray,
    keypoints_b: np.ndarray,
    match_pairs: np.ndarray,
    output_path: Path,
    max_matches: int = 100,
) -> None:
    """Save a side-by-side image with matched keypoints connected by lines.

    The two images are placed side by side. A line is drawn from each
    matched keypoint in image_a to the corresponding keypoint in image_b.
    Unmatched keypoints are not drawn (NOT_DRAW_SINGLE_POINTS flag).

    Parameters
    ----------
    image_a, image_b:
        BGR numpy arrays, as returned by cv2.imread. They do not need to be
        the same size.
    keypoints_a:
        shape (N, 2), float32 — (x, y) pixel coordinates for image_a.
    keypoints_b:
        shape (M, 2), float32 — (x, y) pixel coordinates for image_b.
    match_pairs:
        shape (K, 2), int32 — output of match_descriptors_flann. Column 0
        indexes into keypoints_a; column 1 indexes into keypoints_b.
    output_path:
        Where to write the resulting JPEG. Parent directory is created
        automatically if it does not exist.
    max_matches:
        Cap on the number of match lines drawn. Drawing thousands of lines
        makes the image unreadable; 100 is enough for a visual sanity check.
        The first ``max_matches`` rows of ``match_pairs`` are used.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # cv2.drawMatches requires cv2.KeyPoint objects, not raw (x, y) arrays.
    # We reconstruct minimal KeyPoint objects (location only; size and
    # angle are irrelevant for the line drawing).
    kp_objects_a = [cv2.KeyPoint(float(x), float(y), 1.0) for x, y in keypoints_a]
    kp_objects_b = [cv2.KeyPoint(float(x), float(y), 1.0) for x, y in keypoints_b]

    # Convert our (K, 2) int32 pairs to DMatch objects. queryIdx indexes into
    # kp_objects_a; trainIdx indexes into kp_objects_b. distance is set to 0.0
    # because drawMatches only uses it for optional colour-coding, which we
    # don't enable here.
    display_pairs = match_pairs[:max_matches]
    dmatch_objects = [
        cv2.DMatch(int(idx_a), int(idx_b), 0.0)
        for idx_a, idx_b in display_pairs
    ]

    # NOT_DRAW_SINGLE_POINTS suppresses dots for unmatched keypoints, keeping
    # the image focused on the matched pairs.
    match_image = cv2.drawMatches(
        image_a,
        kp_objects_a,
        image_b,
        kp_objects_b,
        dmatch_objects,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    cv2.imwrite(str(output_path), match_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Saved {len(display_pairs)} matches → {output_path}")
