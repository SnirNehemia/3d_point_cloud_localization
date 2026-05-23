"""
pipeline/feature_matching.py

Third stage of the SfM pipeline: descriptor arrays → matched keypoint pairs.

Matching strategy: FLANN (Fast Library for Approximate Nearest Neighbours)
with a KD-tree index, followed by Lowe's ratio test.

FLANN builds a KD-tree index over descriptor_b and, for each descriptor in
descriptor_a, finds the two nearest neighbours. Lowe's ratio test then
discards any match where the closest neighbour is not clearly better than
the second-closest (distance_1 < ratio * distance_2). This filters out
matches in ambiguous regions (e.g., a repeated texture) where the nearest
neighbour is not meaningfully closer than the second — those matches tend to
be wrong and would poison the downstream geometric estimation.

The default ratio of 0.75 is Lowe's original recommendation in his 2004 SIFT
paper. Lower values (e.g. 0.6) give fewer but more reliable matches; higher
values (e.g. 0.8) give more matches but with higher false-positive rate.
"""

from pathlib import Path  # noqa: F401 — not used here but imported for type-hint consistency

import cv2
import numpy as np


# FLANN algorithm constant for KD-tree index. The cv2 module exposes this as
# cv2.FLANN_INDEX_KDTREE == 1. We define it explicitly so the value is
# visible in this file without having to look it up in the OpenCV docs.
_FLANN_INDEX_KDTREE = 1

# KD-tree build parameter: number of parallel trees. More trees → better
# accuracy at slightly higher build cost. 5 is the FLANN default and works
# well for SIFT's 128-dim descriptors.
_FLANN_TREES = 5

# Search parameter: number of leaf nodes visited during a query. Higher →
# more accurate but slower. 50 is the standard recommendation for SIFT.
_FLANN_CHECKS = 50


def match_descriptors_flann(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
    lowe_ratio: float = 0.75,
) -> np.ndarray:
    """Match SIFT descriptors from two images using FLANN + Lowe's ratio test.

    Returns matched index pairs, shape (M, 2), dtype int32:
      - column 0: row index into descriptors_a (query descriptor index).
      - column 1: row index into descriptors_b (train descriptor index).

    M is the number of matches that survive the ratio test. Returns an empty
    (0, 2) array if no matches pass.

    Parameters
    ----------
    descriptors_a:
        shape (N, 128), float32 — descriptors for the first image.
    descriptors_b:
        shape (M, 128), float32 — descriptors for the second image.
    lowe_ratio:
        Threshold for Lowe's ratio test. A candidate match is kept only when
        its distance is less than ``lowe_ratio`` times the distance of the
        second-nearest neighbour. Lower = fewer but more reliable matches.

    Notes
    -----
    Both arrays must have dtype float32 — the FLANN KD-tree index only
    supports float32. ``extract_sift_features`` always returns float32
    descriptors, so this is satisfied automatically in the normal pipeline.
    """
    # Guard against empty inputs. FLANN raises an unhelpful internal error
    # when either array has zero rows, so we handle it explicitly.
    if descriptors_a.shape[0] == 0 or descriptors_b.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int32)

    # knnMatch requires at least k candidates in the database. If descriptor_b
    # has only one row, there is no second neighbour and the ratio test cannot
    # be applied — return no matches.
    if descriptors_b.shape[0] < 2:
        return np.empty((0, 2), dtype=np.int32)

    # Build the FLANN matcher. The index parameters select the KD-tree
    # algorithm; the search parameters control the accuracy/speed trade-off
    # at query time.
    flann_index_params = {"algorithm": _FLANN_INDEX_KDTREE, "trees": _FLANN_TREES}
    flann_search_params = {"checks": _FLANN_CHECKS}
    flann_matcher = cv2.FlannBasedMatcher(flann_index_params, flann_search_params)

    # knnMatch returns a list of lists: one inner list per query descriptor,
    # each containing the k nearest DMatch objects sorted by distance.
    # k=2 gives us the closest and second-closest neighbour for the ratio test.
    knn_matches = flann_matcher.knnMatch(descriptors_a, descriptors_b, k=2)

    # Apply Lowe's ratio test. Each element of knn_matches is a pair
    # (match_near, match_far). We keep the match only when the nearest
    # neighbour is unambiguously closer than the second-nearest.
    good_match_pairs: list[list[int]] = []
    for match_near, match_far in knn_matches:
        if match_near.distance < lowe_ratio * match_far.distance:
            # queryIdx: index into descriptors_a.
            # trainIdx: index into descriptors_b.
            good_match_pairs.append([match_near.queryIdx, match_near.trainIdx])

    if len(good_match_pairs) == 0:
        return np.empty((0, 2), dtype=np.int32)

    return np.array(good_match_pairs, dtype=np.int32)
