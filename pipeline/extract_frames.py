"""
pipeline/extract_frames.py

First stage of the SfM pipeline: video file → set of JPEG frames on disk.

SfM does not benefit from every video frame — adjacent frames are nearly
identical, adding compute cost with no new information. This module selects
``target_frame_count`` evenly-spaced frames so the resulting image set gives
the SfM solver adequate parallax (different viewpoints of the same 3D point)
while staying within a tractable frame budget (60–150 images is typical for
a closed-loop walk-around of a single subject).

Each selected frame is resized so its long edge equals ``resize_long_edge``
pixels (aspect ratio preserved). 1600 px is the default: large enough that
SIFT descriptors retain fine detail, small enough that COLMAP's pairwise
matching runs in minutes rather than hours on a CPU-only laptop.
"""

from pathlib import Path

import cv2
import numpy as np


def extract_frames(
    video_path: Path,
    output_dir: Path,
    target_frame_count: int = 100,
    resize_long_edge: int = 1600,
    filename_prefix: str = "frame",
) -> list[Path]:
    """Extract ``target_frame_count`` evenly-spaced frames from video,
    resize so the long edge is ``resize_long_edge`` pixels, save as JPEG.
    Returns list of output paths in temporal order.

    Parameters
    ----------
    video_path:
        Path to the input video file (MP4, MOV, or any format OpenCV can open).
    output_dir:
        Directory where JPEG frames will be written. Created if it does not exist.
    target_frame_count:
        How many frames to extract. Clamped to the video's actual frame count
        if the video is shorter than requested.
    resize_long_edge:
        Target pixel count for the long edge of each output frame. The short
        edge is scaled proportionally to preserve the aspect ratio.
    filename_prefix:
        String prepended to each output filename, e.g. ``"vid1"`` produces
        ``vid1_000000.jpg``, ``vid1_000001.jpg``, …  Use a distinct prefix per
        video when extracting multiple videos into the same output directory so
        files do not overwrite each other.

    Returns
    -------
    list[Path]
        Absolute paths to the written JPEG files, in temporal order. May be
        shorter than ``target_frame_count`` if the video has fewer frames or
        if individual seeks fail (rare with well-formed MP4 files).

    Raises
    ------
    FileNotFoundError
        If ``video_path`` does not exist or OpenCV cannot open it.
    ValueError
        If the video reports zero or negative total frame count.
    """
    # VideoCapture accepts the path as a string, not a Path object.
    # It always returns an object — isOpened() is the only way to detect failure.
    video_capture = cv2.VideoCapture(str(video_path))
    if not video_capture.isOpened():
        raise FileNotFoundError(f"cv2.VideoCapture could not open: {video_path}")

    # CAP_PROP_FRAME_COUNT reads from the container header (fast).
    # For well-formed MP4/MOV files this is accurate; for malformed containers
    # it may be off by a few frames, which is harmless for our use case.
    total_frame_count = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frame_count <= 0:
        video_capture.release()
        raise ValueError(
            f"Video reports {total_frame_count} frames: {video_path}"
        )

    # Clamp to what the video actually contains. If the caller requests 100
    # frames from a 30-frame video, return 30 rather than crashing — SfM can
    # work with whatever the video provides.
    effective_frame_count = min(target_frame_count, total_frame_count)

    # np.linspace with endpoint=True ensures the first and last frames of the
    # video are always included, which maximises the viewpoint range. Casting
    # to int rounds toward zero; the resulting indices are 0-based.
    frame_indices = np.linspace(
        0, total_frame_count - 1, effective_frame_count, dtype=int
    )

    # Create the output directory. parents=True handles nested paths;
    # exist_ok=True is safe for re-runs — existing frames are overwritten.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_paths: list[Path] = []

    for sequential_index, frame_index in enumerate(frame_indices):
        # Seek to the target frame before reading. Without this, successive
        # reads would step through frames one by one, making large skips slow.
        video_capture.set(cv2.CAP_PROP_POS_FRAMES, float(frame_index))

        # read() returns (success_flag, frame_array). Failure happens when the
        # seek landed past the actual end of content (container metadata can
        # over-report frame count by a few frames).
        read_success, bgr_frame = video_capture.read()
        if not read_success:
            # Skip rather than crash — a slightly short output set is
            # acceptable; aborting mid-extraction is not.
            continue

        # Compute a uniform scale factor from the long edge so the aspect
        # ratio is preserved exactly. We scale both dimensions by the same
        # factor rather than setting each independently.
        frame_height, frame_width = bgr_frame.shape[:2]
        long_edge_pixels = max(frame_height, frame_width)
        scale_factor = resize_long_edge / long_edge_pixels

        new_width = int(round(frame_width * scale_factor))
        new_height = int(round(frame_height * scale_factor))

        # INTER_AREA averages over the pixel region being collapsed, which
        # reduces aliasing when downscaling. This is the right choice for
        # shrinking a 4K phone video to 1600 px; INTER_LINEAR would be
        # better for upscaling, but we never upscale here.
        resized_frame = cv2.resize(
            bgr_frame,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA,
        )

        # Zero-pad to 6 digits so alphabetical order equals temporal order
        # for up to 999,999 frames. The prefix namespaces the file when
        # multiple videos share the same output directory.
        output_filename = f"{filename_prefix}_{sequential_index:06d}.jpg"
        output_path = output_dir / output_filename

        # JPEG quality 95 preserves gradient detail that SIFT relies on.
        # The OpenCV default (95 on some builds, 75 on others) is not pinned,
        # so we set it explicitly.
        cv2.imwrite(
            str(output_path),
            resized_frame,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )

        output_paths.append(output_path)

    video_capture.release()

    return output_paths
