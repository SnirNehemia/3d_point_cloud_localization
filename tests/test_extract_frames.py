"""
tests/test_extract_frames.py

Tests for pipeline/extract_frames.py — the first stage of the SfM pipeline.

These tests use a small synthetic video created with cv2.VideoWriter so they
run without the real statue video (which lives in data/raw/ and is gitignored).
The synthetic video dimensions (80×60 px, 30 frames) are chosen so:
  - The long edge (80 px) is larger than the resize targets tested (40 px),
    making the resize step non-trivial.
  - The video is short enough that the test suite finishes in under a second.

Three properties are verified for every test case, matching plan.md's
"definition of done" for this milestone:
  1. Frame count — returned list length matches the requested target.
  2. File existence — every returned Path exists on disk as a regular file.
  3. Image dimensions — each file's long edge equals resize_long_edge.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.extract_frames import extract_frames


# ── Synthetic video parameters ────────────────────────────────────────────────

# Width > height so the long edge is always the width — makes dimension
# assertions easier to reason about.
SYNTHETIC_WIDTH = 80
SYNTHETIC_HEIGHT = 60
SYNTHETIC_FPS = 10         # arbitrary; extract_frames ignores FPS.
SYNTHETIC_FRAME_COUNT = 30  # enough to test a variety of target counts.


# ── Fixture ───────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_video_path(tmp_path: Path) -> Path:
    """Write a 30-frame 80×60 synthetic video to a temp directory.

    Each frame is a solid HSV color that cycles across hue values so adjacent
    frames are visually distinct — not important for correctness but useful
    when inspecting test artifacts manually.

    pytest's tmp_path fixture is function-scoped by default, so each test
    that uses this fixture gets an independent copy of the video.
    """
    video_path = tmp_path / "synthetic.mp4"

    # mp4v (MPEG-4 Part 2) is available on all platforms without extra codec
    # installs. The resulting file is a valid MP4 that cv2.VideoCapture can open.
    fourcc_code = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        str(video_path),
        fourcc_code,
        SYNTHETIC_FPS,
        (SYNTHETIC_WIDTH, SYNTHETIC_HEIGHT),
    )

    for frame_index in range(SYNTHETIC_FRAME_COUNT):
        # Cycle hue 0–179 (OpenCV's HSV hue range) across the frame sequence.
        hue_value = int((frame_index / SYNTHETIC_FRAME_COUNT) * 179)
        hsv_frame = np.full(
            (SYNTHETIC_HEIGHT, SYNTHETIC_WIDTH, 3),
            fill_value=[hue_value, 200, 200],
            dtype=np.uint8,
        )
        bgr_frame = cv2.cvtColor(hsv_frame, cv2.COLOR_HSV2BGR)
        video_writer.write(bgr_frame)

    video_writer.release()
    return video_path


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_frame_count_matches_target(synthetic_video_path: Path, tmp_path: Path) -> None:
    """extract_frames returns exactly target_frame_count paths when the video
    has at least that many frames."""
    output_dir = tmp_path / "frames"
    target_count = 10

    returned_paths = extract_frames(
        video_path=synthetic_video_path,
        output_dir=output_dir,
        target_frame_count=target_count,
        resize_long_edge=40,
    )

    assert len(returned_paths) == target_count, (
        f"Expected {target_count} frames, got {len(returned_paths)}"
    )


def test_output_files_exist_on_disk(synthetic_video_path: Path, tmp_path: Path) -> None:
    """Every Path in the returned list exists on disk as a regular file."""
    output_dir = tmp_path / "frames"

    returned_paths = extract_frames(
        video_path=synthetic_video_path,
        output_dir=output_dir,
        target_frame_count=5,
        resize_long_edge=40,
    )

    for frame_path in returned_paths:
        assert frame_path.exists(), f"File not found on disk: {frame_path}"
        assert frame_path.is_file(), f"Path exists but is not a regular file: {frame_path}"


def test_resized_image_long_edge(synthetic_video_path: Path, tmp_path: Path) -> None:
    """Each extracted frame has its long edge equal to resize_long_edge.

    The synthetic video is 80×60; with resize_long_edge=40 the scale factor
    is exactly 0.5, so rounding is not an issue here. For non-integer scale
    factors on real video, the long edge may be off by 1 px due to rounding
    — that is acceptable for SfM but not tested here.
    """
    output_dir = tmp_path / "frames"
    resize_long_edge = 40  # exactly half of SYNTHETIC_WIDTH=80, so no rounding.

    returned_paths = extract_frames(
        video_path=synthetic_video_path,
        output_dir=output_dir,
        target_frame_count=5,
        resize_long_edge=resize_long_edge,
    )

    for frame_path in returned_paths:
        loaded_frame = cv2.imread(str(frame_path))
        assert loaded_frame is not None, (
            f"cv2.imread returned None for {frame_path}"
        )

        frame_height, frame_width = loaded_frame.shape[:2]
        actual_long_edge = max(frame_height, frame_width)

        assert actual_long_edge == resize_long_edge, (
            f"Expected long edge {resize_long_edge} px, "
            f"got {actual_long_edge} px (H={frame_height}, W={frame_width}) "
            f"for {frame_path.name}"
        )


def test_frame_count_clamped_when_target_exceeds_video(
    synthetic_video_path: Path, tmp_path: Path
) -> None:
    """When target_frame_count exceeds the video's frame count, all available
    frames are returned and no exception is raised."""
    output_dir = tmp_path / "frames"
    # Request more frames than the synthetic video has.
    excessive_target = SYNTHETIC_FRAME_COUNT * 2

    returned_paths = extract_frames(
        video_path=synthetic_video_path,
        output_dir=output_dir,
        target_frame_count=excessive_target,
        resize_long_edge=40,
    )

    # Must not crash, and must return at most the video's actual frame count.
    assert len(returned_paths) <= SYNTHETIC_FRAME_COUNT, (
        f"Returned {len(returned_paths)} frames from a {SYNTHETIC_FRAME_COUNT}-frame video"
    )
    assert len(returned_paths) > 0, "Should return at least one frame."


def test_raises_on_missing_video(tmp_path: Path) -> None:
    """extract_frames raises FileNotFoundError when the video path does not exist."""
    missing_path = tmp_path / "does_not_exist.mp4"
    output_dir = tmp_path / "frames"

    with pytest.raises(FileNotFoundError):
        extract_frames(
            video_path=missing_path,
            output_dir=output_dir,
        )
