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
import plotly.graph_objects as go
import pycolmap
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers '3d' projection.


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
    print(f"Saved {len(display_pairs)} matches -> {output_path}")


def save_rotation_gif(
    reconstruction: pycolmap.Reconstruction,
    output_path: Path,
    n_frames: int = 72,
    fps: int = 15,
    elevation: float = 25.0,
    max_points: int = 30_000,
    zoom: float = 1.0,
) -> None:
    """Save a rotating GIF of the sparse point cloud and camera centres.

    Rotates the azimuth 360° over ``n_frames`` frames while holding the
    elevation fixed. Each frame is rendered headlessly with matplotlib's
    Figure class (no GUI required) and the frames are assembled into a GIF
    with Pillow.

    Parameters
    ----------
    reconstruction:
        Loaded pycolmap.Reconstruction (output of load_and_visualize or
        pycolmap.Reconstruction(path)).
    output_path:
        Where to write the .gif file. Parent directory is created if needed.
    n_frames:
        Number of frames in the animation. 72 frames = 5° per frame at 15 fps
        gives a 4.8-second loop — smooth without being huge.
    fps:
        Frames per second in the output GIF.
    elevation:
        Camera elevation angle in degrees (tilt above the XY plane).
        25° gives a slightly top-down view that shows the circular camera
        arrangement well.
    max_points:
        3D points subsampled to this count before rendering. Fewer points =
        faster frame rendering. 30 000 is enough to see the structure clearly.
    zoom:
        Axis zoom factor. ``1.0`` (default) fits the full point cloud extent.
        ``2.0`` halves the visible range (2× closer). ``3.0`` thirds it, etc.
        Increase this when the cloud looks tiny in the frame.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Extract point positions and colours ───────────────────────────────────

    all_points = list(reconstruction.points3D.values())

    if len(all_points) > max_points:
        rng = np.random.default_rng(seed=0)
        indices = rng.choice(len(all_points), size=max_points, replace=False)
        all_points = [all_points[i] for i in indices]

    if all_points:
        xyz = np.array([p.xyz for p in all_points], dtype=np.float64)
        rgb = np.array([p.color for p in all_points], dtype=np.float32) / 255.0
    else:
        xyz = np.empty((0, 3))
        rgb = np.empty((0, 3))

    # ── Extract camera centres ────────────────────────────────────────────────

    cam_centers = np.array(
        [reconstruction.image(i).projection_center()
         for i in reconstruction.reg_image_ids()],
        dtype=np.float64,
    ) if reconstruction.num_reg_images() > 0 else np.empty((0, 3))

    # ── Set up figure ─────────────────────────────────────────────────────────

    fig = Figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Draw once; update only the view angle each frame (much faster than
    # clearing and redrawing the scatter every frame).
    if len(xyz) > 0:
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2],
                   c=rgb, s=0.3, depthshade=True, linewidths=0)

    if len(cam_centers) > 0:
        ax.scatter(cam_centers[:, 0], cam_centers[:, 1], cam_centers[:, 2],
                   c="red", marker="+", s=25, zorder=5)

    ax.set_axis_off()
    ax.set_title(
        f"{reconstruction.num_reg_images()} cameras  |  "
        f"{reconstruction.num_points3D()} points",
        fontsize=10,
    )

    # Equal-ish aspect ratio so the cloud doesn't look stretched.
    if len(xyz) > 0:
        ranges = np.array([np.ptp(xyz[:, i]) for i in range(3)])
        max_range = ranges.max() if ranges.max() > 0 else 1.0
        # Divide by zoom so a larger zoom value shows a smaller window,
        # making the cloud fill more of the frame.
        half = (max_range / zoom) / 2
        mids = xyz.mean(axis=0)
        for setter, mid in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], mids):
            setter(mid - half, mid + half)

    # ── Animate ───────────────────────────────────────────────────────────────

    def _update(frame_index: int) -> list:
        # Rotate azimuth by (360 / n_frames) degrees per frame.
        azimuth = (frame_index * 360.0 / n_frames) % 360.0
        ax.view_init(elev=elevation, azim=azimuth)
        return []

    anim = FuncAnimation(fig, _update, frames=n_frames, interval=1000 // fps)

    print(f"Rendering {n_frames} frames … (this takes ~1 min for 30K points)")
    anim.save(str(output_path), writer=PillowWriter(fps=fps))
    print(f"Saved rotation GIF -> {output_path}")


def save_interactive_html(
    reconstruction: pycolmap.Reconstruction,
    output_path: Path,
    max_points: int = 100_000,
) -> None:
    """Save a self-contained interactive 3D HTML viewer of the sparse cloud.

    Uses Plotly's WebGL Scatter3d renderer, which handles 100K+ points
    smoothly in any modern browser. Open the output file in Chrome or Edge
    for full interactive rotation, zoom, pan, and hover-to-inspect.

    The file is fully self-contained (~3 MB of embedded Plotly JS) so it
    works offline with no server or internet connection required.

    Parameters
    ----------
    reconstruction:
        Loaded pycolmap.Reconstruction (e.g. from load_and_visualize or
        ``pycolmap.Reconstruction(str(model_path))``).
    output_path:
        Where to write the .html file. Parent directory created if needed.
    max_points:
        Point cloud subsampled to this count before rendering. WebGL handles
        100K points smoothly; pushing past ~500K may slow browser load time.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Extract point cloud ───────────────────────────────────────────────────

    all_points = list(reconstruction.points3D.values())

    if len(all_points) > max_points:
        rng = np.random.default_rng(seed=0)
        indices = rng.choice(len(all_points), size=max_points, replace=False)
        all_points = [all_points[i] for i in indices]

    if all_points:
        xyz = np.array([p.xyz for p in all_points], dtype=np.float64)
        # Plotly colour strings: "rgb(R,G,B)" per point.
        colors = [f"rgb({p.color[0]},{p.color[1]},{p.color[2]})" for p in all_points]
    else:
        xyz = np.empty((0, 3))
        colors = []

    # ── Extract camera centres ────────────────────────────────────────────────

    cam_xyz = np.array(
        [reconstruction.image(i).projection_center()
         for i in reconstruction.reg_image_ids()],
        dtype=np.float64,
    ) if reconstruction.num_reg_images() > 0 else np.empty((0, 3))

    # ── Build Plotly figure ───────────────────────────────────────────────────

    traces: list[go.BaseTraceType] = []

    if len(xyz) > 0:
        traces.append(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
            mode="markers",
            marker=dict(
                size=1.5,
                color=colors,
                opacity=0.8,
            ),
            name=f"Points ({len(all_points):,})",
            # Hover shows the XYZ coordinate of each point.
            hovertemplate="x:%{x:.2f}  y:%{y:.2f}  z:%{z:.2f}<extra></extra>",
        ))

    if len(cam_xyz) > 0:
        traces.append(go.Scatter3d(
            x=cam_xyz[:, 0], y=cam_xyz[:, 1], z=cam_xyz[:, 2],
            mode="markers",
            marker=dict(
                size=4,
                color="red",
                symbol="cross",
                opacity=1.0,
            ),
            name=f"Cameras ({len(cam_xyz)})",
            hovertemplate="cam  x:%{x:.2f}  y:%{y:.2f}  z:%{z:.2f}<extra></extra>",
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(
            text=(
                f"Sparse reconstruction — "
                f"{reconstruction.num_reg_images()} cameras, "
                f"{reconstruction.num_points3D():,} points"
            ),
            font=dict(size=14),
        ),
        scene=dict(
            # Equal aspect ratio so the statue isn't stretched on any axis.
            aspectmode="data",
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            bgcolor="rgb(15,15,15)",   # dark background makes colours pop.
        ),
        paper_bgcolor="rgb(30,30,30)",
        font=dict(color="white"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )

    # include_plotlyjs=True embeds the full Plotly JS bundle so the file
    # works offline. Set to "cdn" to halve the file size at the cost of
    # requiring an internet connection to open.
    fig.write_html(str(output_path), include_plotlyjs=True)
    print(f"Saved interactive HTML -> {output_path}")
