"""
pipeline/point_cloud.py

Loads a COLMAP sparse reconstruction and visualises it as a static PNG.

Open3D has no Python 3.13 wheels on PyPI (as of Milestone 3). Until we
switch to a Python 3.11 environment or build Open3D from source, this
module uses matplotlib's 3D axes for visualisation. The output is a
static PNG file rather than an interactive viewer window; everything else
(3D point positions, per-point colours, camera frustum centres) is the
same as what an Open3D viewer would show.

Migration path: when Open3D becomes available, replace the matplotlib
scatter calls with an open3d.geometry.PointCloud + open3d.visualization.draw.
"""

from pathlib import Path

import numpy as np
import pycolmap
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers the '3d' projection.


def load_and_visualize(
    sparse_model_path: Path,
    output_path: Path,
    max_points: int = 200_000,
) -> pycolmap.Reconstruction:
    """Load a COLMAP sparse model and save a 3D scatter-plot visualisation.

    Plots the 3D point cloud (coloured by the per-point RGB stored in the
    model) and the camera centres (red crosses) in a single matplotlib 3D
    figure. The figure is saved as a PNG so it can be inspected without a
    GUI session.

    Parameters
    ----------
    sparse_model_path:
        Path to the directory that contains cameras.bin, images.bin, and
        points3D.bin (the output of run_sfm / pycolmap.incremental_mapping).
    output_path:
        Where to write the PNG. Parent directories are created automatically.
    max_points:
        Upper bound on 3D points drawn. Large reconstructions can exceed
        matplotlib's comfortable rendering limit; random subsampling keeps
        the plot responsive.

    Returns
    -------
    pycolmap.Reconstruction
        The loaded reconstruction object, so callers can run further analysis
        (e.g. the diagnostics in Milestone 4) without re-loading from disk.

    Raises
    ------
    FileNotFoundError
        If ``sparse_model_path`` does not exist.
    """
    sparse_model_path = Path(sparse_model_path)
    output_path = Path(output_path)

    if not sparse_model_path.exists():
        raise FileNotFoundError(
            f"Sparse model directory not found: {sparse_model_path}"
        )

    # Reconstruction(path) reads the binary model from the given directory.
    # It auto-detects binary vs text format; incremental_mapping always writes
    # binary, so this is safe.
    reconstruction = pycolmap.Reconstruction(str(sparse_model_path))

    print(
        f"[point_cloud] Loaded: "
        f"{reconstruction.num_reg_images()} cameras, "
        f"{reconstruction.num_points3D()} 3D points."
    )

    # ── Extract 3D point positions and colours ────────────────────────────────

    points3d_dict = reconstruction.points3D

    if len(points3d_dict) == 0:
        print("[point_cloud] Warning: reconstruction has no 3D points.")
        xyz_array = np.empty((0, 3), dtype=np.float64)
        rgb_array = np.empty((0, 3), dtype=np.float32)
    else:
        # Build (N, 3) position and colour arrays from the dict values.
        # point3D.xyz is a (3,) float64 array; point3D.color is a (3,) uint8.
        all_points = list(points3d_dict.values())

        # Subsample if the cloud is very large to keep matplotlib responsive.
        if len(all_points) > max_points:
            rng = np.random.default_rng(seed=0)
            indices = rng.choice(len(all_points), size=max_points, replace=False)
            all_points = [all_points[i] for i in indices]

        xyz_array = np.array([p.xyz for p in all_points], dtype=np.float64)
        # Normalise uint8 [0, 255] → float [0, 1] for matplotlib's colour arg.
        rgb_array = np.array([p.color for p in all_points], dtype=np.float32) / 255.0

    # ── Extract camera centres ────────────────────────────────────────────────

    # projection_center() returns the camera's position in world coordinates
    # (the formula is -R^T * t, computed internally by pycolmap).
    # Only registered images have a valid pose.
    camera_centers = np.array(
        [
            reconstruction.image(img_id).projection_center()
            for img_id in reconstruction.reg_image_ids()
        ],
        dtype=np.float64,
    )

    # ── Plot ──────────────────────────────────────────────────────────────────

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Figure() (not plt.figure()) never triggers the GUI backend, so this
    # works in headless environments (CI, pytest, SSH sessions) without
    # setting MPLBACKEND or calling matplotlib.use().
    fig = Figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    # Draw point cloud. s=0.5 gives small dots that don't obscure each other
    # at high point counts. depthshade=False keeps colours true to the model.
    if len(xyz_array) > 0:
        ax.scatter(
            xyz_array[:, 0],
            xyz_array[:, 1],
            xyz_array[:, 2],
            c=rgb_array,
            s=0.5,
            depthshade=False,
            linewidths=0,
        )

    # Draw camera centres as red crosses, larger than point cloud dots so
    # they are visible even when surrounded by points.
    if len(camera_centers) > 0:
        ax.scatter(
            camera_centers[:, 0],
            camera_centers[:, 1],
            camera_centers[:, 2],
            c="red",
            marker="+",
            s=40,
            zorder=5,
            label=f"Cameras ({len(camera_centers)})",
        )
        ax.legend(loc="upper right", fontsize=8)

    ax.set_title(
        f"Sparse reconstruction — "
        f"{reconstruction.num_reg_images()} cameras, "
        f"{reconstruction.num_points3D()} points"
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    # Equal aspect ratio: without this, matplotlib stretches the longest axis,
    # making circular camera trajectories look elliptical.
    if len(xyz_array) > 0:
        extents = np.array([
            np.ptp(xyz_array[:, 0]),
            np.ptp(xyz_array[:, 1]),
            np.ptp(xyz_array[:, 2]),
        ])
        max_extent = extents.max() if extents.max() > 0 else 1.0
        midpoints = np.array([
            xyz_array[:, 0].mean(),
            xyz_array[:, 1].mean(),
            xyz_array[:, 2].mean(),
        ])
        for axis_setter, mid in zip(
            [ax.set_xlim, ax.set_ylim, ax.set_zlim], midpoints
        ):
            axis_setter(mid - max_extent / 2, mid + max_extent / 2)

    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150)

    print(f"[point_cloud] Saved visualisation -> {output_path}")
    return reconstruction
