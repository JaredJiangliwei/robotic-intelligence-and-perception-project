"""RGB-D 码中心和表面法线检测，可导入 locate_marker 或用命令行处理保存的图像。

早期调试或标定资料。当前抓取与放置入口为根目录 simple_pick.py、simple_release.py。
相对导入、参数和单位以本文件为准，运动/力矩代码包含旧接口，使用前核对夹爪模式。

原模块说明
Locate one ArUco marker in rectified color and registered axial depth images.
"""

import argparse
import json
import numbers
import os

import cv2
import numpy as np


def _detect(gray, dictionary_name, marker_id):
    aruco = getattr(cv2, "aruco", None)
    if aruco is None:
        raise ValueError("OpenCV was built without the aruco module")
    if not isinstance(dictionary_name, str) or not dictionary_name.startswith("DICT_"):
        raise ValueError("Specify a predefined dictionary, e.g. DICT_4X4_50")
    dictionary_code = getattr(aruco, dictionary_name, None)
    if not isinstance(dictionary_code, numbers.Integral):
        raise ValueError("Unknown ArUco dictionary: {}".format(dictionary_name))

    if hasattr(aruco, "getPredefinedDictionary"):
        dictionary = aruco.getPredefinedDictionary(dictionary_code)
    else:
        dictionary = aruco.Dictionary_get(dictionary_code)
    if (isinstance(marker_id, bool) or not isinstance(marker_id, numbers.Integral)
            or not 0 <= marker_id < dictionary.bytesList.shape[0]):
        raise ValueError("Marker ID is outside the selected dictionary")

    if hasattr(aruco, "ArucoDetector"):
        corners, ids, _ = aruco.ArucoDetector(dictionary).detectMarkers(gray)
    else:
        corners, ids, _ = aruco.detectMarkers(gray, dictionary)
    if ids is None:
        raise ValueError("Target marker {} is not visible".format(marker_id))
    matches = np.flatnonzero(ids.ravel() == marker_id)
    if len(matches) == 0:
        raise ValueError("Target marker {} is not visible".format(marker_id))
    if len(matches) > 1:
        raise ValueError("Multiple markers have target ID {}".format(marker_id))
    return np.asarray(corners[int(matches[0])], dtype=np.float32).reshape(4, 2)


def _measure_center(corners, depth, depth_scale):
    # Project the physical center and its central sampling area into the image.
    # The intersection of a tilted tag's diagonals differs from its corner mean.
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    sample = np.float32([[0.35, 0.35], [0.65, 0.35], [0.65, 0.65],
                         [0.35, 0.65], [0.5, 0.5]])
    homography = cv2.getPerspectiveTransform(square, corners)
    projected = cv2.perspectiveTransform(sample[None, :, :], homography)[0]
    if not np.isfinite(projected).all():
        raise ValueError("Invalid marker corner geometry")
    polygon = np.rint(projected[:4]).astype(np.int32)
    x, y, width, height = cv2.boundingRect(polygon)
    if x < 0 or y < 0 or x + width > depth.shape[1] or y + height > depth.shape[0]:
        raise ValueError("Marker sampling region is outside the depth image")
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon - np.int32([x, y]), 1)
    samples = depth[y:y + height, x:x + width][mask != 0]
    valid = samples[np.isfinite(samples) & (samples > 0)]
    if valid.size < 9 or 2 * valid.size < samples.size:
        raise ValueError("Insufficient valid depth on the target marker ({}/{})"
                         .format(valid.size, samples.size))
    z = float(np.median(valid.astype(np.float64))) * depth_scale
    return projected[4].astype(np.float64), z, int(valid.size), int(samples.size), homography


def _fit_surface(points, section, tolerance):
    # Reject depth holes, secondary surfaces and one-sided support. A fixed seed
    # makes the outlier selection reproducible for the same recording.
    generator = np.random.RandomState(42)
    best_count = 0
    best_error = float("inf")
    best = None
    for _ in range(40):
        a, b, c = points[generator.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        errors = np.abs((points - a).dot(normal / length))
        inliers = errors <= tolerance
        count = int(inliers.sum())
        error = np.median(errors)
        if count > best_count or (count == best_count and error < best_error):
            best, best_count, best_error = inliers, count, error
    if best is None or best_count < 0.8 * len(points):
        return None
    on_plane = points[best]
    center = on_plane.mean(axis=0)
    _, sizes, basis = np.linalg.svd(on_plane - center, full_matrices=False)
    if sizes[1] <= 0 or sizes[2] > 0.075 * sizes[1]:
        return None
    if np.min(np.bincount(section[best], minlength=4)) < 12:
        return None
    return center, basis[2]


def _surface_rotation(corners, homography, depth, scale, focal, principal, center_z):
    """Fit a metric plane and verify that its four ray intersections form a square."""
    edge_pixels = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    if edge_pixels.min() < 18:
        return None
    axis = np.linspace(0.15, 0.85, 13, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(axis, axis)
    grid = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    projected = cv2.perspectiveTransform(grid[None, :, :], homography)[0]
    pixel = np.rint(projected).astype(np.int32)
    # Rounding can merge grid points on small or oblique markers.
    _, distinct = np.unique(pixel[:, 1] * depth.shape[1] + pixel[:, 0], return_index=True)
    pixel = pixel[distinct]
    grid = grid[distinct]
    z = depth[pixel[:, 1], pixel[:, 0]].astype(np.float64) * scale
    valid = (z > 0) & np.isfinite(z)
    if valid.sum() < max(64, 0.65 * len(z)):
        return None
    rays_xy = (pixel[valid] - principal) / focal
    points = np.column_stack([rays_xy * z[valid, None], z[valid]])
    section = (grid[valid, 0] >= 0.5).astype(int) + 2 * (grid[valid, 1] >= 0.5)
    tolerance = max(0.0015, 0.003 * center_z)
    plane = _fit_surface(points, section, tolerance)
    if plane is None:
        return None
    center, normal = plane
    corner_rays = np.column_stack([(corners - principal) / focal, np.ones(4)])
    incidence = corner_rays.dot(normal)
    if np.min(np.abs(incidence) / np.linalg.norm(corner_rays, axis=1)) < 0.25:
        return None
    corner_z = center.dot(normal) / incidence
    if np.any(corner_z <= 0):
        return None
    xyz = corner_rays * corner_z[:, None]
    center = xyz.mean(axis=0)
    if abs(center[2] - center_z) > 2.5 * tolerance:
        return None
    right = (xyz[1] - xyz[0]) + (xyz[2] - xyz[3])
    up = (xyz[0] - xyz[3]) + (xyz[1] - xyz[2])
    side = (np.linalg.norm(right) + np.linalg.norm(up)) / 4.0
    if side <= 0:
        return None
    x_axis = right / np.linalg.norm(right)
    z_axis = np.cross(x_axis, up)
    z_axis /= np.linalg.norm(z_axis)
    if z_axis.dot(center) >= 0:
        return None
    y_axis = np.cross(z_axis, x_axis)
    # Check all four measured color corners against a projected rigid square.
    offsets = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], dtype=np.float64)
    square = center + (side / 2) * offsets.dot(np.stack([x_axis, y_axis]))
    reprojection = (square[:, :2] / square[:, 2, None]) * focal + principal
    errors = np.linalg.norm(reprojection - corners, axis=1)
    if not np.isfinite(errors).all() or errors.max() > min(2.0, 0.045 * edge_pixels.min()):
        return None
    return np.column_stack([x_axis, y_axis, z_axis]).tolist()


def locate_marker(color, depth, dictionary_name, marker_id, fx, fy, cx, cy, depth_scale):
    """Return the marker's surface center in optical-frame meters (right, down, forward).

    color is a rectified uint8 BGR/BGRA or grayscale image. depth is an axial
    depth image already registered to these exact color pixels. Intrinsics are
    for this rectified image. depth_scale is meters per stored depth unit.
    Invalid input, an ambiguous detection or insufficient depth raises ValueError.

    rotation_camera_from_marker is a 3x3 matrix with marker axes as columns
    expressed in the camera optical frame. With the printed tag upright, +X
    is right, +Y is up, and +Z points out from the visible face. The value is
    None if the depth plane or its agreement with the color corners is poor.
    For a measured parameter offset_marker_m, its camera point is position_m
    + rotation_camera_from_marker @ offset_marker_m. A cube center behind the
    tag face has a negative marker Z offset.
    """
    if not isinstance(color, np.ndarray) or color.dtype != np.uint8 or color.size == 0:
        raise ValueError("Color must be a nonempty uint8 image")
    if not isinstance(depth, np.ndarray) or depth.ndim != 2 or depth.dtype.kind not in "uif":
        raise ValueError("Depth must be a two-dimensional numeric image")
    if depth.shape != color.shape[:2]:
        raise ValueError("Registered depth and color image dimensions must match")
    parameters = (fx, fy, cx, cy, depth_scale)
    if any(isinstance(p, (bool, np.bool_)) or not isinstance(p, numbers.Real)
           or not np.isfinite(p) for p in parameters):
        raise ValueError("Camera intrinsics and depth scale must be finite numbers")
    if fx <= 0 or fy <= 0 or depth_scale <= 0:
        raise ValueError("Focal lengths and depth scale must be positive")

    try:
        if color.ndim == 2:
            gray = color
        elif color.ndim == 3 and color.shape[2] in (3, 4):
            code = cv2.COLOR_BGR2GRAY if color.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
            gray = cv2.cvtColor(color, code)
        else:
            raise ValueError("Color must have one, three or four channels")
        corners = _detect(gray, dictionary_name, marker_id)
        pixel, z, valid_count, sample_count, homography = _measure_center(
            corners, depth, float(depth_scale))
        focal = np.float64([fx, fy])
        principal = np.float64([cx, cy])
        rotation = _surface_rotation(corners, homography, depth, float(depth_scale),
                                     focal, principal, z)
    except cv2.error as error:
        raise ValueError("OpenCV could not process the image: {}".format(error))

    xy = (pixel - principal) / focal * z
    position = [float(xy[0]), float(xy[1]), z]
    if not np.isfinite(position).all() or z <= 0:
        raise ValueError("Depth scale or intrinsics produced an invalid 3D position")
    return {"marker_id": int(marker_id), "dictionary": dictionary_name,
            "position_m": position, "center_px": pixel.tolist(),
            "rotation_camera_from_marker": rotation,
            "valid_depth_pixels": valid_count, "sampled_pixels": sample_count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--color", required=True, help="Rectified color image")
    parser.add_argument("--depth", required=True, help="Registered single-channel depth PNG or NPY")
    parser.add_argument("--dictionary", required=True, help="E.g. DICT_4X4_50")
    parser.add_argument("--id", dest="marker_id", type=int, required=True)
    for name in ("fx", "fy", "cx", "cy"):
        parser.add_argument("--" + name, type=float, required=True)
    parser.add_argument("--depth-scale", type=float, required=True,
                        help="Meters per depth unit (0.001 for millimeters, 1 for meters)")
    args = parser.parse_args()
    try:
        color = cv2.imread(args.color, cv2.IMREAD_COLOR)
        if color is None:
            raise ValueError("Cannot read color image: {}".format(args.color))
        extension = os.path.splitext(args.depth)[1].lower()
        if extension == ".npy":
            depth = np.load(args.depth, allow_pickle=False)
        elif extension == ".png":
            depth = cv2.imread(args.depth, cv2.IMREAD_UNCHANGED)
            if depth is None:
                raise ValueError("Cannot read depth image: {}".format(args.depth))
        else:
            raise ValueError("Depth file must be PNG or NPY")
        result = locate_marker(color, depth, args.dictionary, args.marker_id,
                               args.fx, args.fy, args.cx, args.cy, args.depth_scale)
    except (ValueError, OSError, EOFError, cv2.error) as error:
        parser.exit(2, "{}\n".format(error))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
