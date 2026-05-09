import cv2
import numpy as np


def mask_to_polygon(mask, simplify_tolerance=1.5):
    """Convert a binary mask (H, W) to a list of (x, y) pixel coordinates.

    Returns the largest contour, optionally simplified.
    The polygon is always closed (first == last point).
    """
    mask_u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_TC89_L1)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)

    if simplify_tolerance > 0:
        largest = cv2.approxPolyDP(largest, simplify_tolerance, True)

    polygon = [(int(pt[0][0]), int(pt[0][1])) for pt in largest]
    if polygon and polygon[0] != polygon[-1]:
        polygon.append(polygon[0])
    return polygon


def smooth_polygon(polygon, window=3):
    """Simple moving-average smoothing on a closed polygon."""
    if len(polygon) < window + 2:
        return polygon
    coords = np.array(polygon[:-1], dtype=np.float64)
    n = len(coords)
    smoothed = np.zeros_like(coords)
    half = window // 2
    for i in range(n):
        indices = [(i + j) % n for j in range(-half, half + 1)]
        smoothed[i] = coords[indices].mean(axis=0)
    result = [(int(round(x)), int(round(y))) for x, y in smoothed]
    result.append(result[0])
    return result
