"""Weighted ray intersection. No dependency beyond Blender's bundled NumPy."""
import math
import numpy as np
from bisect import bisect_right
from typing import NamedTuple


class DepthCurve(NamedTuple):
    frames: tuple
    depths: tuple
    tangents: tuple


def prepare_depth_curve(samples):
    pairs = tuple(samples)
    if not pairs:
        return DepthCurve((), (), ())
    frames, depths = zip(*pairs)
    if len(frames) == 1:
        return DepthCurve(frames, depths, (0.0,))
    intervals = [right - left for left, right in zip(frames, frames[1:])]
    slopes = [(depths[i+1] - depths[i]) / h for i, h in enumerate(intervals)]
    tangents = [slopes[0]]
    for i in range(1, len(slopes)):
        left, right = slopes[i-1], slopes[i]
        if left * right <= 0:
            tangents.append(0.0)
        else:
            a = 2 * intervals[i] + intervals[i-1]
            b = intervals[i] + 2 * intervals[i-1]
            tangents.append((a+b) / (a/left+b/right))
    tangents.append(slopes[-1])
    return DepthCurve(frames, depths, tuple(tangents))


def interpolate_depth(samples, frame):
    """Shape-preserving cubic depth interpolation; hold at unbounded ends."""
    frames, depths, tangents = samples if isinstance(samples, DepthCurve) else prepare_depth_curve(samples)
    if not frames:
        return None
    if frame <= frames[0]:
        return depths[0]
    if frame >= frames[-1]:
        return depths[-1]
    index = bisect_right(frames, frame) - 1
    h = frames[index+1] - frames[index]
    t = (frame-frames[index])/h
    value = ((2*t**3-3*t*t+1)*depths[index] + (t**3-2*t*t+t)*h*tangents[index]
             + (-2*t**3+3*t*t)*depths[index+1] + (t**3-t*t)*h*tangents[index+1])
    return max(1e-8, value)


def intersect_rays(rays, min_angle=1.0, max_error=0.0, anchor=None):
    """Return (point, RMS distance, maximum crossing angle) or raise ValueError.

    rays: (world origin, normalized world direction, positive weight).
    Distances and thresholds use scene world units, not pixels.
    """
    if len(rays) < 2:
        raise ValueError("Need at least two valid camera views")
    origins = np.asarray([tuple(r[0]) for r in rays], dtype=float)
    directions = np.asarray([tuple(r[1]) for r in rays], dtype=float)
    weights = np.asarray([r[2] for r in rays], dtype=float)
    if not (np.isfinite(origins).all() and np.isfinite(directions).all()
            and np.isfinite(weights).all() and (weights > 0).all()):
        raise ValueError("Invalid ray data")
    norms = np.linalg.norm(directions, axis=1)
    if (norms < 1e-12).any():
        raise ValueError("Zero-length ray")
    directions /= norms[:, None]
    cosines = np.abs(directions @ directions.T)
    crossing = cosines[anchor] if anchor is not None else cosines
    angle = math.degrees(math.acos(float(np.clip(crossing.min(), 0, 1))))
    if angle < min_angle:
        raise ValueError("Camera rays are nearly parallel")
    projectors = np.eye(3)[None, :, :] - directions[:, :, None] * directions[:, None, :]
    weights /= weights.max()
    if anchor is None:
        matrix = np.einsum('n,nij->ij', weights, projectors)
        rhs = np.einsum('n,nij,nj->i', weights, projectors, origins)
        if np.linalg.cond(matrix) > 1e10:
            raise ValueError("Unstable camera geometry")
        point = np.linalg.solve(matrix, rhs)
    else:
        origin, axis = origins[anchor], directions[anchor]
        support = weights.copy()
        support[anchor] = 0
        projected = projectors @ axis
        denominator = np.einsum('n,ni,ni->', support, projected, projected)
        if denominator <= 1e-12 * support.sum():
            raise ValueError("Unstable main camera depth")
        depth = np.einsum('n,ni,ni->', support, projected, origins - origin) / denominator
        point = origin + depth * axis
    delta = point - origins
    if (np.einsum('ni,ni->n', delta, directions) <= 1e-8).any():
        raise ValueError("Intersection is behind a camera")
    distances = np.linalg.norm(np.cross(delta, directions), axis=1)
    error = float(np.sqrt(np.average(distances ** 2, weights=weights)))
    if max_error > 0 and error > max_error:
        raise ValueError(f"Ray RMS {error:.5g} exceeds limit")
    return point, error, angle
