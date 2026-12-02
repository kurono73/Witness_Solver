"""Weighted pose fitting from corresponding local and world points."""
from bisect import bisect_left
from itertools import combinations
import numpy as np
from mathutils import Matrix, Vector


def fit_pose(samples, reference_rotation):
    """Return location, rotation, rank state, RMS, and point counts.

    Each sample is (reference offset, observed world point, weight, estimated).
    No scale is fitted. Rank states are 1 (translation), 2 (axis), and 3 (pose).
    """
    if not samples:
        return None
    local, world, weights, estimated = zip(*samples)
    local = np.asarray([tuple(point) for point in local], dtype=float)
    world = np.asarray([tuple(point) for point in world], dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    local_center = weights @ local
    world_center = weights @ world
    reference = local - local_center
    measured = world - world_center
    rotation = reference_rotation.copy()
    state = 1
    if len(samples) >= 3:
        covariance = (reference * weights[:, None]).T @ measured
        left, singular, right = np.linalg.svd(covariance)
        if singular[1] > max(1e-12, singular[0] * 1e-5):
            # Enforce a proper rotation, even for a reflected measurement.
            right[-1] *= 1 if np.linalg.det(right.T @ left.T) > 0 else -1
            rotation = Matrix((right.T @ left.T).tolist()).to_quaternion()
            state = 3
    if state == 1 and len(samples) >= 2:
        best_score = 0.0
        for i, j in combinations(range(len(samples)), 2):
            a = Vector(local[j] - local[i])
            b = Vector(world[j] - world[i])
            score = min(a.length_squared, b.length_squared) * weights[i] * weights[j]
            if score > best_score and min(a.length_squared, b.length_squared) > 1e-12:
                best_score = score
                # The shortest swing preserves the reference twist about the pair.
                rotation = (reference_rotation @ a).rotation_difference(b) @ reference_rotation
                state = 2
    location = Vector(world_center) - rotation @ Vector(local_center)
    residuals = [(location + rotation @ Vector(a) - Vector(b)).length_squared
                 for a, b in zip(local, world)]
    rms = float(np.sqrt(weights @ residuals))
    return location, rotation, state, rms, len(samples), sum(estimated)


def stabilize_rank(poses, samples_by_frame, rank, minimum_anchor_rank):
    trusted = sorted(frame for frame, pose in poses.items()
                     if pose and pose[2] >= minimum_anchor_rank and pose[5] == 0)
    if not trusted:
        return
    for frame, samples in samples_by_frame.items():
        current = poses[frame]
        if not current or current[2] != rank:
            continue
        index = bisect_left(trusted, frame)
        left = trusted[max(0, index-1)]
        right = trusted[min(len(trusted)-1, index)]
        rotation = poses[left][1]
        if right != left:
            rotation = rotation.slerp(poses[right][1], (frame-left)/(right-left))
        poses[frame] = fit_pose(samples, rotation)


def prepare_motion(samples_by_frame, reference_rotation, stabilize, fill_gaps):
    """Resolve ambiguous rotations and bounded gaps without depending on scrub order."""
    poses = {frame: fit_pose(samples, reference_rotation) for frame, samples in samples_by_frame.items()}
    if stabilize:
        # Solve the missing twist of the two-point poses first. They then
        # provide closer rotation anchors for any one-point interval.
        stabilize_rank(poses, samples_by_frame, rank=2, minimum_anchor_rank=3)
        stabilize_rank(poses, samples_by_frame, rank=1, minimum_anchor_rank=2)
    if fill_gaps:
        known = sorted(frame for frame, pose in poses.items() if pose)
        for left, right in zip(known, known[1:]):
            start_pos, start_rot = poses[left][:2]
            end_pos, end_rot = poses[right][:2]
            for frame in range(left+1, right):
                factor = (frame-left)/(right-left)
                poses[frame] = (start_pos.lerp(end_pos, factor), start_rot.slerp(end_rot, factor),
                                4, -1.0, 0, 0)
    return poses
