#!/usr/bin/env python3
"""
Grasp candidates ranked by how far their gripper stays from the world.

A candidate whose gripper (fingers at their current opening, wrist camera, every
collision sphere rigid with the tool frame) touches the world on its legs cannot
plan, whatever the arm does: its legs are checked here, for every candidate in one
batched query and without IK, before any plan. The legs are the tool poses the
grasp planner plans through: the approach pose, the approach -> grasp line and the
grasp -> lift line, sampled.

The clearance is the smallest distance (m) of those spheres to the world on a
candidate's legs, from the planner's own scene collision checker (its obstacles,
enabled or not, are the ones planning sees). That checker sums the cost of every
obstacle within its activation distance, so a distance cannot be read back from
the cost; but the cost is zero exactly when every obstacle is farther than the
activation distance. The clearance is the largest of LEVELS with a zero cost: a
lower bound, exact at the levels. The arm is not checked.
"""

import math

import torch
from curobo._src.geom.collision.buffer_collision import CollisionBuffer
from curobo.types import JointState

# Clearances (m) told apart: a candidate reads as the largest it clears; one that touches
# the world reads as minus its spheres' summed penetration cost.
LEVELS = (0.0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1)
# Samples along each linear leg, its two ends included.
SAMPLES = 9
# A sphere this still relative to the tool frame (m) when every joint moves is rigid with it.
RIGID = 1e-4


def tool_spheres(mp, start_state, frame):
    """The collision spheres rigid with ``frame``, in its frame: [S, 4] (x, y, z, radius).

    Found by moving every planned joint: a sphere that keeps its place in the tool
    frame moves with the tool (gripper links, the locked fingers at their current
    value, a camera on the wrist)."""
    kin = mp.kinematics
    dof = kin.get_dof()
    q0 = start_state.position.reshape(1, -1)[:, :dof].clone()
    q1 = q0 + 0.3
    local = []
    for q in (q0, q1):
        state = mp.compute_kinematics(JointState.from_position(q, joint_names=kin.joint_names))
        spheres = state.robot_spheres.reshape(-1, 4)
        pose = kin.get_link_poses(q.contiguous(), [frame])
        rot = quaternion_matrix(pose.quaternion.reshape(1, 4))[0]
        local.append(torch.cat(
            [(spheres[:, :3] - pose.position.reshape(1, 3)) @ rot, spheres[:, 3:]], dim=1))
    keep = ((local[0][:, :3] - local[1][:, :3]).norm(dim=1) < RIGID) & (local[0][:, 3] > 0)
    return local[0][keep]


def quaternion_matrix(q):
    """[N, 4] w, x, y, z -> [N, 3, 3] rotation matrices."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1).view(-1, 3, 3)


def leg_poses(targets, legs):
    """Tool poses along a candidate's legs: (positions [K, 3], quaternions [K, 4] w, x, y, z).

    ``targets`` maps a leg to its end pose (position, quaternion); ``legs`` names the
    linear legs planned after the approach ("grasp", "lift"). A linear leg keeps the
    orientation of its end pose."""
    positions, quaternions = [targets["approach"][0]], [targets["approach"][1]]
    start = targets["approach"][0]
    for leg in legs:
        end, quaternion = targets[leg]
        for s in [k / (SAMPLES - 1) for k in range(1, SAMPLES)]:
            positions.append([a + s * (b - a) for a, b in zip(start, end)])
            quaternions.append(quaternion)
        start = end
    return positions, quaternions


def clearance(mp, spheres, positions, quaternions):
    """Clearance (m) of ``spheres`` [S, 4] (tool frame) from the world, per candidate,
    over its tool poses (positions [G, K, 3], quaternions [G, K, 4]); returns [G]: the
    largest of LEVELS no sphere comes within, or minus the penetration cost when one
    touches the world."""
    g, k = positions.shape[:2]
    rot = quaternion_matrix(quaternions.reshape(-1, 4)).view(g, k, 3, 3)
    centres = torch.einsum("gkij,sj->gksi", rot, spheres[:, :3]) + positions.unsqueeze(2)
    query = torch.cat([centres, spheres[:, 3].expand(g, k, -1).unsqueeze(-1)], dim=-1)
    query = query.reshape(1, g * k, -1, 4).contiguous()
    device_cfg = mp.kinematics.device_cfg
    checker = mp.scene_collision_checker
    buffer = CollisionBuffer.from_shape(query.shape, device_cfg)
    result = None
    for level in LEVELS:
        # An activation of 0 would divide by zero in the cost: a micrometre stands for it.
        cost = checker.get_sphere_distance_raw(
            query, buffer, device_cfg.to_device([1.0]), device_cfg.to_device([max(level, 1e-6)]))
        worst = cost.view(g, -1).amax(dim=1)
        if result is None:
            result = torch.where(worst > 0, -worst, torch.zeros_like(worst))
        else:
            result = torch.where((worst == 0) & (result >= 0), torch.full_like(worst, level), result)
    return result


def rank(mp, start_state, frame_targets, legs, min_clearance):
    """Candidates whose gripper clears the world by at least ``min_clearance``, the
    clearest first, and every candidate's clearance.

    ``frame_targets`` maps each grasping frame to its candidates' leg end poses (one
    dict per candidate, as GraspPlanner._targets gives); a candidate's clearance is the
    smallest over its frames. Returns (indices, clearances [G] list)."""
    clearances = None
    for frame, targets in frame_targets.items():
        spheres = tool_spheres(mp, start_state, frame)
        poses = [leg_poses(t, legs) for t in targets]
        device, dtype = spheres.device, spheres.dtype
        positions = torch.tensor([p for p, _ in poses], device=device, dtype=dtype)
        quaternions = torch.tensor([q for _, q in poses], device=device, dtype=dtype)
        c = clearance(mp, spheres, positions, quaternions)
        clearances = c if clearances is None else torch.minimum(clearances, c)
    values = clearances.tolist()
    order = sorted(range(len(values)), key=lambda i: -values[i])
    return [i for i in order if values[i] >= min_clearance and math.isfinite(values[i])], values
