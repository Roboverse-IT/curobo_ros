"""
Scene profiles: plan on a reduced copy of the static world, check the plan on the full one.

The planner's cost on a Jetson follows the cuboids its collision cache allocates, used or
not. A cell whose static world has many cuboids (bins, each one five walls) can be planned
on a profile instead: the world file's cuboids are swapped for a planning world (the cell's
simplified scene) in which only the groups the request works in (the bins it picks from or
releases into) keep their cuboids and every other group is one cube, its envelope, which
covers every cuboid of the group. The planner is built with the profile's cache, smaller than
the full world's.

Per request: the operative groups are those a selection point falls in (a group's envelope
grown by ``selection.margin_m``, and ``selection.up_m`` above it): the spheres of the links
``selection.links`` (grippers, held objects) at the start and at a joint goal, and the
request's target points (pose goals, grasp candidates). The profile is loaded with one world
update; obstacles added at runtime (add_object) are kept as they are. A planned trajectory is
then checked against every cuboid of the full world, sphere by sphere, exactly: a trajectory
that comes closer than 0 to one is refused, never returned.

The file (YAML, written by the deployment for its cell):

    collision_cache_cuboid: 44         # the profile planner's cuboid cache
    replaces: [<name>, ...]            # the world file's cuboids the profiles stand for
    planning_world:                    # cuRobo world: the cuboids profiles are made of
      cuboid: {<name>: {dims: [x, y, z], pose: [x, y, z, qw, qx, qy, qz]}}
    groups:                            # regex over planning_world names
      <group>: {pattern: "^Box_0_", operable: true}
    selection: {links: "robotiq|attached_object", margin_m: 0.05, up_m: 0.30}

Operative groups beyond what the cache holds are cubes (logged), the ones found first kept:
the targets', then the start's, then the goal's.
"""

import re

import numpy as np
import torch
import yaml
from curobo.scene import Cuboid, Scene
from curobo.types import JointState


def _rotation(q_wxyz):
    w, x, y, z = (float(v) for v in q_wxyz)
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _corners(dims, pose):
    signs = np.array([[sx, sy, sz] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (-0.5, 0.5)])
    return np.asarray(pose[:3], float) + (signs * np.asarray(dims, float)) @ _rotation(pose[3:7]).T


class SceneProfiles:
    """The profiles of one cell, from its file (see the module docstring)."""

    def __init__(self, path):
        with open(path, encoding='utf-8') as stream:
            cfg = yaml.safe_load(stream)
        self.path = path
        self.cache_cuboid = int(cfg['collision_cache_cuboid'])
        self.replaces = set(cfg['replaces'])
        sel = cfg['selection']
        self.links_pattern = sel['links']
        self.margin = float(sel['margin_m'])
        self.up = float(sel['up_m'])
        world = cfg['planning_world']['cuboid']
        self._cuboids = {n: Cuboid(name=n, pose=[float(v) for v in c['pose']],
                                   dims=[float(v) for v in c['dims']]) for n, c in world.items()}
        grouped = set()
        self.groups = {}   # name -> {names, operable, envelope [2, 3], cube}
        for g, spec in cfg['groups'].items():
            names = [n for n in world if re.search(spec['pattern'], n)]
            if not names:
                raise ValueError(f"{path}: group {g}: no planning_world cuboid matches {spec['pattern']}")
            if grouped & set(names):
                raise ValueError(f"{path}: group {g} shares cuboids with another group")
            grouped |= set(names)
            corners = np.concatenate([_corners(world[n]['dims'], world[n]['pose']) for n in names])
            lo, hi = corners.min(0), corners.max(0)
            self.groups[g] = {
                'names': names, 'operable': bool(spec.get('operable', True)),
                'envelope': np.array([lo, hi]),
                'cube': Cuboid(name=f'profile_cube_{g}', pose=[*((lo + hi) / 2).tolist(), 1.0, 0.0, 0.0, 0.0],
                               dims=(hi - lo).tolist())}
        self.fixed = [n for n in world if n not in grouped]
        if len(self.fixed) + len(self.groups) > self.cache_cuboid:
            raise ValueError(f"{path}: {len(self.fixed)} fixed cuboids and {len(self.groups)} group "
                             f"cubes exceed collision_cache_cuboid {self.cache_cuboid}")
        self._sphere_index = None

    # ---------------------------------------------------------------- world
    def applies(self, obstacle_manager):
        """Whether the static world is still the one the profiles stand for: the world file's
        cuboids (the ones not added at runtime) are exactly ``replaces``."""
        added = set(obstacle_manager.obstacle_names)
        static = {c.name for c in obstacle_manager.get_scene().cuboid if c.name not in added}
        return static == self.replaces

    def scene(self, obstacle_manager, operative, voxel=None):
        """The profile of ``operative`` (group names, in priority order) plus what was added at
        runtime and the perception layer ``voxel`` (None: none); returns (Scene, the operative
        groups kept). Raises when the cuboids added at runtime leave no room in the cache."""
        added = set(obstacle_manager.obstacle_names)
        full = obstacle_manager.get_scene()
        extra = [c for c in full.cuboid if c.name in added]
        room = self.cache_cuboid - len(self.fixed) - len(self.groups) - len(extra)
        if room < 0:
            raise ValueError(
                f"scene profiles: {len(extra)} cuboids added at runtime ({[c.name for c in extra]}) "
                f"do not fit the profile cache of {self.cache_cuboid}")
        kept = []
        for g in operative:
            need = len(self.groups[g]['names']) - 1
            if need <= room:
                kept.append(g)
                room -= need
        cuboids = [self._cuboids[n] for n in self.fixed]
        for g, group in self.groups.items():
            if g in kept:
                cuboids += [self._cuboids[n] for n in group['names']]
            else:
                cuboids.append(group['cube'])
        layers = {'voxel': voxel} if voxel else {}
        return Scene(cuboid=cuboids + extra, mesh=list(full.mesh or []), sphere=list(full.sphere or []),
                     capsule=list(full.capsule or []), cylinder=list(full.cylinder or []),
                     **layers), kept

    def default_scene(self, obstacle_manager):
        """The profile with no operative group (every group a cube)."""
        return self.scene(obstacle_manager, [])[0]

    # ---------------------------------------------------------------- selection
    def _selection_spheres(self, kinematics, qs):
        """Spheres [n, 4] of the selection links at the configurations ``qs`` [k, dof]."""
        kc = kinematics.kinematics_config
        if self._sphere_index is None:
            idx = []
            for name in kc.link_name_to_idx_map:
                if re.search(self.links_pattern, name):
                    try:
                        idx += kc.get_sphere_index_from_link_name(name).view(-1).tolist()
                    except Exception:  # a link without spheres
                        pass
            self._sphere_index = torch.tensor(sorted(set(idx)), dtype=torch.long)
        # Each configuration a list or a tensor (the node's start state is one).
        q = torch.stack([torch.as_tensor(x, dtype=torch.float32, device=kc.link_spheres.device).reshape(-1)
                         for x in qs])
        state = kinematics.compute_kinematics(
            JointState.from_position(q, joint_names=list(kinematics.joint_names)))
        s = state.robot_spheres.view(q.shape[0], -1, 4)[:, self._sphere_index.to(q.device)].reshape(-1, 4)
        return s[s[:, 3] > 0].cpu().numpy()

    def select(self, points):
        """Operable groups (file order) a point [x, y, z, radius] falls in."""
        pts = np.asarray(points, float).reshape(-1, 4)
        out = []
        for g, group in self.groups.items():
            if not group['operable'] or not len(pts):
                continue
            lo, hi = group['envelope'].copy()
            lo = lo - self.margin
            hi = hi + np.array([self.margin, self.margin, self.up])
            r = pts[:, 3:4]
            if np.any(np.all((pts[:, :3] >= lo - r) & (pts[:, :3] <= hi + r), axis=1)):
                out.append(g)
        return out

    def operative(self, kinematics, start_q, goal_q=None, targets=()):
        """Operative groups of a request, in priority order: the target points' (pose goals,
        grasp candidates), the start's, the joint goal's."""
        order = []
        if len(targets):
            order += self.select([list(map(float, t[:3])) + [0.0] for t in targets])
        order += self.select(self._selection_spheres(kinematics, [start_q]))
        if goal_q is not None:
            order += self.select(self._selection_spheres(kinematics, [goal_q]))
        return list(dict.fromkeys(order))

    # ---------------------------------------------------------------- validation
    def validate(self, kinematics, positions, obstacle_manager, off=(), ignore_links=()):
        """Smallest clearance (m) of the robot's spheres (held objects included) along
        ``positions`` [T, dof] to the full world's cuboids, and the nearest one's name.
        ``off``: obstacle names switched off (attached, disabled); ``ignore_links``: links
        whose spheres are left out."""
        boxes = [c for c in obstacle_manager.get_scene().cuboid if c.name not in set(off)]
        if not boxes:
            return float('inf'), ''
        kc = kinematics.kinematics_config
        device = kc.link_spheres.device
        q = torch.as_tensor(positions, dtype=torch.float32, device=device).view(
            -1, len(kinematics.joint_names))
        state = kinematics.compute_kinematics(
            JointState.from_position(q, joint_names=list(kinematics.joint_names)))
        s = state.robot_spheres.view(q.shape[0], -1, 4)
        keep = s[0, :, 3] > 0
        for link in ignore_links:
            keep[kc.get_sphere_index_from_link_name(link).view(-1).to(keep.device)] = False
        s = s[:, keep, :]
        c = torch.tensor(np.array([b.pose[:3] for b in boxes]), dtype=torch.float32, device=device)
        rot = torch.tensor(np.array([_rotation(b.pose[3:7]) for b in boxes]), dtype=torch.float32,
                           device=device)
        half = torch.tensor(np.array([b.dims for b in boxes]) / 2.0, dtype=torch.float32, device=device)
        best, nearest = float('inf'), ''
        for k in range(0, s.shape[0], 64):   # bounded memory: [64, spheres, boxes, 3]
            p = s[k:k + 64, :, None, :3] - c[None, None]
            local = torch.einsum('tnoi,oij->tnoj', p, rot)
            d = local.abs() - half[None, None]
            clear = (torch.linalg.norm(torch.clamp(d, min=0.0), dim=-1)
                     + torch.clamp(d.max(dim=-1).values, max=0.0) - s[k:k + 64, :, None, 3])
            m = float(clear.min())
            if m < best:
                best = m
                nearest = boxes[int(torch.argmin(clear.min(dim=0).values.min(dim=0).values))].name
        return best, nearest
