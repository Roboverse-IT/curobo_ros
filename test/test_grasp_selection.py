"""Grasp selection (planners/grasp_selection.py) against cuRobo's scene collision checker."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# Loaded on its own: the planners package imports the ROS interfaces.
_spec = importlib.util.spec_from_file_location(
    "grasp_selection", Path(__file__).parents[1] / "curobo_ros" / "planners" / "grasp_selection.py")
grasp_selection = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grasp_selection)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="cuRobo's collision checker needs CUDA")


def test_leg_poses_sample_the_lines():
    targets = {"approach": ([0.0, 0.0, 0.3], [1.0, 0.0, 0.0, 0.0]),
               "grasp": ([0.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.0]),
               "lift": ([0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0])}
    positions, quaternions = grasp_selection.leg_poses(targets, ["grasp", "lift"])
    assert len(positions) == 1 + 2 * (grasp_selection.SAMPLES - 1)
    assert positions[grasp_selection.SAMPLES - 1] == pytest.approx([0.0, 0.0, 0.1])
    assert positions[-1] == pytest.approx([0.0, 0.0, 0.5])
    assert quaternions[-1] == [0.0, 1.0, 0.0, 0.0]
    assert grasp_selection.leg_poses(targets, []) == ([[0.0, 0.0, 0.3]], [[1.0, 0.0, 0.0, 0.0]])


def _checker(cuboids):
    from curobo._src.geom.collision.collision_scene import SceneCollisionCfg, create_scene_collision
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo.scene import Scene

    device_cfg = DeviceCfg()
    checker = create_scene_collision(SceneCollisionCfg(
        scene_model=Scene.create({"cuboid": cuboids}), device_cfg=device_cfg, cache={"cuboid": 4}))
    return SimpleNamespace(kinematics=SimpleNamespace(device_cfg=device_cfg), scene_collision_checker=checker)


@cuda
def test_clearance_of_a_gripper_over_a_table():
    # A table top at z <= 0.
    mp = _checker({"table": {"dims": [1.0, 1.0, 0.2], "pose": [0, 0, -0.1, 1, 0, 0, 0]}})
    t = mp.kinematics.device_cfg.as_torch_dict()
    # Two 1 cm spheres 0.1 m down the tool z (a fingertip pair), tool pointing down (180 deg about x).
    spheres = torch.tensor([[0.02, 0.0, 0.1, 0.01], [-0.02, 0.0, 0.1, 0.01]], **t)
    down = [0.0, 1.0, 0.0, 0.0]
    heights = [0.151, 0.131, 0.1135, 0.105]    # fingertips 41, 21, 3.5 and -5 mm off the table
    positions = torch.tensor([[[0.0, 0.0, h]] for h in heights], **t)
    quaternions = torch.tensor([[down] for _ in heights], **t)
    c = grasp_selection.clearance(mp, spheres, positions, quaternions).tolist()
    assert c[:3] == pytest.approx([0.03, 0.02, 0.002])
    assert c[3] < 0


@cuda
def test_clearance_between_two_walls_is_not_summed():
    # Walls 9 mm and 12 mm from a sphere's surface on either side: cuRobo sums their costs.
    mp = _checker({"a": {"dims": [0.02, 1.0, 1.0], "pose": [-0.029, 0, 0, 1, 0, 0, 0]},
                   "b": {"dims": [0.02, 1.0, 1.0], "pose": [0.032, 0, 0, 1, 0, 0, 0]}})
    t = mp.kinematics.device_cfg.as_torch_dict()
    spheres = torch.tensor([[0.0, 0.0, 0.0, 0.01]], **t)
    c = grasp_selection.clearance(mp, spheres, torch.zeros((1, 1, 3), **t),
                                  torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], **t)).tolist()
    assert c == pytest.approx([0.005])
