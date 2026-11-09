"""IK seeds of minimal_motion (planners/minimal_motion.py): the joints of an arm that holds start at its pose."""

import importlib.util
from pathlib import Path

import pytest
import torch

pytest.importorskip("curobo")
# Loaded on its own: the planners package imports the ROS interfaces.
_spec = importlib.util.spec_from_file_location(
    "minimal_motion", Path(__file__).parents[1] / "curobo_ros" / "planners" / "minimal_motion.py")
minimal_motion = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(minimal_motion)

LOW = torch.tensor([-6.283, -1.222, -6.283, -1.222])
HIGH = torch.tensor([6.283, 3.142, 6.283, 3.142])
START = torch.tensor([[-5.467, 1.479, 0.5, 0.2]])


def test_without_hold_the_random_seeds_are_curobos():
    spread, near = minimal_motion.ik_seeds(START, LOW, HIGH, 8)
    assert spread is None
    assert near.shape == (1, 8, 4)
    assert torch.equal(near[0, 0], START[0])
    assert ((near >= LOW) & (near <= HIGH)).all()


def test_holding_joints_start_at_their_pose_in_both_seed_sets():
    spread, near = minimal_motion.ik_seeds(START, LOW, HIGH, 8, hold=[0, 1])
    for seeds in (spread, near):
        assert seeds.shape == (1, 8, 4)
        assert torch.equal(seeds[0, :, :2], START[:, :2].expand(8, 2))
        assert ((seeds >= LOW) & (seeds <= HIGH)).all()
    # the moving joints of the random set spread over their range
    assert float(spread[0, :, 2:].std(dim=0).min()) > 0.5
