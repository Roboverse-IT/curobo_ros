"""Scene profiles (core/scene_profiles.py): which groups a request works in, the profile built
from them within the cache, and the exact check of a trajectory on the full world."""

from types import SimpleNamespace

import pytest
import torch
import yaml

pytest.importorskip("curobo")
from curobo.scene import Cuboid, Scene  # noqa: E402
from curobo_ros.core.scene_profiles import SceneProfiles  # noqa: E402

IDENTITY = [1.0, 0.0, 0.0, 0.0]
# Two bins of two walls each and a floor; bin_b sits over bin_a's row, not operable.
PLANNING_WORLD = {
    "floor": {"dims": [4.0, 4.0, 0.02], "pose": [0.0, 0.0, -0.01] + IDENTITY},
    "bin_a_left": {"dims": [0.02, 0.3, 0.2], "pose": [1.0, -0.15, 0.1] + IDENTITY},
    "bin_a_right": {"dims": [0.02, 0.3, 0.2], "pose": [1.3, -0.15, 0.1] + IDENTITY},
    "bin_b_left": {"dims": [0.02, 0.3, 0.2], "pose": [1.0, 0.5, 0.1] + IDENTITY},
    "bin_b_right": {"dims": [0.02, 0.3, 0.2], "pose": [1.3, 0.5, 0.1] + IDENTITY},
    "top_left": {"dims": [0.02, 0.3, 0.2], "pose": [1.0, -0.15, 0.6] + IDENTITY},
    "top_right": {"dims": [0.02, 0.3, 0.2], "pose": [1.3, -0.15, 0.6] + IDENTITY},
}


def _profiles(tmp_path, cache=6, links="gripper"):
    path = tmp_path / "profiles.yaml"
    path.write_text(yaml.safe_dump({
        "collision_cache_cuboid": cache,
        "replaces": ["floor", "bin_a_wall_1", "bin_a_wall_2", "bin_a_wall_3"],
        "planning_world": {"cuboid": PLANNING_WORLD},
        "groups": {"bin_a": {"pattern": "^bin_a_"}, "bin_b": {"pattern": "^bin_b_"},
                   "top": {"pattern": "^top_", "operable": False}},
        "selection": {"links": links, "margin_m": 0.05, "up_m": 0.3},
    }))
    return SceneProfiles(str(path))


def _world(names, added=()):
    """An obstacle manager whose world file holds cuboids `names`, plus `added` at runtime."""
    cuboids = [Cuboid(name=n, pose=[1.15, -0.15, 0.1] + IDENTITY, dims=[0.3, 0.3, 0.2])
               for n in list(names) + list(added)]
    return SimpleNamespace(obstacle_names=list(added), get_scene=lambda: Scene(cuboid=cuboids))


FULL = ["floor", "bin_a_wall_1", "bin_a_wall_2", "bin_a_wall_3"]


def test_an_operative_group_keeps_its_cuboids_the_others_are_one_cube(tmp_path):
    profiles = _profiles(tmp_path)
    scene, kept = profiles.scene(_world(FULL, added=["box_on_the_table"]), ["bin_a"])
    names = [c.name for c in scene.cuboid]
    assert kept == ["bin_a"]
    assert names == ["floor", "bin_a_left", "bin_a_right", "profile_cube_bin_b", "profile_cube_top",
                     "box_on_the_table"]
    cube = scene.cuboid[3]
    # The cube covers both walls of bin_b: x 0.99..1.31, y 0.35..0.65, z 0..0.2.
    assert cube.pose[:3] == pytest.approx([1.15, 0.5, 0.1])
    assert cube.dims == pytest.approx([0.32, 0.3, 0.2])


def test_operative_groups_past_the_cache_are_cubes_the_first_ones_kept(tmp_path):
    profiles = _profiles(tmp_path, cache=5)
    scene, kept = profiles.scene(_world(FULL), ["bin_b", "bin_a"])
    assert kept == ["bin_b"]
    assert len(scene.cuboid) == 5


def test_cuboids_added_at_runtime_past_the_cache_are_refused(tmp_path):
    profiles = _profiles(tmp_path, cache=6)
    with pytest.raises(ValueError, match="do not fit the profile cache of 6"):
        profiles.scene(_world(FULL, added=["box_1", "box_2", "box_3", "box_4"]), [])


def test_selection_is_within_the_margin_or_above_an_operable_group(tmp_path):
    profiles = _profiles(tmp_path)
    assert profiles.select([[1.15, -0.15, 0.45, 0.0]]) == ["bin_a"]          # 25 cm above bin_a
    assert profiles.select([[1.15, -0.15, 0.55, 0.0]]) == []                 # 35 cm above: none
    assert profiles.select([[0.93, 0.5, 0.1, 0.03]]) == ["bin_b"]            # 4 cm out, radius 3 cm
    assert profiles.select([[1.15, -0.15, 0.6, 0.0]]) == []                  # inside `top`: not operable


def test_profiles_apply_only_to_the_world_they_stand_for(tmp_path):
    profiles = _profiles(tmp_path)
    assert profiles.applies(_world(FULL, added=["box_on_the_table"]))
    assert not profiles.applies(_world(["floor", "cart"]))


class _Kinematics:
    """Link "hand": one sphere of radius 0.1 at (q, 0, 0.1), the joint moves it along x; link
    "finger": one of radius 0.1 at (q + 0.1, 0, 0.1)."""

    joint_names = ["x"]
    kinematics_config = SimpleNamespace(
        link_spheres=torch.zeros(2, 4), link_name_to_idx_map={"hand": 0, "finger": 1},
        get_sphere_index_from_link_name=lambda link: torch.tensor([{"hand": 0, "finger": 1}[link]]))

    def compute_kinematics(self, state):
        q = state.position.view(-1, 1)
        hand = torch.cat([q, torch.zeros_like(q), torch.full_like(q, 0.1), torch.full_like(q, 0.1)], 1)
        finger = hand + torch.tensor([0.1, 0.0, 0.0, 0.0])
        return SimpleNamespace(robot_spheres=torch.stack([hand, finger], 1))


def test_a_trajectory_is_measured_against_every_full_world_cuboid(tmp_path):
    profiles = _profiles(tmp_path)
    world = _world(FULL)   # every cuboid: x 1.0..1.3; the finger is 0.1 ahead of the hand
    clear, nearest = profiles.validate(_Kinematics(), torch.tensor([[0.0], [0.5], [0.75]]), world)
    assert clear == pytest.approx(0.05, abs=1e-5) and nearest in FULL
    clear, _ = profiles.validate(_Kinematics(), torch.tensor([[0.0], [0.85]]), world)
    assert clear == pytest.approx(-0.05, abs=1e-5)
    # The finger left out (grasp contact): the hand alone, 0.05 clear.
    clear, _ = profiles.validate(_Kinematics(), torch.tensor([[0.85]]), world, ignore_links=["finger"])
    assert clear == pytest.approx(0.05, abs=1e-5)
    # Switched off (attached, disabled): not checked.
    clear, _ = profiles.validate(_Kinematics(), torch.tensor([[0.95]]), world, off=FULL)
    assert clear == float("inf")


def test_the_start_and_goal_select_by_their_link_spheres_as_lists_or_tensors(tmp_path):
    profiles = _profiles(tmp_path, links="finger")
    # The finger at x 1.15 (y 0, z 0.1): in bin_a's envelope grown by the margin; the hand is not checked.
    assert profiles.operative(_Kinematics(), torch.tensor([1.05])) == ["bin_a"]
    assert profiles.operative(_Kinematics(), [0.0], goal_q=[1.05]) == ["bin_a"]
    assert profiles.operative(_Kinematics(), torch.tensor([0.0]), targets=[[1.15, 0.5, 0.1]]) == ["bin_b"]
