"""plan(..., stop=...) of the grasp planner: a canceled or out-of-budget goal stops at its next check."""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("curobo")
try:
    import curobo_msgs.action  # noqa: F401
except ImportError:  # unit test without the ROS interfaces built
    _action = types.ModuleType("curobo_msgs.action")
    _action.GraspPlan = SimpleNamespace(Feedback=SimpleNamespace)
    sys.modules["curobo_msgs"] = types.ModuleType("curobo_msgs")
    sys.modules["curobo_msgs.action"] = _action
# The planners package without its __init__ (it imports the ROS node).
_planners = types.ModuleType("curobo_ros.planners")
_planners.__path__ = [str(Path(__file__).parents[1] / "curobo_ros" / "planners")]
sys.modules.setdefault("curobo_ros.planners", _planners)
from curobo_ros.planners import grasp_planner  # noqa: E402

PARAMS = {"grasp_max_attempts": 3, "pose_goal_selection": "minimal_motion", "max_attempts": 1}


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, m):
        self.lines.append(m)

    warn = warning = error = info


def _planner():
    log = _Log()
    node = SimpleNamespace(
        motion_planner=SimpleNamespace(tool_frames=["tool"]), get_logger=lambda: log,
        has_parameter=lambda n: n in PARAMS, get_parameter=lambda n: SimpleNamespace(value=PARAMS[n]))
    return grasp_planner.GraspPlanner(node, SimpleNamespace(max_goalset=40))


def _goal():
    return SimpleNamespace(grasp_candidates=[object(), object()], hold_tool_frames=[], grasp_tool_frames=[],
                           time_dilation_factor=1.0)


def test_a_stop_before_planning_returns_no_legs_with_its_reason():
    gp = _planner()
    gp._plan_minimal_motion = lambda *a: pytest.fail("planned after the stop")
    legs, index, message = gp.plan(None, _goal(), stop=lambda: "goal canceled")
    assert legs is None and index == -1
    assert message == "Grasp planning stopped: goal canceled"
    assert gp._stop is None


def test_no_stop_plans_as_before():
    gp = _planner()
    calls = []

    def attempt(*a):
        calls.append(1)
        return SimpleNamespace(success=torch.tensor([False]), status="no plan")
    gp._plan_minimal_motion = attempt
    legs, _, message = gp.plan(None, _goal(), stop=lambda: None)
    assert legs is None and len(calls) == 3 and "after 3 attempt(s)" in message


def test_approach_solutions_stop_between_tries():
    gp = _planner()
    gp._timing = {"ik": 0.0, "tries": 0}
    solutions = torch.zeros(3, 2)
    distance = torch.tensor([0.1, 0.2, 0.3])
    reasons = iter([None, None, None, "planning_time_budget 55 s spent"])
    gp._stop = lambda: next(reasons)
    tried = []
    with pytest.raises(grasp_planner.Stopped, match="budget"):
        for t, g, *_ in gp._attempts([0, 1], lambda g: (solutions, distance, distance), 0.0, []):
            tried.append((t, g))
    # two IK solves checked, then the first try; the stop comes before the second
    assert tried == [(1, 0)]


def test_execution_stops_the_robot_on_cancel():
    gp = _planner()
    stopped = []
    robot = SimpleNamespace(set_command=lambda *a: None, send_trajectrory=lambda: None,
                            get_progression=lambda: 0.0, stop_robot=lambda: stopped.append(1))
    handle = SimpleNamespace(is_active=True, is_cancel_requested=True, publish_feedback=lambda fb: None)
    q = torch.zeros(2, 3)
    assert gp._stream(robot, ["a", "b", "c"], q, None, handle, "GRASP", 0, 3) is False
    assert stopped == [1]
