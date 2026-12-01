"""attach(..., spheres=...) of the attachment services: given spheres are placed at the
payload's pose and attached as they are, nothing is fitted."""

import contextlib
import math
import sys
import types
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("curobo")
try:
    import curobo_msgs.srv  # noqa: F401
except ImportError:  # unit test without the ROS interfaces built
    _srv = types.ModuleType("curobo_msgs.srv")
    _srv.AttachObject = SimpleNamespace(Request=SimpleNamespace(FIT_SURFACE=1, FIT_VOXEL=2, FIT_MORPHIT=3))
    _srv.RemoveObject = object
    sys.modules["curobo_msgs"] = types.ModuleType("curobo_msgs")
    sys.modules["curobo_msgs.srv"] = _srv
for _name, _attrs in (("std_srvs.srv", {"Trigger": object}),
                      ("visualization_msgs.msg", {"Marker": object, "MarkerArray": object}),
                      ("rclpy.qos", {"DurabilityPolicy": SimpleNamespace(TRANSIENT_LOCAL=1),
                                     "QoSProfile": object})):
    try:
        __import__(_name)
    except ImportError:  # without the ROS message packages: the services' types are not used here
        sys.modules[_name.split(".")[0]] = types.ModuleType(_name.split(".")[0])
        sys.modules[_name] = SimpleNamespace(**_attrs)
from curobo.scene import Cuboid  # noqa: E402
from curobo_ros.core.attachment_services import AttachmentServices  # noqa: E402

LINK = "attached_object_left"


class _Manager:
    """The attachment manager's calls attach() makes, with a link of `slots` spheres."""

    def __init__(self, slots):
        self.slots = slots
        self.updated = None
        self.fitted = False
        self.kinematics_params = SimpleNamespace(
            get_sphere_index_from_link_name=lambda link: torch.arange(slots),
            get_link_spheres=lambda link: torch.zeros(slots, 4))
        self._kinematics = None

    def fit_spheres(self, obstacles, num_spheres, **_):
        self.fitted = True
        return torch.zeros(num_spheres, 4)

    def update(self, spheres, state, link_name):
        self.updated = (spheres, link_name)


def _services(slots=32):
    am = _Manager(slots)
    log = SimpleNamespace(info=lambda m: None, warn=lambda m: None, error=lambda m: None)
    node = SimpleNamespace(gpu_lock=contextlib.nullcontext(), get_logger=lambda: log)
    services = AttachmentServices.__new__(AttachmentServices)
    services.node = node
    services.config_wrapper = SimpleNamespace(
        obstacle_manager=SimpleNamespace(obstacle_names=[]),
        kin_model=SimpleNamespace(kinematics_config=SimpleNamespace(update_link_spheres=lambda *a: None)))
    services._attached, services._sphere_frames = {}, {}
    services._has_attach_link = lambda link: True
    services._attachment_manager = lambda: am
    # The world frame is the link frame here: what reaches update() is the placed spheres.
    services._to_link_frame = lambda kin, state, link, spheres: spheres
    services._apply_to_solvers = lambda name: None
    services._spheres_for_viz = lambda am, link: (link, [])
    services._publish_attached_spheres = lambda: None
    return services, am


def test_given_spheres_are_placed_at_the_payload_pose_and_not_fitted():
    services, am = _services()
    # Turned 90 deg about z and moved: the object's +x is the world's +y.
    q = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    payload = Cuboid(name="payload@" + LINK, pose=[1.0, 2.0, 3.0] + q, dims=[0.1, 0.1, 0.1])
    services.attach("payload@" + LINK, None, link=LINK, obstacle=payload,
                    spheres=[[0.1, 0.0, 0.0, 0.02], [0.0, 0.0, 0.05, 0.03]])
    spheres, link = am.updated
    assert not am.fitted
    assert link == LINK
    assert torch.allclose(spheres, torch.tensor([[1.0, 2.1, 3.0, 0.02], [1.0, 2.0, 3.05, 0.03]]), atol=1e-6)


def test_more_given_spheres_than_the_link_allocates_are_refused():
    services, am = _services(slots=1)
    payload = Cuboid(name="p", pose=[0, 0, 0, 1, 0, 0, 0], dims=[0.1, 0.1, 0.1])
    with pytest.raises(ValueError, match="allocates 1"):
        services.attach("p", None, link=LINK, obstacle=payload, spheres=[[0, 0, 0, 0.01]] * 2)
    assert am.updated is None


def test_without_spheres_the_geometry_is_fitted_as_before():
    services, am = _services()
    payload = Cuboid(name="p", pose=[0, 0, 0, 1, 0, 0, 0], dims=[0.1, 0.1, 0.1])
    services.attach("p", None, link=LINK, obstacle=payload, num_spheres=4)
    assert am.fitted
    assert am.updated[0].shape == (4, 4)
