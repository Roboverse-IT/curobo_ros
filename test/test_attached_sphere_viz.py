"""The attached-part sphere markers: frames, transform, clearing."""

from builtin_interfaces.msg import Time
from curobo_ros.core.attached_sphere_viz import attached_sphere_markers, spheres_in_parent
from visualization_msgs.msg import Marker


def test_spheres_move_into_the_parent_frame_and_disabled_ones_drop():
    """A link-frame sphere lands in the parent frame; a disabled one is dropped."""
    # parent_T_link: 90 deg about z, then 0.1 m along x.
    parent_T_link = [[0, -1, 0, 0.1], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    out = spheres_in_parent([[0.02, 0.0, 0.03, 0.01], [0.0, 0.0, 0.0, -100.0]], parent_T_link)
    assert out == [[0.1, 0.02, 0.03, 0.01]]


def test_markers_clear_first_then_one_sphere_each_in_its_frame():
    """DELETEALL first, then one SPHERE per attached sphere in its frame."""
    frames = {
        'attached_object_right': ('robotiq_base_link_right',
                                  [[0.0, 0.0, 0.1, 0.02], [0.0, 0.01, 0.1, 0.03]]),
        'attached_object_left': ('robotiq_base_link_left', [[0.0, 0.0, 0.2, 0.01]])}
    array = attached_sphere_markers(frames, Time(sec=5))
    assert array.markers[0].action == Marker.DELETEALL
    spheres = array.markers[1:]
    assert [(m.ns, m.id, m.header.frame_id) for m in spheres] == [
        ('attached_object_left', 0, 'robotiq_base_link_left'),
        ('attached_object_right', 0, 'robotiq_base_link_right'),
        ('attached_object_right', 1, 'robotiq_base_link_right')]
    assert spheres[2].scale.x == 0.06 and spheres[2].pose.position.y == 0.01


def test_nothing_attached_only_clears():
    """With nothing attached the array only clears."""
    array = attached_sphere_markers({}, Time())
    assert [m.action for m in array.markers] == [Marker.DELETEALL]
