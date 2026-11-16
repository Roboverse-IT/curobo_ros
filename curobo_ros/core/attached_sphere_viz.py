"""
The fitted spheres of the attached parts as RViz markers (topic <node>/attached_spheres).

Published on every attach and detach, latched: the spheres sit in a frame of the robot's
TF (the attach link's parent), so a viewer draws them riding the gripper with no joint
state of its own.
"""

from typing import Dict, List, Sequence, Tuple

from visualization_msgs.msg import Marker, MarkerArray

# attach link -> (frame_id, spheres [[x, y, z, radius], ...] in that frame)
SphereFrames = Dict[str, Tuple[str, List[List[float]]]]


def spheres_in_parent(spheres: Sequence[Sequence[float]], parent_T_link) -> List[List[float]]:
    """
    Move spheres given in a link's frame into its parent's frame.

    ``parent_T_link`` is a 4x4 (or 3x4) nested sequence; disabled spheres (radius <= 0)
    are dropped.
    """
    out = []
    for x, y, z, r in spheres:
        if r <= 0:
            continue
        p = [sum(parent_T_link[i][j] * v for j, v in enumerate((x, y, z))) + parent_T_link[i][3]
             for i in range(3)]
        out.append([p[0], p[1], p[2], r])
    return out


def attached_sphere_markers(frames: SphereFrames, stamp) -> MarkerArray:
    """Build every attached part's spheres, after a DELETEALL (a detach clears what it held)."""
    array = MarkerArray()
    clear = Marker()
    clear.action = Marker.DELETEALL
    array.markers.append(clear)
    for link, (frame_id, spheres) in sorted(frames.items()):
        for i, (x, y, z, r) in enumerate(spheres):
            m = Marker()
            m.header.frame_id = frame_id
            m.header.stamp = stamp
            m.ns = link
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 2.0 * float(r)
            m.color.r, m.color.g, m.color.b, m.color.a = 0.0, 1.0, 0.0, 0.5
            array.markers.append(m)
    return array
