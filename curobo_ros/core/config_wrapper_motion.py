"""
Config wrapper for the cuRobo v2 motion planner (`MotionPlanner`).

IK is not wrapped here — it lives in ``core/ik_services.py``, built from the
same shared context. MPC is built by ``MPCController`` from this wrapper.

v2 notes:
- MotionGen/MpcSolver/IKSolver → MotionPlanner / ModelPredictiveControl / InverseKinematics.
- No more `MotionGenConfig` + `MotionGenPlanConfig` split — solver params live
  on `*Cfg.create(...)`, and per-call params are keyword args of `plan_pose`.
- Collision is integrated into `*Cfg.create()` via `scene_model`, `collision_cache`
  and `self_collision_check`. `CollisionCheckerType` no longer exists.
- `CollisionQueryBuffer` is gone; collision distance goes through the scene
  model directly.
"""

from functools import partial
import torch
import rclpy

from std_srvs.srv import Trigger
from curobo_msgs.srv import GetCollisionDistance

# v2 runtime flags — must be set before any cuRobo objects are instantiated.
# cuda_graph_reset lets solvers rebuild captured graphs when buffer shapes
# change between plan calls (e.g. different interpolated trajectory lengths).
# Without this, a second plan with a different horizon raises
# "CUDA graph reset is not available." Requires CUDA 12.0+.
# Note: curobo.runtime re-exports (and shadows) curobo._src.runtime values at
# import time — torch_util.is_cuda_graph_reset_available() reads from
# curobo.runtime, so we must flip the flag on the public module too.
import curobo._src.runtime as _curobo_runtime
_curobo_runtime.cuda_graph_reset = True
import curobo.runtime as _curobo_runtime_public
_curobo_runtime_public.cuda_graph_reset = True

from curobo.types import JointState
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo._src.geom.collision.buffer_collision import CollisionBuffer
from curobo._src.types.device_cfg import DeviceCfg

from .config_wrapper import ConfigWrapper, resolve_use_cuda_graph


class ConfigWrapperMotion(ConfigWrapper):
    """Motion planner config wrapper (v2 `MotionPlanner`)."""

    def __init__(self, node, robot):
        super().__init__(node, robot)

        # v2 trajopt / IK / batch tunables
        self.num_ik_seeds = (int(node.get_parameter('num_ik_seeds').value)
                             if node.has_parameter('num_ik_seeds') else 32)
        self.num_trajopt_seeds = (int(node.get_parameter('num_trajopt_seeds').value)
                                  if node.has_parameter('num_trajopt_seeds') else 12)
        # ROS param 'use_cuda_graph' (default True), overridable via the
        # CUROBO_USE_CUDA_GRAPH env var. Disabling avoids the MPC->Classic
        # captured-graph replay segfault at the cost of per-plan latency.
        self.use_cuda_graph = resolve_use_cuda_graph(node)
        self.self_collision_check = True
        self.position_tolerance = 0.005
        self.orientation_tolerance = 0.05
        self.max_batch_size = 1
        self.multi_env = False
        # The node's max_goalset parameter (plan_grasp's candidates); 1 without it.
        self.max_goalset = (int(node.get_parameter('max_goalset').value)
                            if node.has_parameter('max_goalset') else 1)

        self.motion_gen_srv = node.create_service(
            Trigger,
            node.get_name() + '/update_motion_gen_config',
            partial(self.set_motion_gen_config, node),
        )

        self.init_services(node)

    def set_motion_gen_config(self, node, _, response):
        """
        Build (or rebuild) the MotionPlanner and warmup.

        Called at init and on demand via the `update_motion_gen_config` service.
        With the node parameter joint_space_own_planner, also builds the
        MotionPlanner that joint-space plans use (node.joint_space_motion_planner).
        """
        self.node_is_available = False
        node.set_parameters([
            rclpy.parameter.Parameter('node_is_available', rclpy.Parameter.Type.BOOL, False)
        ])

        try:
            node.motion_planner = self._new_motion_planner(node, self.max_goalset)
            # Legacy alias — some downstream code still references `node.motion_gen`.
            node.motion_gen = node.motion_planner
            own = (node.has_parameter('joint_space_own_planner')
                   and node.get_parameter('joint_space_own_planner').value)
            # A joint-space problem leaves the solvers in a state that breaks the
            # next pose or grasp problem on the same MotionPlanner (cuRobo v0.8.0:
            # a static grasp leg reported as success, or with CUDA graphs a crash):
            # an own MotionPlanner keeps every problem type on its own solvers.
            node.joint_space_motion_planner = (
                self._new_motion_planner(node, 1) if own else None)
        except Exception:
            node.motion_planner = None
            node.motion_gen = None
            node.joint_space_motion_planner = None
            raise

        node.set_parameters([
            rclpy.parameter.Parameter('node_is_available', rclpy.Parameter.Type.BOOL, True)
        ])
        self.node_is_available = True

        # A new planner starts from the robot YAML with every obstacle on: give
        # it the robot's spheres (links off, objects attached) and the obstacles off.
        if hasattr(node, 'apply_solver_states'):
            node.apply_solver_states()

        node.get_logger().info("Motion planner configured")

        if response is not None:
            response.success = True
            response.message = "Motion planner config set"
        return response

    def _new_motion_planner(self, node, max_goalset):
        """A MotionPlanner on the robot, scene and collision cache, warmed up."""
        # No perception voxel layer at construction — collision_cache allocates
        # the voxel storage and update_world fills it by copy. Passing the live
        # layer aliases the solver's buffer onto our ESDF tensor, which the first
        # update_world then clears to "solid". See primitives_only_scene().
        scene = self.obstacle_manager.primitives_only_scene()
        collision_cache = self.collision_cache
        profiles = getattr(node, 'scene_profiles', None)
        if profiles is not None:
            # Built on a profile, with the profiles' cache (see core/scene_profiles.py).
            scene = profiles.default_scene(self.obstacle_manager)
            collision_cache = dict(collision_cache, cuboid=profiles.cache_cuboid)
        collision_activation_distance = node.get_parameter(
            'collision_activation_distance'
        ).get_parameter_value().double_value

        cfg = MotionPlannerCfg.create(
            robot=self.robot_config_file,
            scene_model=scene,
            num_ik_seeds=self.num_ik_seeds,
            num_trajopt_seeds=self.num_trajopt_seeds,
            position_tolerance=self.position_tolerance,
            orientation_tolerance=self.orientation_tolerance,
            use_cuda_graph=self.use_cuda_graph,
            self_collision_check=self.self_collision_check,
            collision_cache=collision_cache,
            optimizer_collision_activation_distance=collision_activation_distance,
            max_batch_size=self.max_batch_size,
            multi_env=self.multi_env,
            max_goalset=max_goalset,
        )
        planner = MotionPlanner(cfg)

        # Output sampling step of the interpolated plan. It's a trajopt config
        # field (not a MotionPlannerCfg.create arg), so set it post-build, before
        # warmup so the interpolation buffer picks it up. Guarded: the standalone
        # node doesn't declare this param.
        if node.has_parameter('interpolation_dt'):
            interp_dt = node.get_parameter('interpolation_dt').get_parameter_value().double_value
            try:
                planner.trajopt_solver.config.interpolation_dt = interp_dt
                node.get_logger().info(f"interpolation_dt set to {interp_dt}s")
            except AttributeError:
                node.get_logger().warn("Could not set interpolation_dt on trajopt_solver")

        node.get_logger().info("warming up..")
        # cuRobo's warmup runs 10 plans to capture the CUDA graphs. Without graphs one
        # plan compiles the kernels and allocates the buffers (Orin: ~150 s -> ~20 s).
        planner.warmup(num_warmup_iterations=10 if self.use_cuda_graph else 1)
        return planner

    def update_world_config(self, node):
        """Push the current Scene into all active solvers."""
        scene = self.obstacle_manager.get_scene()
        if getattr(node, 'scene_profiles', None) is not None:
            scene = node.profile_scene()
        for planner in (getattr(node, 'motion_planner', None),
                        getattr(node, 'joint_space_motion_planner', None)):
            if planner is not None:
                planner.update_world(scene)
        if getattr(node, 'mpc', None) is not None:
            # MPCSolver has no top-level update_world(); go through its checker.
            node.mpc.scene_collision_checker.load_collision_model(scene)

        self.node.get_logger().info(
            f"Updated world: {len(scene.cuboid)} cuboids, {len(scene.mesh)} meshes"
        )

    def callback_get_collision_distance(self, node, request: GetCollisionDistance, response):
        if request.trajectory:
            return _trajectory_sphere_distance(self, node, response, list(request.trajectory))
        return _compute_sphere_distance(self, node, response)



# ---------------------------------------------------------------------------
# Shared helper

def _compute_sphere_distance(wrapper, node, response):
    """
    Query collision distance for the robot's current configuration.

    v2: the legacy `CollisionQueryBuffer` API is gone. Solvers (`MotionPlanner`,
    `ModelPredictiveControl`, `InverseKinematics`) expose the world/scene
    collision checker as `scene_collision_checker` (a `SceneCollision`), not
    `scene_model` (which is just the CPU-side scene config). Its
    `get_sphere_distance` takes the full `KinematicsState`, a pre-allocated
    `CollisionBuffer`, and `weight`/`activation_distance` tensors — there is
    no `compute_esdf` kwarg.
    """
    q_js = JointState(
        position=torch.tensor(
            wrapper.robot.get_joint_pose(),
            dtype=wrapper._ops_dtype,
            device=wrapper._device,
        ),
        joint_names=wrapper.kin_model.joint_names,
    )
    kinematics_state = wrapper.kin_model.compute_kinematics(q_js)
    # v2: `robot_spheres` replaces `link_spheres_tensor`, shape already [B, H, N, 4]
    robot_spheres = kinematics_state.robot_spheres

    solver = getattr(node, 'motion_planner', None) or getattr(node, 'mpc', None) or getattr(node, 'ik_solver', None)
    if solver is None:
        response.nb_sphere = 0
        response.data = []
        return response

    scene_collision_checker = getattr(solver, 'scene_collision_checker', None)
    if scene_collision_checker is None or not hasattr(scene_collision_checker, 'get_sphere_distance'):
        response.nb_sphere = 0
        response.data = []
        return response

    if node.has_parameter('collision_activation_distance'):
        activation_distance = node.get_parameter(
            'collision_activation_distance'
        ).get_parameter_value().double_value
    else:
        activation_distance = 0.025

    device_cfg = DeviceCfg(device=wrapper._device, dtype=wrapper._ops_dtype)
    collision_buffer = CollisionBuffer.from_shape(robot_spheres.shape, device_cfg)
    weight = device_cfg.to_device([1.0])
    activation_distance_t = device_cfg.to_device([activation_distance])

    sphere_dist = scene_collision_checker.get_sphere_distance(
        kinematics_state,
        collision_buffer,
        weight,
        activation_distance=activation_distance_t,
    )
    sphere_dist_ar = torch.flatten(sphere_dist, start_dim=0).tolist()
    response.nb_sphere = len(sphere_dist_ar)
    response.nb_config = 1
    response.data = sphere_dist_ar
    return response


def _trajectory_sphere_distance(wrapper, node, response, trajectory):
    """The same quantity as _compute_sphere_distance, for every configuration
    of ``trajectory`` (GetCollisionDistance.trajectory), config-major.

    Evaluated with the MotionPlanner's kinematics when it exists: that model
    carries the attached payloads (the robot_model_manager one does not), and a
    planned motion is checked with what the robot is holding. The value is
    cuRobo's collision cost with activation distance d (the node's
    collision_activation_distance): 0 while farther than d from any obstacle;
    a sphere penetrates by (value - d/2) once value exceeds d/2.
    """
    def empty():
        response.nb_sphere = 0
        response.nb_config = 0
        response.data = []
        return response

    solver = getattr(node, 'motion_planner', None) or getattr(node, 'mpc', None)
    checker = getattr(solver, 'scene_collision_checker', None) if solver is not None else None
    if checker is None or not hasattr(checker, 'get_sphere_distance'):
        return empty()
    kin = getattr(getattr(node, 'motion_planner', None), 'kinematics', None) or wrapper.kin_model
    names = list(kin.joint_names)
    positions = [list(js.position) for js in trajectory]
    if any(len(q) != len(names) for q in positions):
        node.get_logger().error(
            f"get_collision_distance: each configuration needs {len(names)} positions, "
            f"in the order of the joint_names parameter")
        return empty()

    q_js = JointState.from_position(
        torch.tensor(positions, dtype=wrapper._ops_dtype, device=wrapper._device),
        joint_names=names)
    kinematics_state = kin.compute_kinematics(q_js)

    if node.has_parameter('collision_activation_distance'):
        activation_distance = node.get_parameter(
            'collision_activation_distance'
        ).get_parameter_value().double_value
    else:
        activation_distance = 0.025

    device_cfg = DeviceCfg(device=wrapper._device, dtype=wrapper._ops_dtype)
    collision_buffer = CollisionBuffer.from_shape(kinematics_state.robot_spheres.shape, device_cfg)
    sphere_dist = checker.get_sphere_distance(
        kinematics_state,
        collision_buffer,
        device_cfg.to_device([1.0]),
        activation_distance=device_cfg.to_device([activation_distance]),
    )
    per_config = sphere_dist.reshape(len(positions), -1)
    response.nb_config = len(positions)
    response.nb_sphere = int(per_config.shape[1])
    response.data = per_config.flatten().tolist()
    return response
