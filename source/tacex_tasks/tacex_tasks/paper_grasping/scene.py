# SPDX-License-Identifier: MIT
"""Frozen rigid drawer scene, copied from af26c31/ba07f7e for paper protocol v1.

No runtime imports from the historical experiment packages.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils import configclass
from tacex_assets import TACEX_ASSETS_DATA_DIR
from tacex_assets.sensors.gelsight_mini.gsmini_cfg import GelSightMiniCfg
from tacex_assets.robots.franka.franka_gsmini_gripper_rigid import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG
from .protocol import (OBJECTS, OBS_DIMS, TRAIN_BOUNDS, VERSION, observation_dims,
                       settled_center_height, training_bounds, episode_steps)

CAN_RADIUS = 0.03
CAN_HEIGHT = 0.07
CAN_COLLISION_REST_OFFSET = 0.0005
DRAWER_SCALE = 1.8
DRAWER_DEPTH_SCALE = 1.0
DRAWER_WIDTH_SCALE = 1.0
DRAWER_HEIGHT_SCALE = 0.8
DRAWER_OPEN_RATIO = 0.6
DRAWER_FRONT_FACE_X = 0.435
DRAWER_CENTER_Y = 0.00
BASE_DRAWER_INNER_X = 0.22
BASE_DRAWER_INNER_Y = 0.26
BASE_DRAWER_WALL_THICKNESS = 0.015
BASE_DRAWER_FLOOR_THICKNESS = 0.02
BASE_DRAWER_WALL_HEIGHT = 0.10
BASE_DRAWER_FRONT_PANEL_HEIGHT = 0.14
BASE_OBJECT_Z_OFFSET = 0.015
BASE_DRAWER_CABINET_WALL_THICKNESS = 0.015
BASE_DRAWER_CABINET_SIDE_CLEARANCE_Y = 0.004
BASE_DRAWER_CABINET_TOP_CLEARANCE_Z = 0.006
BASE_DRAWER_CABINET_REAR_CLEARANCE_X = 0.020
BASE_DRAWER_FRONT_PANEL_SIDE_GAP = 0.004
BASE_DRAWER_HANDLE_DEPTH = 0.018
BASE_DRAWER_HANDLE_WIDTH_Y = 0.07
BASE_DRAWER_HANDLE_HEIGHT_Z = 0.014
DRAWER_X_SCALE = DRAWER_SCALE * DRAWER_DEPTH_SCALE
DRAWER_Y_SCALE = DRAWER_SCALE * DRAWER_WIDTH_SCALE
DRAWER_Z_SCALE = DRAWER_SCALE * DRAWER_HEIGHT_SCALE
BOX_INNER_X = BASE_DRAWER_INNER_X * DRAWER_X_SCALE
BOX_INNER_Y = BASE_DRAWER_INNER_Y * DRAWER_Y_SCALE
BOX_WALL_THICKNESS = BASE_DRAWER_WALL_THICKNESS * DRAWER_SCALE
BOX_FLOOR_THICKNESS = BASE_DRAWER_FLOOR_THICKNESS * DRAWER_Z_SCALE
BOX_WALL_HEIGHT = BASE_DRAWER_WALL_HEIGHT * DRAWER_Z_SCALE
BOX_FRONT_PANEL_HEIGHT = BASE_DRAWER_FRONT_PANEL_HEIGHT * DRAWER_Z_SCALE
DRAWER_OUTER_DEPTH_X = BOX_INNER_X + 2 * BOX_WALL_THICKNESS
DRAWER_OUTER_WIDTH_Y = BOX_INNER_Y + 2 * BOX_WALL_THICKNESS
DRAWER_BODY_HEIGHT_Z = BOX_FLOOR_THICKNESS + BOX_WALL_HEIGHT
BOX_CENTER_X = DRAWER_FRONT_FACE_X + DRAWER_OUTER_DEPTH_X * 0.5
BOX_CENTER_Y = DRAWER_CENTER_Y
BOX_WALL_CENTER_Z = BOX_FLOOR_THICKNESS + BOX_WALL_HEIGHT * 0.5
BOX_FRONT_PANEL_CENTER_Z = BOX_FRONT_PANEL_HEIGHT * 0.5
BOX_OBJECT_Z = BOX_FLOOR_THICKNESS + BASE_OBJECT_Z_OFFSET * DRAWER_Z_SCALE
CAN_RESET_ROOT_Z = BOX_FLOOR_THICKNESS + 0.5 * CAN_HEIGHT + 0.005
DRAWER_CABINET_WALL_THICKNESS = BASE_DRAWER_CABINET_WALL_THICKNESS * DRAWER_SCALE
DRAWER_CABINET_SIDE_CLEARANCE_Y = BASE_DRAWER_CABINET_SIDE_CLEARANCE_Y * DRAWER_Y_SCALE
DRAWER_CABINET_TOP_CLEARANCE_Z = BASE_DRAWER_CABINET_TOP_CLEARANCE_Z * DRAWER_Z_SCALE
DRAWER_CABINET_REAR_CLEARANCE_X = BASE_DRAWER_CABINET_REAR_CLEARANCE_X * DRAWER_X_SCALE
DRAWER_FRONT_PANEL_SIDE_GAP = BASE_DRAWER_FRONT_PANEL_SIDE_GAP * DRAWER_Y_SCALE
DRAWER_FRONT_PROTRUSION_X = DRAWER_OUTER_DEPTH_X * DRAWER_OPEN_RATIO
DRAWER_CABINET_CENTER_Y = BOX_CENTER_Y
DRAWER_CABINET_FRONT_X = BOX_CENTER_X - DRAWER_OUTER_DEPTH_X * 0.5 + DRAWER_FRONT_PROTRUSION_X
DRAWER_CABINET_OUTER_DEPTH_X = DRAWER_OUTER_DEPTH_X - DRAWER_FRONT_PROTRUSION_X + DRAWER_CABINET_REAR_CLEARANCE_X
DRAWER_CABINET_CENTER_X = DRAWER_CABINET_FRONT_X + DRAWER_CABINET_OUTER_DEPTH_X * 0.5
DRAWER_CABINET_OUTER_WIDTH_Y = (
    DRAWER_OUTER_WIDTH_Y + 2 * (DRAWER_CABINET_SIDE_CLEARANCE_Y + DRAWER_CABINET_WALL_THICKNESS)
)
DRAWER_CABINET_HEIGHT = DRAWER_BODY_HEIGHT_Z + DRAWER_CABINET_TOP_CLEARANCE_Z + DRAWER_CABINET_WALL_THICKNESS
DRAWER_FRONT_PANEL_WIDTH_Y = DRAWER_CABINET_OUTER_WIDTH_Y - 2 * DRAWER_FRONT_PANEL_SIDE_GAP
DRAWER_HANDLE_DEPTH = BASE_DRAWER_HANDLE_DEPTH * DRAWER_SCALE
DRAWER_HANDLE_WIDTH_Y = BASE_DRAWER_HANDLE_WIDTH_Y * DRAWER_Y_SCALE
DRAWER_HANDLE_HEIGHT_Z = BASE_DRAWER_HANDLE_HEIGHT_Z * DRAWER_Z_SCALE
CAN_RANDOM_X_MIN = 0.5395
CAN_RANDOM_X_MAX = 0.6212
CAN_RANDOM_Y_MIN = -0.1192
CAN_RANDOM_Y_MAX = 0.1326
CAN_RANDOM_CENTER_X = 0.5 * (CAN_RANDOM_X_MIN + CAN_RANDOM_X_MAX)
CAN_RANDOM_CENTER_Y = 0.5 * (CAN_RANDOM_Y_MIN + CAN_RANDOM_Y_MAX)

def make_fixed_panel_cfg(
    size: tuple[float, float, float],
    color: tuple[float, float, float],
) -> sim_utils.CuboidCfg:
    """Create a kinematic wooden panel used for cabinet/support geometry."""
    return sim_utils.CuboidCfg(
        size=size,
        rigid_props=RigidBodyPropertiesCfg(
            solver_position_iteration_count=32,
            solver_velocity_iteration_count=4,
            max_angular_velocity=100.0,
            max_linear_velocity=10.0,
            max_depenetration_velocity=1.0,
            kinematic_enabled=True,
            disable_gravity=True,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=0.001,
            rest_offset=0.0005,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=color,
            roughness=0.65,
            metallic=0.0,
        ),
    )

@configclass
class PaperGraspCfg(DirectRLEnvCfg):
    viewer: ViewerCfg = ViewerCfg()
    viewer.eye = (1.45, 0.85, 0.52)
    viewer.lookat = (BOX_CENTER_X, BOX_CENTER_Y, 0.08)
    debug_vis = False
    decimation = 1
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 60,
        render_interval=decimation,
        physx=PhysxCfg(
            enable_ccd=True,
            gpu_max_rigid_contact_count=2**23,
            gpu_max_rigid_patch_count=2**23,
            solver_type=1,
            max_position_iteration_count=16,
            max_velocity_iteration_count=2,
            bounce_threshold_velocity=0.2,
            friction_offset_threshold=0.01,
            friction_correlation_distance=0.00625,
        ),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, 0)),
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        ),
    )
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2000.0),
    )
    box_floor = RigidObjectCfg(
        prim_path="/World/envs/env_.*/box_floor",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(BOX_CENTER_X, BOX_CENTER_Y, BOX_FLOOR_THICKNESS * 0.5)
        ),
        spawn=make_fixed_panel_cfg(
            size=(
                BOX_INNER_X + 2 * BOX_WALL_THICKNESS,
                BOX_INNER_Y + 2 * BOX_WALL_THICKNESS,
                BOX_FLOOR_THICKNESS,
            ),
            color=(0.40, 0.27, 0.18),
        ),
    )
    box_wall_front = RigidObjectCfg(
        prim_path="/World/envs/env_.*/box_wall_front",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                BOX_CENTER_X - BOX_INNER_X * 0.5 - BOX_WALL_THICKNESS * 0.5,
                BOX_CENTER_Y,
                BOX_FRONT_PANEL_CENTER_Z,
            )
        ),
        spawn=make_fixed_panel_cfg(
            size=(BOX_WALL_THICKNESS, DRAWER_FRONT_PANEL_WIDTH_Y, BOX_FRONT_PANEL_HEIGHT),
            color=(0.56, 0.39, 0.26),
        ),
    )
    box_wall_back = RigidObjectCfg(
        prim_path="/World/envs/env_.*/box_wall_back",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                BOX_CENTER_X + BOX_INNER_X * 0.5 + BOX_WALL_THICKNESS * 0.5,
                BOX_CENTER_Y,
                BOX_WALL_CENTER_Z,
            )
        ),
        spawn=make_fixed_panel_cfg(
            size=(BOX_WALL_THICKNESS, BOX_INNER_Y, BOX_WALL_HEIGHT),
            color=(0.50, 0.35, 0.24),
        ),
    )
    box_wall_left = RigidObjectCfg(
        prim_path="/World/envs/env_.*/box_wall_left",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                BOX_CENTER_X,
                BOX_CENTER_Y - BOX_INNER_Y * 0.5 - BOX_WALL_THICKNESS * 0.5,
                BOX_WALL_CENTER_Z,
            )
        ),
        spawn=make_fixed_panel_cfg(
            size=(BOX_INNER_X, BOX_WALL_THICKNESS, BOX_WALL_HEIGHT),
            color=(0.50, 0.35, 0.24),
        ),
    )
    box_wall_right = RigidObjectCfg(
        prim_path="/World/envs/env_.*/box_wall_right",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                BOX_CENTER_X,
                BOX_CENTER_Y + BOX_INNER_Y * 0.5 + BOX_WALL_THICKNESS * 0.5,
                BOX_WALL_CENTER_Z,
            )
        ),
        spawn=make_fixed_panel_cfg(
            size=(BOX_INNER_X, BOX_WALL_THICKNESS, BOX_WALL_HEIGHT),
            color=(0.50, 0.35, 0.24),
        ),
    )
    drawer_cabinet_left_side = RigidObjectCfg(
        prim_path="/World/envs/env_.*/drawer_cabinet_left_side",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                DRAWER_CABINET_CENTER_X,
                DRAWER_CABINET_CENTER_Y - DRAWER_CABINET_OUTER_WIDTH_Y * 0.5 + DRAWER_CABINET_WALL_THICKNESS * 0.5,
                DRAWER_CABINET_HEIGHT * 0.5,
            )
        ),
        spawn=make_fixed_panel_cfg(
            size=(
                DRAWER_CABINET_OUTER_DEPTH_X,
                DRAWER_CABINET_WALL_THICKNESS,
                DRAWER_CABINET_HEIGHT,
            ),
            color=(0.44, 0.31, 0.22),
        ),
    )
    drawer_cabinet_right_side = drawer_cabinet_left_side.replace(
        prim_path="/World/envs/env_.*/drawer_cabinet_right_side",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                DRAWER_CABINET_CENTER_X,
                DRAWER_CABINET_CENTER_Y + DRAWER_CABINET_OUTER_WIDTH_Y * 0.5 - DRAWER_CABINET_WALL_THICKNESS * 0.5,
                DRAWER_CABINET_HEIGHT * 0.5,
            )
        ),
    )
    drawer_cabinet_back = RigidObjectCfg(
        prim_path="/World/envs/env_.*/drawer_cabinet_back",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                DRAWER_CABINET_CENTER_X + DRAWER_CABINET_OUTER_DEPTH_X * 0.5 - DRAWER_CABINET_WALL_THICKNESS * 0.5,
                DRAWER_CABINET_CENTER_Y,
                DRAWER_CABINET_HEIGHT * 0.5,
            )
        ),
        spawn=make_fixed_panel_cfg(
            size=(
                DRAWER_CABINET_WALL_THICKNESS,
                DRAWER_CABINET_OUTER_WIDTH_Y - 2 * DRAWER_CABINET_WALL_THICKNESS,
                DRAWER_CABINET_HEIGHT,
            ),
            color=(0.44, 0.31, 0.22),
        ),
    )
    drawer_cabinet_top = RigidObjectCfg(
        prim_path="/World/envs/env_.*/drawer_cabinet_top",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                DRAWER_CABINET_CENTER_X,
                DRAWER_CABINET_CENTER_Y,
                DRAWER_CABINET_HEIGHT - DRAWER_CABINET_WALL_THICKNESS * 0.5,
            )
        ),
        spawn=make_fixed_panel_cfg(
            size=(
                DRAWER_CABINET_OUTER_DEPTH_X,
                DRAWER_CABINET_OUTER_WIDTH_Y,
                DRAWER_CABINET_WALL_THICKNESS,
            ),
            color=(0.46, 0.32, 0.22),
        ),
    )
    drawer_handle = RigidObjectCfg(
        prim_path="/World/envs/env_.*/drawer_handle",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                BOX_CENTER_X - BOX_INNER_X * 0.5 - BOX_WALL_THICKNESS - DRAWER_HANDLE_DEPTH * 0.5,
                BOX_CENTER_Y,
                BOX_FRONT_PANEL_CENTER_Z,
            )
        ),
        spawn=make_fixed_panel_cfg(
            size=(DRAWER_HANDLE_DEPTH, DRAWER_HANDLE_WIDTH_Y, DRAWER_HANDLE_HEIGHT_Z),
            color=(0.72, 0.72, 0.74),
        ),
    )
    can = RigidObjectCfg(
        prim_path="/World/envs/env_.*/can",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[CAN_RANDOM_CENTER_X, CAN_RANDOM_CENTER_Y, CAN_RESET_ROOT_Z]),
        spawn=sim_utils.CylinderCfg(
            radius=CAN_RADIUS,
            height=CAN_HEIGHT,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=4,
                max_angular_velocity=100.0,
                max_linear_velocity=10.0,
                max_depenetration_velocity=1.0,
                kinematic_enabled=False,
                disable_gravity=False,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.001,
                rest_offset=CAN_COLLISION_REST_OFFSET,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.84, 0.84, 0.86),
                roughness=0.45,
                metallic=0.0,
            ),
        ),
    )
    robot: ArticulationCfg = FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
        spawn=FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG.spawn.replace(
            usd_path=f"{TACEX_ASSETS_DATA_DIR}/Robots/Franka/GelSight_Mini/Gripper/physx_rigid_gelpads.down.usda"
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "panda_joint1": -0.4716,
                "panda_joint2": 0.0114,
                "panda_joint3": 0.5090,
                "panda_joint4": -2.3263,
                "panda_joint5": -0.0645,
                "panda_joint6": 2.3565,
                "panda_joint7": 0.8718,
                "panda_finger_joint.*": 0.02,
            },
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )
    third_person_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/third_person_camera",
        update_period=0,
        height=224,
        width=224,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=30.0,
            focus_distance=200.0,
            horizontal_aperture=40.0,
            clipping_range=(0.05, 10.0),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(-0.2, -0.35, 1.2),
            rot=(0.68301, 0.18301, -0.18301, -0.68301),
            convention="opengl",
        ),
    )
    tactile_img_res_hw = (96, 128)
    gsmini_left: GelSightMiniCfg = GelSightMiniCfg(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_left",
    )
    gsmini_left.sensor_camera_cfg = GelSightMiniCfg.SensorCameraCfg(
        prim_path_appendix="/Camera",
        update_period=0,
        resolution=(128, 96),
        data_types=["depth"],
        clipping_range=(0.024, 0.034),
    )
    gsmini_left.data_types = ["tactile_rgb"]
    gsmini_left.marker_motion_sim_cfg = None
    gsmini_left.optical_sim_cfg = gsmini_left.optical_sim_cfg.replace(
        tactile_img_res=(tactile_img_res_hw[1], tactile_img_res_hw[0])
    )
    gsmini_right: GelSightMiniCfg = GelSightMiniCfg(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_right",
    )
    gsmini_right.sensor_camera_cfg = GelSightMiniCfg.SensorCameraCfg(
        prim_path_appendix="/Camera",
        update_period=0,
        resolution=(128, 96),
        data_types=["depth"],
        clipping_range=(0.024, 0.034),
    )
    gsmini_right.data_types = ["tactile_rgb"]
    gsmini_right.marker_motion_sim_cfg = None
    gsmini_right.optical_sim_cfg = gsmini_right.optical_sim_cfg.replace(
        tactile_img_res=(tactile_img_res_hw[1], tactile_img_res_hw[0])
    )
    gsmini_left_down: GelSightMiniCfg = GelSightMiniCfg(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_left_down",
    )
    gsmini_left_down.sensor_camera_cfg = GelSightMiniCfg.SensorCameraCfg(
        prim_path_appendix="/Camera",
        update_period=0,
        resolution=(128, 96),
        data_types=["depth"],
        clipping_range=(0.024, 0.034),
    )
    gsmini_left_down.data_types = ["tactile_rgb"]
    gsmini_left_down.marker_motion_sim_cfg = None
    gsmini_left_down.optical_sim_cfg = gsmini_left_down.optical_sim_cfg.replace(
        tactile_img_res=(tactile_img_res_hw[1], tactile_img_res_hw[0])
    )
    gsmini_right_down: GelSightMiniCfg = GelSightMiniCfg(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_right_down",
    )
    gsmini_right_down.sensor_camera_cfg = GelSightMiniCfg.SensorCameraCfg(
        prim_path_appendix="/Camera",
        update_period=0,
        resolution=(128, 96),
        data_types=["depth"],
        clipping_range=(0.024, 0.034),
    )
    gsmini_right_down.data_types = ["tactile_rgb"]
    gsmini_right_down.marker_motion_sim_cfg = None
    gsmini_right_down.optical_sim_cfg = gsmini_right_down.optical_sim_cfg.replace(
        tactile_img_res=(tactile_img_res_hw[1], tactile_img_res_hw[0])
    )
    ik_controller_cfg = DifferentialIKControllerCfg(
        command_type="pose", #是求解关节角度还是位姿
        use_relative_mode=True,  # 使用相对模式，期望6维动作
        ik_method="dls",  # 使用阻尼最小二乘法，更稳定
    )
    action_space = 5
    state_space = 0
    action_scale = 0.05
    gripper_action_scale = 1.0
    gripper_step_size = 0.01
    reach_sigma = 0.15
    reach_weight = 5.0
    lift_reward_start_height = 0.065
    lift_weight = 15.0
    success_height = 0.135
    success_hold_steps = 5
    success_lift_delta = 0.035
    success_terminates_episode = False
    lift_reference_mode = "legacy_fixed_height"
    success_reward_weight = 100.0
    drop_after_success_penalty_weight = 150.0
    tactile_inner_contact_reward_weight = 1.0
    tactile_down_contact_reward_weight = 1.0
    tactile_contact_diff_threshold = 0.05
    tactile_contact_area_threshold = 0.01
    ground_height = 0.0
    robot_joint_pos_noise = 0.03
    robot_joint_vel_noise = 0.10
    action_noise_scale = 0.01
    include_drawer_walls = True
    include_outer_cabinet_panels = True
    # Shared sensor definitions/physical assets; env creates only required sensors.
    task_id = ""
    object_name = "Cuboid"
    modality = "P"
    policy_variant = "default"
    reward_version = VERSION
    vision_profile = "Full"
    # Label scans can request the same camera without giving P any image features.
    capture_third_person = False
    observation_space = dict(OBS_DIMS)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=128, env_spacing=2.0,
                                                     replicate_physics=True, lazy_sensor_update=True)
    max_episode_steps = episode_steps()
    episode_length_s = max_episode_steps / 60
    encoder_seed = 42
    encoder_artifact = ""
    occlusion_predictor = ""
    evaluation = False
    evaluation_rounds = 1
    evaluation_seed = 42
    rerender_on_reset = True
    train_xy_bounds = TRAIN_BOUNDS

    def __post_init__(self):
        super().__post_init__()
        self.train_xy_bounds = training_bounds(self.reward_version)
        self.max_episode_steps = episode_steps(self.reward_version)
        self.episode_length_s = self.max_episode_steps * self.sim.dt * self.decimation
        spec = OBJECTS[self.object_name]
        common = dict(
            rigid_props=self.can.spawn.rigid_props,
            collision_props=self.can.spawn.collision_props,
            semantic_tags=[("class", "paper_target")],
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=spec["color"],
                roughness=0.45 if self.object_name == "Cylinder" else 0.5, metallic=0.0),
        )
        if self.object_name == "Cylinder":
            spawn = sim_utils.CylinderCfg(radius=spec["radius"], height=spec["height"], **common)
        else:
            spawn = sim_utils.CuboidCfg(size=spec["size"], **common)
        center_x, center_y = CAN_RANDOM_CENTER_X, CAN_RANDOM_CENTER_Y
        if self.reward_version >= 4:
            x0, x1, y0, y1 = self.train_xy_bounds
            center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        self.can = self.can.replace(spawn=spawn, init_state=self.can.init_state.replace(
            pos=(center_x, center_y, spec["reset_z"])))
        self.lift_reward_start_height = spec["lift_start"]
        self.success_height = spec["success_z"]
        self.observation_space = observation_dims(self.modality, self.reward_version,
                                                   getattr(self, "policy_variant", "default"))
        if self.reward_version >= 2:
            self.tactile_inner_contact_reward_weight = 0.0
            self.tactile_down_contact_reward_weight = 0.0
        if self.reward_version >= 3:
            # Fixed horizontal floor and fixed upright reset: center rest height
            # includes BOTH collision rest offsets, not the nominal spawn gap.
            support_top = self.box_floor.init_state.pos[2] + self.box_floor.spawn.size[2] / 2
            half_height = spec["height"] / 2 if self.object_name == "Cylinder" else spec["size"][2] / 2
            self.lift_reward_start_height = settled_center_height(
                support_top, half_height, self.can.spawn.collision_props.rest_offset,
                self.box_floor.spawn.collision_props.rest_offset)
            self.lift_reference_mode = "support_top_plus_half_height_and_rest_offsets"
            self.reach_sigma = 0.1
            self.reach_weight = self.lift_weight = 2.5
            self.success_height = self.lift_reward_start_height + self.success_lift_delta
            self.success_reward_weight = 1000.0
            self.success_terminates_episode = True
            self.drop_after_success_penalty_weight = 0.0
        if self.evaluation:
            self.robot_joint_pos_noise = 0.0
            self.robot_joint_vel_noise = 0.0
            self.action_noise_scale = 0.0
