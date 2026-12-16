"""Two open tiers and a fixed oblique camera; all positions in environment-local metres."""
from isaaclab.utils import configclass
from ..paper_grasping.scene import PaperGraspCfg
from isaaclab.sensors import ContactSensorCfg
from .protocol import TASK_ID, LEGACY_TASK_ID, VERSION, OBS_DIMS, INITIAL_Q, SHELF_Z, BOUNDS

# Clear interior: X .50..78, Y -.22...22. Shelf heights denote top surfaces.
PANELS = {
    'bottom': ((.65,0,.35),(.30,.48,.02)),
    'shelf': ((.65,0,.71),(.30,.48,.02)),
    'top': ((.65,0,1.05),(.30,.48,.02)),
    'left': ((.65,-.23,.70),(.30,.02,.72)),
    'right': ((.65,.23,.70),(.30,.02,.72)),
    'back': ((.79,0,.70),(.02,.44,.72)),
    **{f'leg_{i}': ((x,y,.17),(.04,.04,.34))
       for i,(x,y) in enumerate(((.52,-.20),(.52,.20),(.76,-.20),(.76,.20)))},
}

def camera_quaternion(eye, target):
    """OpenGL camera: -Z forward, +Y up; return wxyz."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    z = np.asarray(eye)-np.asarray(target); z /= np.linalg.norm(z)
    x = np.cross((0,0,1),z); x /= np.linalg.norm(x)
    y = np.cross(z,x)
    xyzw = Rotation.from_matrix(np.column_stack((x,y,z))).as_quat()
    return tuple(float(v) for v in xyzw[[3,0,1,2]])

@configclass
class CabinetCfg(PaperGraspCfg):
    task_id = TASK_ID
    policy_variant = 'vtp_concat'
    modality = 'VTP'
    object_name = 'Cuboid'
    vision_profile = 'Full'
    reward_version = VERSION
    collect_episodes = False
    evaluation = False
    evaluation_rounds = 1
    evaluation_seed = 42
    cabinet_panels = PANELS
    translation_step = .01
    yaw_step = .05
    gripper_step_size = .002
    reach_weight = 2.5
    outward_weight = 2.5
    success_reward_weight = 1000.
    reach_sigma = .1
    max_episode_steps = 300
    action_noise_scale = 0.
    robot_joint_pos_noise = 0.
    robot_joint_vel_noise = 0.

    def __post_init__(self):
        cabinet_version = self.reward_version
        if cabinet_version not in (1, VERSION):
            raise ValueError(f'Unknown cabinet reward version: {cabinet_version}')
        # Parent configuration constructs shared hardware using Paper's v3 protocol.
        self.reward_version = 4
        super().__post_init__()
        self.reward_version = cabinet_version
        self.train_xy_bounds = BOUNDS
        self.observation_space = dict(OBS_DIMS)
        self.max_episode_steps = 300
        self.episode_length_s = 300*self.sim.dt*self.decimation
        self.gripper_step_size = .002
        self.robot_joint_pos_noise = self.robot_joint_vel_noise = self.action_noise_scale = 0.
        self.robot.init_state.joint_pos = {f'panda_joint{i+1}':q for i,q in enumerate(INITIAL_Q)}
        self.robot.init_state.joint_pos['panda_finger_joint.*'] = .04
        self.robot.spawn.activate_contact_sensors = True
        self.can.spawn.activate_contact_sensors = True
        self.can.init_state.pos = (.59,.01,SHELF_Z+.03+.001)
        self.third_person_camera.offset.pos = (.20,-.80,.95)
        self.third_person_camera.offset.rot = camera_quaternion((.20,-.80,.95),(.60,0,.751))
        self.viewer.eye = (1.2,1.5,1.25)
        self.viewer.lookat = (.55,0,.72)
        # ContactSensor supports one reporting body and multiple filtered target bodies.
        self.target_contacts = ContactSensorCfg(
            prim_path='/World/envs/env_.*/can', update_period=0., history_length=1,
            filter_prim_paths_expr=['/World/envs/env_.*/Robot/gelpad_left',
                                    '/World/envs/env_.*/Robot/gelpad_right'])


@configclass
class LegacyCabinetCfg(CabinetCfg):
    """Retain the original gated reward as a separate experiment."""
    task_id = LEGACY_TASK_ID
    reward_version = 1
