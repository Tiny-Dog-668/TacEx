"""Frozen differential IK and drawer assembly from the original rigid experiment."""

import torch
from isaaclab.assets import RigidObject
import isaaclab.utils.math as math_utils
from isaaclab.utils.math import sample_uniform


class PaperControl:
    def _spawn_drawer_scene_geometry(self) -> None:
        """Spawn the support floor and optional drawer/cabinet occluder geometry."""
        self._box_floor = RigidObject(self.cfg.box_floor)
        self.scene.rigid_objects["box_floor"] = self._box_floor

        if bool(getattr(self.cfg, "include_drawer_walls", True)):
            self._box_wall_front = RigidObject(self.cfg.box_wall_front)
            self.scene.rigid_objects["box_wall_front"] = self._box_wall_front
            self._box_wall_back = RigidObject(self.cfg.box_wall_back)
            self.scene.rigid_objects["box_wall_back"] = self._box_wall_back
            self._box_wall_left = RigidObject(self.cfg.box_wall_left)
            self.scene.rigid_objects["box_wall_left"] = self._box_wall_left
            self._box_wall_right = RigidObject(self.cfg.box_wall_right)
            self.scene.rigid_objects["box_wall_right"] = self._box_wall_right
            self._drawer_handle = RigidObject(self.cfg.drawer_handle)
            self.scene.rigid_objects["drawer_handle"] = self._drawer_handle

        if not bool(getattr(self.cfg, "include_outer_cabinet_panels", True)):
            return

        self._drawer_cabinet_left_side = RigidObject(self.cfg.drawer_cabinet_left_side)
        self.scene.rigid_objects["drawer_cabinet_left_side"] = self._drawer_cabinet_left_side
        self._drawer_cabinet_right_side = RigidObject(self.cfg.drawer_cabinet_right_side)
        self.scene.rigid_objects["drawer_cabinet_right_side"] = self._drawer_cabinet_right_side
        self._drawer_cabinet_back = RigidObject(self.cfg.drawer_cabinet_back)
        self.scene.rigid_objects["drawer_cabinet_back"] = self._drawer_cabinet_back
        self._drawer_cabinet_top = RigidObject(self.cfg.drawer_cabinet_top)
        self.scene.rigid_objects["drawer_cabinet_top"] = self._drawer_cabinet_top

    def _pre_physics_step(self, actions: torch.Tensor):
        """Apply actions before physics step."""
        # store actions for reward computation
        self.actions = actions.clone()

        # scale arm and gripper actions separately
        self.processed_actions = self.actions.clone()
        self.processed_actions[:, :4] *= self.cfg.action_scale
        self.processed_actions[:, 4] *= self.cfg.gripper_action_scale
        # sanitize processed actions (avoid NaN/Inf propagating into IK)
        finite_mask = torch.isfinite(self.processed_actions)
        self.processed_actions = torch.where(finite_mask, self.processed_actions, torch.zeros_like(self.processed_actions))
        # conservative clamp per action group
        self.processed_actions[:, :4] = torch.clamp(
            self.processed_actions[:, :4], -self.cfg.action_scale, self.cfg.action_scale
        )
        self.processed_actions[:, 4] = torch.clamp(
            self.processed_actions[:, 4], -self.cfg.gripper_action_scale, self.cfg.gripper_action_scale
        )

        # 添加动作噪声以增加多样性（打破并行环境同步动作）
        action_noise = sample_uniform(
            -self.cfg.action_noise_scale,
            self.cfg.action_noise_scale,
            (self.num_envs, self.cfg.action_space),
            self.device,
        )
        # 不对姿态的 roll/pitch 施加噪声：
        # - 目前动作维度为 [dx, dy, dz, dyaw, gripper]，无 roll/pitch 维度
        # - 为避免通过 yaw 噪声间接影响 roll/pitch（IK 耦合/数值效应），此处也移除对 yaw 的噪声
        noise_mask = torch.ones((self.num_envs, self.cfg.action_space), device=self.device)
        noise_mask[:, 3] = 0.0  # 关闭 dyaw 噪声
        self.processed_actions += action_noise * noise_mask

        # set commands for IK controller (only arm joint actions, not gripper)
        # 将5维动作转换为6维：前4维给IK控制器，第5维给夹爪
        # 构造6维动作：xyz + rpy，其中 roll 和 pitch 设为 0，yaw 来自第 4 维动作
        arm_actions = torch.zeros((self.num_envs, 6), device=self.device)
        arm_actions[:, :3] = self.processed_actions[:, :3]  # xyz
        arm_actions[:, 3] = 0.0  # roll = 0
        arm_actions[:, 4] = 0.0  # pitch = 0
        arm_actions[:, 5] = self.processed_actions[:, 3]  # yaw (第4维动作)

        # 获取当前末端执行器位姿（相对模式需要）
        ee_pos_curr_b, ee_quat_curr_b = self._compute_frame_pose()

        self._ik_controller.set_command(arm_actions, ee_pos_curr_b, ee_quat_curr_b)

    def _apply_action(self):
        """Apply actions to the robot using IK controller."""
        # obtain quantities from simulation
        ee_pos_curr_b, ee_quat_curr_b = self._compute_frame_pose()
        joint_pos = self._robot.data.joint_pos[:, :]

        # compute the delta in joint-space for arm joints（始终计算，避免零范数分支造成行为差异）
        jacobian = self._compute_frame_jacobian()
        # IK controller expects all joint positions, but only updates the first 7 (arm joints)
        arm_joint_pos_des = self._ik_controller.compute(ee_pos_curr_b, ee_quat_curr_b, jacobian, joint_pos)
        # Extract only the arm joint positions (first 7)
        arm_joint_pos_des = arm_joint_pos_des[:, :7]
        # sanitize IK output
        arm_joint_pos_des = torch.where(torch.isfinite(arm_joint_pos_des), arm_joint_pos_des, joint_pos[:, :7])
        # clamp to soft joint limits
        joint_lower_limits = self._robot.data.soft_joint_pos_limits[0, :7, 0]
        joint_upper_limits = self._robot.data.soft_joint_pos_limits[0, :7, 1]
        arm_joint_pos_des = torch.max(arm_joint_pos_des, joint_lower_limits.unsqueeze(0))
        arm_joint_pos_des = torch.min(arm_joint_pos_des, joint_upper_limits.unsqueeze(0))

        # handle gripper action (last action)
        # 将夹爪动作解释为“增量”而非“绝对位置”，使策略更易从任意开度收拢/放开
        # action ∈ [-1, 1]，负数趋向闭合（减小开度），正数趋向张开（增大开度）
        gripper_action = self.processed_actions[:, -1]

        # 当前夹爪关节位置（两指应相同）
        gripper_joint_pos = joint_pos[:, self._finger_joint_ids]

        # 增量步长（m）：每步最多 10 mm 变化，避免数值不稳定与反复冲击
        gripper_delta = gripper_action.unsqueeze(-1) * self.cfg.gripper_step_size
        gripper_pos_des = gripper_joint_pos + gripper_delta
        gripper_pos_des = torch.where(torch.isfinite(gripper_pos_des), gripper_pos_des, gripper_joint_pos)
        gripper_pos_des = torch.clamp(gripper_pos_des, 0.0, 0.04)

        # combine arm and gripper joint targets
        joint_pos_des = torch.cat([arm_joint_pos_des, gripper_pos_des], dim=1)
        # final safety: replace non-finite with current joint positions
        joint_pos_des = torch.where(torch.isfinite(joint_pos_des), joint_pos_des, joint_pos)

        self._robot.set_joint_position_target(joint_pos_des)

    def _compute_frame_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes the pose of the target frame in the root frame."""
        # obtain quantities from simulation
        ee_pos_w = self._robot.data.body_link_pos_w[:, self._body_idx]
        ee_quat_w = self._robot.data.body_link_quat_w[:, self._body_idx]
        root_pos_w = self._robot.data.root_link_pos_w
        root_quat_w = self._robot.data.root_link_quat_w

        # compute the pose of the body in the root frame
        ee_pose_b, ee_quat_b = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w, ee_pos_w, ee_quat_w)

        # account for the offset
        ee_pose_b, ee_quat_b = math_utils.combine_frame_transforms(
            ee_pose_b, ee_quat_b, self._offset_pos, self._offset_rot
        )

        return ee_pose_b, ee_quat_b

    def _compute_frame_jacobian(self):
        """Computes the geometric Jacobian of the target frame in the root frame."""
        # Jacobian at hand frame (world), then express in base frame
        J = self._robot.root_physx_view.get_jacobians()[:, self._jacobi_body_idx, :, :]

        base_quat_w = self._robot.data.root_link_quat_w
        R_b_w = math_utils.matrix_from_quat(math_utils.quat_inv(base_quat_w))  # world -> base
        Jv_b = torch.bmm(R_b_w, J[:, :3, :])
        Jw_b = torch.bmm(R_b_w, J[:, 3:, :])

        # translate Jacobian from hand origin to offset point: Jv' = Jv - [p_b]_x Jw
        # rotate local offset into base frame using current hand orientation
        hand_quat_w = self._robot.data.body_link_quat_w[:, self._body_idx]
        R_w_e = math_utils.matrix_from_quat(hand_quat_w)
        R_b_e = torch.bmm(R_b_w, R_w_e)
        p_local = self._offset_pos  # (N,3)
        p_b = torch.bmm(R_b_e, p_local.unsqueeze(-1)).squeeze(-1)
        Jv_b = Jv_b + torch.bmm(-math_utils.skew_symmetric_matrix(p_b), Jw_b)

        J_b = torch.cat([Jv_b, Jw_b], dim=1)
        return J_b
