import airsim
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R
import math


class AirSimAdvanceHoverCurriculumEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        port=41451,
        step_length=0.05,
        max_episode_steps=600,
        base_target_height=-2.0,
    ):
        super().__init__()

        self.port = port
        self.step_length = step_length
        self.max_episode_steps = max_episode_steps
        self.base_target_height = base_target_height

        self.client = None
        self.steps = 0
        self.total_steps = 0

        # -----------------------------
        # 高階 velocity 控制（降低最大速度改善抖動）
        # -----------------------------
        self.vx_max = 1.0
        self.vy_max = 1.0
        self.vz_max = 1.0
        self.yaw_rate_max = math.radians(30.0)

        self.action_space = spaces.Box(
            low=np.array([-1, -1, -1, -1], dtype=np.float32),
            high=np.array([1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32,
        )

        # -----------------------------
        # 18 維 obs（舊模型可直接使用，完全不變）
        # -----------------------------
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32
        )

        # Hover success 判定
        self.hover_pos_tol_xy = 0.3
        self.hover_pos_tol_z = 0.2
        self.hover_vel_tol = 0.3
        self.hover_steps_req = 20
        self.hover_steps = 0

        # reward weights
        self.w_dist_xy = 1.0
        self.w_dist_z = 1.5
        self.w_vel = 0.1         # 更平滑
        self.w_tilt = 0.5
        self.w_smooth = 0.05     # 抑制抖動

        self.last_action = np.zeros(4, dtype=np.float32)

        # -----------------------------
        # Curriculum + 圓形軌跡
        # -----------------------------
        self.moving_target = False
        self.target_center = np.zeros(3, dtype=np.float32)
        self.target_radius = 0.0
        self.target_ang_vel = 0.0
        self.target_angle = 0.0
        self.target_dir = 1.0

        # -----------------------------
        # 10×10×10 空間限制
        # -----------------------------
        self.x_limit = 5.0
        self.y_limit = 5.0
        self.z_min = -5.0
        self.z_max = -0.2

        print("Initialized AirSimAdvanceHoverCurriculumEnv.")


    # ------------------------------------------------------
    # Difficulty progression (0~1)
    # ------------------------------------------------------
    def _get_difficulty(self):
        return min(1.0, self.total_steps / 600_000)


    # ------------------------------------------------------
    # AirSim Init
    # ------------------------------------------------------
    def _init_client(self):
        if self.client is None:
            self.client = airsim.MultirotorClient(port=self.port)
            self.client.confirmConnection()
            self.client.enableApiControl(True)
            self.client.armDisarm(True)

    def _reset_drone(self):
        self.client.reset()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)


    # ------------------------------------------------------
    # Action → Velocity control
    # ------------------------------------------------------
    def _do_action(self, action):

        ax, ay, az, yaw_cmd = action

        vx = ax * self.vx_max
        vy = ay * self.vy_max
        vz = az * self.vz_max

        yaw_rate = yaw_cmd * self.yaw_rate_max

        yaw_mode = airsim.YawMode(is_rate=True, yaw_or_rate=yaw_rate)

        self.client.moveByVelocityBodyFrameAsync(
            float(vx), float(vy), float(vz),
            float(self.step_length),
            airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode,
        ).join()


    # ------------------------------------------------------
    # Dynamic target: circular trajectory
    # ------------------------------------------------------
    def _update_moving_target(self):
        self.target_angle += self.target_dir * self.target_ang_vel * self.step_length
        self.target_angle %= (2 * math.pi)

        x = self.target_center[0] + self.target_radius * math.cos(self.target_angle)
        y = self.target_center[1] + self.target_radius * math.sin(self.target_angle)
        z = self.target_center[2]

        self.target_pos[:] = [
            float(np.clip(x, -self.x_limit+0.1, self.x_limit-0.1)),
            float(np.clip(y, -self.y_limit+0.1, self.y_limit-0.1)),
            float(np.clip(z, self.z_min+0.1, self.z_max-0.1)),
        ]


    # ------------------------------------------------------
    # Observation
    # ------------------------------------------------------
    def _get_obs(self):
        st = self.client.getMultirotorState()
        kin = st.kinematics_estimated

        pos = np.array([
            kin.position.x_val,
            kin.position.y_val,
            kin.position.z_val,
        ], dtype=np.float32)

        vel_w = np.array([
            kin.linear_velocity.x_val,
            kin.linear_velocity.y_val,
            kin.linear_velocity.z_val,
        ], dtype=np.float32)

        quat = np.array([
            kin.orientation.x_val,
            kin.orientation.y_val,
            kin.orientation.z_val,
            kin.orientation.w_val,
        ], dtype=np.float32)

        rot_mat = R.from_quat(quat).as_matrix().astype(np.float32)
        vel_b = rot_mat.T @ vel_w

        rel = self.target_pos - pos

        obs = np.concatenate([rel, vel_b, pos, rot_mat.reshape(-1)], dtype=np.float32)

        return obs, pos, vel_b, rel, rot_mat


    # ------------------------------------------------------
    # Reward
    # ------------------------------------------------------
    def _compute_reward(self, rel, vel_b, rot_mat, action):

        d_xy = float(np.linalg.norm(rel[:2]))
        dz = float(rel[2])

        # dead-zone for smoothing
        if d_xy < 0.5:
            r_dist_xy = - self.w_dist_xy * 0.5 * d_xy
        else:
            r_dist_xy = - self.w_dist_xy * d_xy

        r_dist_z = - self.w_dist_z * abs(dz)

        speed = float(np.linalg.norm(vel_b))
        r_vel = - self.w_vel * speed

        body_z = rot_mat[:, 2]
        cos_tilt = float(np.clip(body_z[2], -1.0, 1.0))
        tilt_angle = math.acos(cos_tilt)
        r_tilt = - self.w_tilt * (tilt_angle ** 2)

        delta_a = action - self.last_action
        r_smooth = - self.w_smooth * float(np.dot(delta_a, delta_a))

        return r_dist_xy + r_dist_z + r_vel + r_tilt + r_smooth


    # ------------------------------------------------------
    # Step
    # ------------------------------------------------------
    def step(self, action):
        self._do_action(action)

        self.steps += 1
        self.total_steps += 1

        if self.moving_target:
            self._update_moving_target()

        obs, pos, vel_b, rel, rot_mat = self._get_obs()
        reward = self._compute_reward(rel, vel_b, rot_mat, action)

        terminated = False
        truncated = self.steps >= self.max_episode_steps

        # 10×10×10 boundary
        if abs(pos[0]) > self.x_limit or abs(pos[1]) > self.y_limit:
            reward -= 20
            terminated = True

        if pos[2] < self.z_min or pos[2] > self.z_max:
            reward -= 20
            terminated = True

        # static hover success
        if not self.moving_target:

            d_xy = float(np.linalg.norm(rel[:2]))
            dz = float(rel[2])
            speed = float(np.linalg.norm(vel_b))

            if (d_xy < self.hover_pos_tol_xy and
                abs(dz) < self.hover_pos_tol_z and
                speed < self.hover_vel_tol):

                self.hover_steps += 1
            else:
                self.hover_steps = 0

            if self.hover_steps >= self.hover_steps_req:
                reward += 30
                terminated = True

        else:
            # dynamic tracking: give bonus if close
            if np.linalg.norm(rel) < 0.3:
                reward += 0.2

        self.last_action = action.copy()

        return obs, reward, terminated, truncated, {}


    # ------------------------------------------------------
    # Reset（curriculum：difficulty < 0.3 = hover）
    # ------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._init_client()
        self._reset_drone()

        self.steps = 0
        self.hover_steps = 0
        self.last_action[:] = 0.0

        diff = self._get_difficulty()

        self.moving_target = diff >= 0.3

        if not self.moving_target:
            # -------------------------------
            # 靜態 hover：擴大距離
            # spawn ±3 m, target ±4 m
            # -------------------------------
            x = np.random.uniform(-3.0, 3.0)
            y = np.random.uniform(-3.0, 3.0)
            z = float(np.clip(
                self.base_target_height + np.random.uniform(-0.2, 0.2),
                self.z_min + 1.0,
                self.z_max - 1.0
            ))

            gx = np.random.uniform(-4.0, 4.0)
            gy = np.random.uniform(-4.0, 4.0)
            gz = float(np.clip(
                self.base_target_height + np.random.uniform(-0.3, 0.3),
                self.z_min + 1.0,
                self.z_max - 1.0
            ))

            self.target_pos = np.array([gx, gy, gz], dtype=np.float32)

        else:
            # circular moving target
            cx = np.random.uniform(-2, 2)
            cy = np.random.uniform(-2, 2)
            cz = float(np.clip(self.base_target_height,
                               self.z_min + 1, self.z_max - 1))
            self.target_center[:] = [cx, cy, cz]

            self.target_radius = 0.5 + diff * 2.0
            self.target_ang_vel = 0.1 + diff * 0.4
            self.target_dir = np.random.choice([-1.0, 1.0])

            self.target_angle = np.random.uniform(0, 2*np.pi)
            tx = cx + self.target_radius * math.cos(self.target_angle)
            ty = cy + self.target_radius * math.sin(self.target_angle)
            tz = cz
            self.target_pos = np.array([tx, ty, tz], dtype=np.float32)

            x = tx + np.random.uniform(-0.5, 0.5)
            y = ty + np.random.uniform(-0.5, 0.5)
            z = tz + np.random.uniform(-0.1, 0.1)

        x = float(np.clip(x, -self.x_limit+0.1, self.x_limit-0.1))
        y = float(np.clip(y, -self.y_limit+0.1, self.y_limit-0.1))
        z = float(np.clip(z, self.z_min+0.1, self.z_max-0.1))

        pose = airsim.Pose(
            airsim.Vector3r(x, y, z),
            airsim.to_quaternion(0, 0, 0)
        )
        self.client.simSetVehiclePose(
            pose, ignore_collision=True
        )

        obs, _, _, _, _ = self._get_obs()
        return obs, {}
