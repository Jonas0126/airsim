import airsim
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R
import math


class AirSimHoverCurriculumEnv(gym.Env):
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
        self.total_steps = 0          # ← 用於 difficulty progression

        # -----------------------------
        # 動作空間：高階 velocity 控制
        # -----------------------------
        self.vx_max = 2.0       # m/s
        self.vy_max = 2.0       # m/s
        self.vz_max = 2.0
        self.yaw_rate_max = math.radians(30.0)


        self.action_space = spaces.Box(
            low=np.array([-1, -1, -1, -1], dtype=np.float32),
            high=np.array([1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32,
        )

        # -----------------------------
        # Observation Space (18 維)
        # -----------------------------
        # rel_pos(3) + vel_body(3) + pos_world(3) + rot_mat(9)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32
        )

        # 在 __init__ 裡
        self.hover_pos_tol_xy = 0.3    # 水平 30cm 內算接近
        self.hover_pos_tol_z  = 0.2    # 垂直 20cm 內算接近
        self.hover_vel_tol    = 0.3    # 速度小於 0.3 m/s 算穩
        self.hover_steps_req  = 20     # 連續 N step 都穩 → 判定成功
        self.hover_steps = 0

        # reward 權重
        self.w_dist_xy = 1.0
        self.w_dist_z  = 1.5    # 垂直誤差重要一點
        self.w_vel     = 0.05
        self.w_tilt    = 0.5
        self.w_smooth  = 0.01

        self.last_action = np.zeros(4, dtype=np.float32)

        # ----------------------------------------
        # Upward Baseline Bias（避免 early crash）
        # ----------------------------------------
        self.use_upward_bias = True
        self.bias_decay_steps = 1_000_000 
        self.initial_upward_bias = -0.2  # m/s upward bias

        print("Initialized AirSim Hover Curriculum Env.")


    # ------------------------------------------------------
    # Difficulty progression (0~1) 對應 600 萬步、五階段
    # ------------------------------------------------------
    def _get_difficulty(self):

        ts = self.total_steps

        # stage 1: 0 ~ 300k → difficulty 0 ~ 0.1
        if ts < 300_000:
            return 0.1 * (ts / 300_000)

        # stage 2: 300k ~ 1M → difficulty 0.1 ~ 0.3
        elif ts < 1_000_000:
            return 0.1 + 0.2 * ((ts - 300_000) / 700_000)

        # stage 3: 1M ~ 2.5M → difficulty 0.3 ~ 0.5
        elif ts < 2_500_000:
            return 0.3 + 0.2 * ((ts - 1_000_000) / 1_500_000)

        # stage 4: 2.5M ~ 4M → difficulty 0.5 ~ 0.75
        elif ts < 4_000_000:
            return 0.5 + 0.25 * ((ts - 2_500_000) / 1_500_000)

        # stage 5: 4M ~ 6M → difficulty 0.75 ~ 1.0
        else:
            return 0.75 + 0.25 * ((ts - 4_000_000) / 2_000_000)

        return 1.0

    # ======================================================
    # Upward baseline bias（避免 AirSim 一直掉）
    # ======================================================
    def _get_upward_bias(self):
        if not self.use_upward_bias:
            return 0.0

        if self.total_steps >= self.bias_decay_steps:
            return 0.0

        prog = self.total_steps / self.bias_decay_steps
        return self.initial_upward_bias * (1.0 - prog)

    # ------------------------------------------------------
    # AirSim Init
    # ------------------------------------------------------
    def _init_client(self):
        if self.client is None:
            self.client = airsim.MultirotorClient(port=self.port)
            self.client.confirmConnection()
            self.client.enableApiControl(True)
            self.client.armDisarm(True)
            print("AirSim connected.")

    def _reset_drone(self):
        self.client.reset()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)


    # ------------------------------------------------------
    # 高階控制 action → velocity control
    # ------------------------------------------------------
    def _do_action(self, action):

        ax, ay, az, yaw_cmd = action

        vx = ax * self.vx_max
        vy = ay * self.vy_max

        # ### Apply upward bias ###
        up_bias = self._get_upward_bias()
        vz = up_bias + (az * self.vz_max)

        yaw_rate = yaw_cmd * self.yaw_rate_max

        yaw_mode = airsim.YawMode(is_rate=True, yaw_or_rate=yaw_rate)

        self.client.moveByVelocityBodyFrameAsync(
            float(vx),
            float(vy),
            float(vz),
            float(self.step_length),
            airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode
        ).join()


    # ------------------------------------------------------
    # Observation 收集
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
    # Reward function
    # ------------------------------------------------------
    def _compute_reward(self, rel, vel_b, rot_mat, action):
        # 距離
        d_xy = float(np.linalg.norm(rel[:2]))
        dz   = float(rel[2])

        r_dist_xy = - self.w_dist_xy * d_xy
        r_dist_z  = - self.w_dist_z  * abs(dz)

        # 速度
        speed_xy = math.sqrt(vel_b[0] ** 2 + vel_b[1] ** 2)
        r_vel = - self.w_vel * speed_xy

        # 姿態（tilt）
        body_z = rot_mat[:, 2]                  # shape (3,)
        cos_tilt = float(np.clip(body_z[2], -1.0, 1.0))
        tilt_angle = math.acos(cos_tilt)        # 0 ~ pi
        r_tilt = - self.w_tilt * (tilt_angle ** 2)

        # 動作平滑
        delta_a = action - self.last_action
        r_smooth = - self.w_smooth * float(np.dot(delta_a, delta_a))

        reward = r_dist_xy + r_dist_z + r_vel + r_tilt + r_smooth
        return reward



    # ------------------------------------------------------
    # Step
    # ------------------------------------------------------
    
    def step(self, action):
        self._do_action(action)

        self.steps += 1
        self.total_steps += 1

        obs, pos, vel_b, rel, rot_mat = self._get_obs()
        reward = self._compute_reward(rel, vel_b, rot_mat, action)

        terminated = False
        truncated = self.steps >= self.max_episode_steps
        # 撞地 + 出界判定沿用你原本的： 
        if pos[2] > -0.2: 
            reward -= 20.0 
            terminated = True

        # 撞地 + 出界判定沿用你原本的：
        if pos[2] > -1.0:
            reward -= 5.0 * (1.0 - abs(pos[2]))

        if np.linalg.norm(pos[:2]) > 40.0:
            reward -= 20.0
            terminated = True

        # Hover 成功判定
        d_xy = float(np.linalg.norm(rel[:2]))
        dz   = float(rel[2])
        speed = float(np.linalg.norm(vel_b))

        if (d_xy < self.hover_pos_tol_xy and
            abs(dz) < self.hover_pos_tol_z and
            speed < self.hover_vel_tol):

            self.hover_steps += 1
        else:
            self.hover_steps = 0

        if self.hover_steps >= self.hover_steps_req:
            reward += 30.0
            terminated = True

        # 更新動作
        self.last_action = action.copy()

        return obs, reward, terminated, truncated, {}


    # ------------------------------------------------------
    # Reset（根據 difficulty 設定重生與目標）
    # ------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._init_client()
        self._reset_drone()

        self.steps = 0
        self.hover_steps = 0
        self.last_action[:] = 0.0

        difficulty = self._get_difficulty()

        # ----------------------------
        # Difficulty → spawn range
        # ----------------------------
        # 0.5m → 3.0m
        spawn_range = 0.5 + difficulty * (3.0 - 0.5)
        x = np.random.uniform(-spawn_range, spawn_range)
        y = np.random.uniform(-spawn_range, spawn_range)
        z = self.base_target_height + np.random.uniform(-0.2, 0.2)

        # ----------------------------
        # Difficulty → goal range
        # ----------------------------
        # 0.3m → 3.0m
        goal_range = 0.3 + difficulty * (3.0 - 0.3)
        gx = np.random.uniform(-goal_range, goal_range)
        gy = np.random.uniform(-goal_range, goal_range)
        gz = self.base_target_height + np.random.uniform(-0.3, 0.3)

        self.target_pos = np.array([gx, gy, gz], dtype=np.float32)

        pose = airsim.Pose(
            airsim.Vector3r(x, y, z),
            airsim.to_quaternion(0, 0, 0)
        )

        self.client.simSetVehiclePose(
            pose, ignore_collision=True
        )

        obs, _, _, _, _ = self._get_obs()
        info = {}
        return obs, info


    # ------------------------------------------------------
    # Close
    # ------------------------------------------------------
    def close(self):
        if self.client:
            self.client.armDisarm(False)
            self.client.enableApiControl(False)
