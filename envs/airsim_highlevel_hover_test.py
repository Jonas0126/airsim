import gymnasium as gym
import numpy as np
import airsim
import math
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R


class AirSimHoverTestProgressiveEnv(gym.Env):
    """
    測試用環境，支援 difficulty_stage：
      0 → (0,0,-2) 原點懸停
      1 → 半徑 1 固定
      2 → 半徑 2 固定
      3 → 半徑 3 固定
      4 → 隨機半徑 0.5~4 m
    """

    metadata = {"render_modes": []}

    def __init__(self, port=41451, step_length=0.05, max_episode_steps=400, difficulty_stage=0):
        super().__init__()

        self.port = port
        self.step_length = step_length
        self.max_episode_steps = max_episode_steps
        self.difficulty_stage = difficulty_stage

        self.client = None
        self.steps = 0

        # 動作空間與訓練環境一致
        self.vx_max = 2.0
        self.vy_max = 2.0
        self.vz_max = 2.0
        self.yaw_rate_max = math.radians(30.0)

        self.action_space = spaces.Box(
            low=np.array([-1, -1, -1, -1], dtype=np.float32),
            high=np.array([1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32,
        )

        # obs: rel(3), vel_body(3), pos(3), rot(9)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32
        )

        self.target_pos = np.zeros(3, dtype=np.float32)
        self.last_action = np.zeros(4, dtype=np.float32)


    # ---------------- AirSim Init ----------------
    def _init_client(self):
        if self.client is None:
            self.client = airsim.MultirotorClient(port=self.port)
            self.client.confirmConnection()
            self.client.enableApiControl(True)
            self.client.armDisarm(True)
            print("Test env connected to AirSim.")


    def _reset_drone(self):
        self.client.reset()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)


    # ---------------- Action ----------------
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
            yaw_mode
        ).join()


    # ---------------- Observation ----------------
    def _get_obs(self):
        st = self.client.getMultirotorState()
        kin = st.kinematics_estimated

        pos = np.array(
            [kin.position.x_val, kin.position.y_val, kin.position.z_val],
            dtype=np.float32
        )

        vel_w = np.array(
            [kin.linear_velocity.x_val, kin.linear_velocity.y_val, kin.linear_velocity.z_val],
            dtype=np.float32
        )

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


    # ---------------- Step ----------------
    def step(self, action):
        self._do_action(action)
        self.steps += 1

        obs, pos, vel_b, rel, rot_mat = self._get_obs()

        # reward 僅作監控用途
        reward = -float(np.linalg.norm(rel))

        terminated = False
        truncated = self.steps >= self.max_episode_steps

        return obs, reward, terminated, truncated, {}


    def _set_target(self):

        # 所有階段高度皆為隨機
        base_z = -2.0 + np.random.uniform(-4, 0)

        # ======================================================
        # Stage 0 ~ 4: 使用半徑範圍來生成隨機目標
        # ======================================================
        if self.difficulty_stage == 0:
            r_min, r_max = 0.0, 0.5

        elif self.difficulty_stage == 1:
            r_min, r_max = 1.5, 2.5

        elif self.difficulty_stage == 2:
            r_min, r_max = 2.5, 3.5

        elif self.difficulty_stage == 3:
            r_min, r_max = 3.5, 4.5

        elif self.difficulty_stage == 4:
            r_min, r_max = 0.5, 4.0

        # ======================================================
        # Stage 5: 大範圍隨機 
        # ======================================================
        elif self.difficulty_stage == 5:
            r_min, r_max = 5.0, 9.0
            r = np.random.uniform(r_min, r_max)
            theta = np.random.uniform(0, 2 * math.pi)
            x = r * math.cos(theta)
            y = r * math.sin(theta)
            z = -2.0 + np.random.uniform(-4, 0)
            self.target_pos[:] = np.array([x, y, z])
            return

        # ======================================================
        # Stage 6: 不重生（waypoint 模式）
        # ======================================================
        elif self.difficulty_stage == 6:
            r_min, r_max = 2.0, 6.0
            r = np.random.uniform(r_min, r_max)
            theta = np.random.uniform(0, 2 * math.pi)
            x = r * math.cos(theta)
            y = r * math.sin(theta)
            z = -2.0 + np.random.uniform(-4, -1)
            self.target_pos[:] = np.array([x, y, z])
            return

        else:
            raise ValueError(f"Unknown difficulty stage {self.difficulty_stage}.")

        # ======================================================
        # 共同處理 Stage 0~4 的隨機點生成
        # ======================================================
        r = np.random.uniform(r_min, r_max)
        theta = np.random.uniform(0, 2 * math.pi)
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        self.target_pos[:] = np.array([x, y, base_z])


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # 若外部指定 stage → 覆蓋
        if options and "difficulty_stage" in options:
            self.difficulty_stage = int(options["difficulty_stage"])

        self._init_client()

        # Stage 6 不重生
        if self.difficulty_stage != 6:
            self._reset_drone()

            spawn = airsim.Pose(
                airsim.Vector3r(0, 0, -2),
                airsim.to_quaternion(0, 0, 0),
            )
            self.client.simSetVehiclePose(spawn, ignore_collision=True)

        # 重置步數
        self.steps = 0
        self.last_action[:] = 0.0

        # 設定下一個目標點
        self._set_target()

        obs, _, _, _, _ = self._get_obs()
        return obs, {}



    def close(self):
        if self.client:
            self.client.armDisarm(False)
            self.client.enableApiControl(False)
