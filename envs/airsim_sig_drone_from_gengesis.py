import airsim
import numpy as np
import math
import gymnasium as gym
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R


class AirSimSingleDroneEnvgGenesis(gym.Env):
    metadata = {"render_modes": [], "render_fps": 20}

    def __init__(self, step_length=0.05, max_episode_steps=1000, port=41451):
        super().__init__()
        
        self.step_length = step_length
        self.max_episode_steps = max_episode_steps
        self.port = port
        
        self.client = None
        self.steps = 0

        # ★★★ 目標點（懸停位置）★★★
        self.target_pos = np.array([0.0, 0.0, -2.0], dtype=np.float32)

        # 動作空間（roll_rate, pitch_rate, yaw_rate, thrust）
        self.max_rate = 2.0  # rad/s
        self.action_space = spaces.Box(
            low=np.array([-1, -1, -1, 0], dtype=np.float32),
            high=np.array([1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32
        )

        # 觀測空間：相對位置 + 速度 + 角速度 + 姿態
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32
        )

        self.last_actions = np.zeros(4, dtype=np.float32)

        print("Initialized Hover RateControl Env.")


    # ---------------------------
    # AirSim Client Setup
    # ---------------------------
    def _init_client(self):
        if self.client is None:
            self.client = airsim.MultirotorClient(port=self.port)
            self.client.confirmConnection()
            print("AirSim connected.")

    def _setup_flight(self):
        self.client.reset()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)


    # ---------------------------
    # Observation
    # ---------------------------
    def _get_obs(self):
        state = self.client.getMultirotorState()
        kin = state.kinematics_estimated

        pos = np.array([kin.position.x_val, kin.position.y_val, kin.position.z_val], dtype=np.float32)
        vel = np.array([kin.linear_velocity.x_val, kin.linear_velocity.y_val, kin.linear_velocity.z_val], dtype=np.float32)
        ang_vel = np.array([kin.angular_velocity.x_val, kin.angular_velocity.y_val, kin.angular_velocity.z_val], dtype=np.float32)

        quat = np.array([
            kin.orientation.x_val,
            kin.orientation.y_val,
            kin.orientation.z_val,
            kin.orientation.w_val,
        ], dtype=np.float32)

        # ★★★ 使用旋轉矩陣，不使用四元數也不使用 Euler ★★★
        rot_mat = R.from_quat(quat).as_matrix().astype(np.float32).reshape(-1)   # (9,)

        rel = self.target_pos - pos  # (3,)

        # ★★★ obs = 3 + 3 + 3 + 9 = 18 維 ★★★
        obs = np.concatenate([rel, vel, ang_vel, rot_mat], dtype=np.float32)

        self.state = {
            "pos": pos,
            "vel": vel,
            "ang_vel": ang_vel,
            "rot_mat": rot_mat,
            "rel": rel,
            "collision": self.client.simGetCollisionInfo().has_collided,
        }

        return obs


    # ---------------------------
    # ★★★ 動作：Rate Control ★★★
    # ---------------------------
    def _do_action(self, action):
        roll_rate = action[0] * self.max_rate
        pitch_rate = action[1] * self.max_rate
        yaw_rate = action[2] * self.max_rate
        thrust = np.clip(action[3], 0.0, 1.0)

        self.client.moveByAngleRatesThrottleAsync(
            roll_rate, pitch_rate, yaw_rate, thrust, self.step_length
        ).join()


    def _compute_reward(self):

        pos = self.state["pos"]
        vel = self.state["vel"]
        ang = self.state["ang_vel"]
        rel = self.state["rel"]
        rot_mat = self.state["rot_mat"].reshape(3,3)

        dist = np.linalg.norm(rel)

        r_dist = - dist
        r_vel = - np.linalg.norm(vel)
        r_ang = - np.linalg.norm(ang)
        
        # ----- Tilt Reward -----
        body_z = rot_mat[:, 2]  # third column
        r_tilt = -(1.0 - body_z[2])   # body_z[2] = cos(tilt)

        r_smooth = - np.sum((self.curr_action - self.last_actions)**2)

        reward = (
            1.0 * r_dist +
            0.2 * r_vel +
            0.1 * r_ang +
            0.2 * r_tilt +
            0.01 * r_smooth
        )

        # Crash 條件（保持原本邏輯，但 tilt 由 rot_mat 決定）
        tilt_angle = math.acos(np.clip(body_z[2], -1, 1))

        if tilt_angle > np.deg2rad(60) or pos[2] > -0.1 or self.state["collision"]:
            reward -= 10
            return reward, True

        return reward, False



    # ---------------------------
    # Gym Step
    # ---------------------------
    def step(self, action):
        self.curr_action = action
        self._do_action(action)
        self.steps += 1

        obs = self._get_obs()
        reward, terminated = self._compute_reward()

        truncated = self.steps >= self.max_episode_steps

        self.last_actions = action.copy()

        return obs, reward, terminated, truncated, {}


    # ---------------------------
    # Reset
    # ---------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._init_client()
        self._setup_flight()

        # 將無人機擺在目標點附近
        x = np.random.uniform(-0.3, 0.3)
        y = np.random.uniform(-0.3, 0.3)
        z = -2.0 + np.random.uniform(-0.1, 0.1)

        self.client.simSetVehiclePose(
            airsim.Pose(airsim.Vector3r(x, y, z), airsim.to_quaternion(0, 0, 0)),
            ignore_collision=True
        )

        self.steps = 0
        self.last_actions[:] = 0.0

        obs = self._get_obs()
        return obs, {}


    def close(self):
        if self.client:
            self.client.armDisarm(False)
            self.client.enableApiControl(False)
