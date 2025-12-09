import multiprocessing
multiprocessing.set_start_method("spawn", force=True)

import os
import argparse
import gymnasium as gym
import envs
import sys

import airsim
from collections import deque

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import BaseCallback

# ================================
# 0. 基本設定
# ================================
DEFAULT_PORT = 41451


# ================================
# 1. Argparse
# ================================
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--env_id", type=str, required=True)

    # Training parameters
    p.add_argument("--total_steps", type=int, default=1_000_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--n_steps", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--clip_range", type=float, default=0.2)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--num_envs", type=int, default=4)

    # Checkpoint system
    p.add_argument("--save_every_ep", type=int, default=5000)
    p.add_argument("--auto_save_ep", type=int, default=500)

    # Logging
    p.add_argument("--log_dir", type=str, default="./ppo_logs")

    # Resume config
    p.add_argument("--resume", type=str, default=None)

    return p.parse_args()


# ================================
# 2. VecEnv factory
# ================================
def make_env(env_id, port):
    """Create env with specific port for AirSim."""
    def _init():
        env = gym.make(env_id, **{'port': port})
        env = Monitor(env)
        return env
    return _init


# ================================
# 3. Checkpoint Callback
# ================================
class CheckpointCallback(BaseCallback):
    """
    Create:
    - latest.zip (auto-save, overwrite every auto_save_ep)
    - checkpoint_epXXXX.zip (every save_every_ep)
    """
    def __init__(self, save_dir, save_every_ep=5000, auto_save_ep=500, verbose=1):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.save_every_ep = save_every_ep
        self.auto_save_ep = auto_save_ep
        self.episode_count = 0

    def _on_step(self) -> bool:
        infos = self.locals["infos"]

        for info in infos:
            if "episode" in info:
                self.episode_count += 1

                # Auto overwrite
                if self.episode_count % self.auto_save_ep == 0:
                    latest_path = os.path.join(self.save_dir, "latest.zip")
                    self.model.save(latest_path)
                    if self.verbose:
                        print(f"[AUTO] Saved latest checkpoint: {latest_path}")

                # Official checkpoint
                if self.episode_count % self.save_every_ep == 0:
                    ckpt_path = os.path.join(
                        self.save_dir, f"checkpoint_ep{self.episode_count}.zip"
                    )
                    self.model.save(ckpt_path)
                    if self.verbose:
                        print(f"[CHECKPOINT] Saved: {ckpt_path}")

        return True


# ================================
# 4. Main
# ================================
def main():
    args = parse_args()

    print(f"[INFO] env_id: {args.env_id}")
    print(f"[INFO] num_envs: {args.num_envs}")

    os.makedirs(args.log_dir, exist_ok=True)
    save_dir = os.path.join(args.log_dir, "episode_models")
    os.makedirs(save_dir, exist_ok=True)

    cb = CheckpointCallback(
        save_dir=save_dir,
        save_every_ep=args.save_every_ep,
        auto_save_ep=args.auto_save_ep
    )

    # input("Press ENTER to start...")
    print(f'start training~')
    # ================================================
    # Build training VecEnv
    # ================================================
    env_fns = [make_env(args.env_id, DEFAULT_PORT + i) for i in range(args.num_envs)]
    env = SubprocVecEnv(env_fns)


    # ================================================
    # Determine resume source
    # ================================================
    resume_path = None
    latest_path = os.path.join(save_dir, "latest.zip")

    if os.path.exists(latest_path):
        resume_path = latest_path
    elif args.resume and os.path.exists(args.resume):
        resume_path = args.resume

    policy_kwargs = dict(
        net_arch=[args.hidden, args.hidden]
    )

    # ================================================
    # Load or create model
    # ================================================
    if resume_path:
        print(f"[INFO] Resuming from {resume_path}")
        model = PPO.load(resume_path, env=env)

        # TensorBoard logger 接續
        new_logger = configure(args.log_dir, ["tensorboard", "stdout"])
        model.set_logger(new_logger)

        print(f"[INFO] Resumed timestep = {model.num_timesteps}")

    else:
        print("[INFO] No resume. Training from scratch.")
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=args.lr,
            gamma=args.gamma,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            clip_range=args.clip_range,
            gae_lambda=0.95,
            ent_coef=0.02,
            vf_coef=0.3,
            policy_kwargs=policy_kwargs,
            tensorboard_log=args.log_dir,
            verbose=2,
            device="cpu"
        )


    # ================================================
    # Start training
    # ================================================
    print("[INFO] Start training...")
    print(f"[PARAM] lr={args.lr}, gamma={args.gamma}, n_steps={args.n_steps}, batch={args.batch_size}")

    model.learn(
        total_timesteps=args.total_steps,
        callback=cb,
        reset_num_timesteps=False       # <=== 保留 timestep，不重新計數
    )

    # Final save
    final_path = os.path.join(args.log_dir, "final_model.zip")
    model.save(final_path)
    print(f"[INFO] Training finished. Final saved to: {final_path}")


if __name__ == "__main__":
    main()
