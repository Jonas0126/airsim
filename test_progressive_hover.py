import time
import argparse
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
import envs

# ================================================
# 判定成功的標準（你可調整）
# ================================================
HOVER_TOL_XY = 0.4     
HOVER_TOL_Z  = 0.3       
HOVER_TOL_SPEED = 0.35    
HOVER_STEPS_REQ = 20     # 連續 20 steps 都符合 → 成功

def evaluate_one_episode_debug(model, env, stage, max_steps=400):
    obs, info = env.reset(options={"difficulty_stage": stage})

    hover_steps = 0
    success = False

    print("\n===== DEBUG START: Stage 5 =====")
    print(f"Target pos = {env.unwrapped.target_pos}")

    for t in range(max_steps):

        # 取動作
        action, _ = model.predict(obs, deterministic=True)

        # 執行 step
        obs, reward, terminated, truncated, info = env.step(action)

        # 解碼觀測
        rel = obs[:3]             # relative position
        vel_b = obs[3:6]          # body frame velocity
        pos_world = obs[6:9]      # world position

        # 計算量
        d_xy = np.linalg.norm(rel[:2])
        dz   = abs(rel[2])
        speed = np.linalg.norm(vel_b)

        # Debug print（每 10 step 印一次）
        if t % 10 == 0:
            print(f"[t={t:03d}] pos={pos_world}, rel={rel}, d_xy={d_xy:.3f}, dz={dz:.3f}, speed={speed:.3f}, action={action}")

        # 成功判定
        if (d_xy < HOVER_TOL_XY and dz < HOVER_TOL_Z and speed < HOVER_TOL_SPEED):
            hover_steps += 1
        else:
            hover_steps = 0

        if hover_steps >= HOVER_STEPS_REQ:
            success = True
            print(f"[SUCCESS] Achieved hover stability at step {t}.")
            break

        if terminated or truncated:
            print(f"[END] terminated={terminated}, truncated={truncated}")
            break

    print("===== DEBUG END =====\n")
    return success

def evaluate_one_episode(model, env, stage, max_steps=400):
    obs, info = env.reset(options={"difficulty_stage": stage})

    hover_steps = 0
    success = False
    
    for t in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        # ---------------------
        # 成功判定 (與訓練相近)
        # ---------------------
        rel = obs[:3]
        vel_b = obs[3:6]

        d_xy = np.linalg.norm(rel[:2])
        dz   = abs(rel[2])
        speed = np.linalg.norm(vel_b)

        if (d_xy < HOVER_TOL_XY and dz < HOVER_TOL_Z and speed < HOVER_TOL_SPEED):
            hover_steps += 1
        else:
            hover_steps = 0

        if hover_steps >= HOVER_STEPS_REQ:
            success = True
            break

        if terminated or truncated:
            break

        # time.sleep(env.step_length)

    return success


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to PPO model.zip")
    parser.add_argument("--env_id", type=str, default="airsim_highlevel_hover_test-v0")
    parser.add_argument("--episodes", type=int, default=5, help="Episodes per stage")
    parser.add_argument("--max_steps", type=int, default=400)
    args = parser.parse_args()

    print(f"[INFO] Loading PPO model: {args.model}")
    model = PPO.load(args.model)

    print(f"[INFO] Creating env: {args.env_id}")
    env = gym.make(args.env_id, port=41451)

    stages = [0, 1, 2, 3, 4, 5, 6]
    results = {}
    input(f'Press Enter to continue!')
    for stage in stages:
        print(f"\n==============================")
        print(f" Testing Stage {stage}")
        print(f"==============================")

        success_count = 0

        for ep in range(args.episodes):
            print(f"  Episode {ep+1}/{args.episodes} ...", end="", flush=True)


            # if stage == 5:
            #     ok = evaluate_one_episode_debug(model, env, stage)
            # else:
            #     ok = evaluate_one_episode(model, env, stage)

            ok = evaluate_one_episode(
                model=model,
                env=env,
                stage=stage,
                max_steps=args.max_steps
            )

            if ok:
                print(" SUCCESS")
                success_count += 1
            else:
                print(" FAIL")

        success_rate = success_count / args.episodes
        results[stage] = success_rate

        print(f"[STAGE {stage}] Success: {success_count}/{args.episodes}  |  Rate = {success_rate:.2f}")

    env.close()

    # ================================================
    # Summary
    # ================================================
    print("\n======================================")
    print(" TEST SUMMARY")
    print("======================================")
    for stage in stages:
        print(f" Stage {stage}: Success Rate = {results[stage]:.2f}")

    print("======================================")
    print(" Done.")
    print("======================================")
    


if __name__ == "__main__":
    main()
