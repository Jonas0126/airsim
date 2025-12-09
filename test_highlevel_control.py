import airsim
import time


def main():
    # --------------------------------------------------------
    # Connect
    # --------------------------------------------------------
    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)

    print("Connected to AirSim.")

    # Reset drone
    client.reset()
    client.enableApiControl(True)
    client.armDisarm(True)

    # --------------------------------------------------------
    # Put drone into air slightly to avoid ground contact bug
    # --------------------------------------------------------
    client.simSetVehiclePose(
        airsim.Pose(airsim.Vector3r(0, 0, -0.5), airsim.to_quaternion(0, 0, 0)),
        ignore_collision=True
    )
    time.sleep(1)

    print("Starting manual velocity test...")

    # --------------------------------------------------------
    # Test parameters
    # --------------------------------------------------------
    step_length = 0.1   # 100ms command
    vx = 0.0            # body frame forward
    vy = 0.0            # body frame right
    vz = -0.2        # upward (AirSim uses NED → z negative is up, positive is down)
    yaw_rate = 0.0      # rad/s rotation

    print("Applying velocity commands:")
    print(f"vx = {vx}, vy = {vy}, vz = {vz}, yaw_rate = {yaw_rate}")

    # --------------------------------------------------------
    # Send repeated velocity commands
    # --------------------------------------------------------
    for i in range(50):     # 50 × 0.1s = 5 seconds
        client.moveByVelocityBodyFrameAsync(
            vx,
            vy,
            vz,
            step_length,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=yaw_rate)
        ).join()
        time.sleep(step_length)

        # Read position for debug
        state = client.getMultirotorState()
        pos = state.kinematics_estimated.position
        print(f"Step {i:02d} | Pos: x={pos.x_val:.2f}, y={pos.y_val:.2f}, z={pos.z_val:.2f}")

    print("Test finished.")

    # --------------------------------------------------------
    # Release control
    # --------------------------------------------------------
    client.armDisarm(False)
    client.enableApiControl(False)
    print("Released control.")


if __name__ == "__main__":
    main()
