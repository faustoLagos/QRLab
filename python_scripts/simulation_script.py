#!/usr/bin/env python3
import argparse
import time
import numpy as np
from stable_baselines3 import PPO, SAC, DDPG, TD3
from python_scripts.Logger import Logger
from environments.utils.enums import ActionType
from helpers.cast import str2bool, in_degrees
from environments import environment_map
from contextlib import nullcontext
from helpers.simulation import sync, get_policy
from helpers.video_recording import (
    VideoRecordingConfig,
    validate_video_config,
    create_video_path,
    create_camera_matrices,
    is_video_frame_due,
    capture_video_frame,
    open_video_stream,
    write_video_frame
)


def quat_xyzw_conjugate(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=np.float64).reshape(4)
    return  np.array([-x, -y, -z, w], dtype=np.float64)


def rotate_vector_by_quaternion(v: np.ndarray, q: np.ndarray) -> np.ndarray:
    u = q[0:3]
    s = q[3]

    uv = np.cross(u, v)
    uuv = np.cross(u, uv)

    return v + 2.0 * (s * uv + uuv)


def run_simulation(
        test_env,
        policy_path,
        algorithm='ppo',
        model='best_model.zip',
        gui=True,
        record_video=False,
        simulation_length=20,
        reset=False,
        save=False,
        plot=False,
        debug=False,
        comment="",
        video_config: VideoRecordingConfig | None = None
):
    """
    Runs a simulation using the provided environment, policy, and specified parameters.

    The function initializes the test environment with specific configurations, prepares the policy using
    the selected reinforcement learning algorithm and model, and iteratively steps through the simulation while
    logging data, rendering the GUI, and handling state updates. It supports recording videos of the simulation,
    debugging outputs, and optional resetting when the simulation terminates. Additionally, it provides options
    to plot and save logged data after the simulation ends.

    Args:
        test_env: The environment class to be used for simulation.
        policy_path: Path to the directory containing the policy model.
        algorithm: The RL algorithm to use for simulation (default: 'ppo').
        model: The specific model file to load within the policy directory (default: 'best_model.zip').
        gui: Whether to enable GUI rendering during simulation (default: True).
        record_video: Whether to record the video of the simulation (default: False).
        simulation_length: Length of the simulation in seconds (default: 20).
        reset: Whether to reset the environment upon termination (default: False).
        save: Whether to save logged data as a CSV (default: False).
        plot: Whether to plot logged data graphs after simulation (default: False).
        debug: Whether to enable detailed debug outputs during simulation (default: False).
        comment: Additional comments to include in the saved logs (default: "").
        obs_delay_s: Seconds to delay the observation vector by (default: 0.0).
        wind: Dictionary containing wind parameters for simulation (default: None).

    Raises:
        KeyError: If the specified algorithm is not available in the model_map dictionary.

    Returns:
        None
    """

    model_map = {
        'ppo': PPO,
        'sac': SAC,
        'ddpg': DDPG,
        'td3': TD3
    }

    policy = get_policy(model_map[algorithm], policy_path, model)

    try:
        test_env = test_env(
            initial_xyzs=np.array([[0.0, 0.0, 0.1]]),
            initial_rpys=np.array([[0.0, 0.0, 0.0]]),
            gui=gui,
            action_space=ActionType('rpm'),
            )

        logger = Logger(
            logging_freq_hz=int(test_env.CTRL_FREQ),
            num_drones=1,
            output_folder=policy_path,
            colab=False
            )

        video_config = (video_config if video_config is not None else VideoRecordingConfig())
        video_context = nullcontext(None)
        video_path = None

        if record_video:
            validate_video_config(config=video_config, control_frequency=test_env.CTRL_FREQ)
            video_path = create_video_path(policy_path)
            video_context = open_video_stream(output_path=video_path, config=video_config)

        obs, info = test_env.reset()

        simulation_seconds = simulation_length * test_env.CTRL_FREQ

        physics_client_id = test_env.getPyBulletClient()

        if record_video:
            view_matrix, projection_matrix = (
                create_camera_matrices(
                    physics_client_id=physics_client_id,
                    config=video_config
                )
            )

        with video_context as video_stream:

            start = time.time()

            for i in range(simulation_seconds):

                if (
                    video_stream is not None
                    and is_video_frame_due(
                        step_index=i,
                        control_frequency=test_env.CTRL_FREQ,
                        video_fps=video_config.fps
                    )
                ):
                    frame = capture_video_frame(
                        physics_client_id=physics_client_id,
                        config=video_config,
                        view_matrix=view_matrix,
                        projection_matrix=projection_matrix
                    )

                    write_video_frame(video_stream=video_stream, frame=frame, config=video_config)

                clipped_actions, _states = policy.predict(obs, deterministic=True)

                obs, reward, terminated, truncated, info = test_env.step(clipped_actions)

                state = test_env._getDroneStateVector(0)
                position = state[0:3]
                quaternion = state[3:7]
                rpy = state[7:10]
                linear_velocity = state[10:13]
                angular_velocity = rotate_vector_by_quaternion(state[13:16], quat_xyzw_conjugate(quaternion))
                clipped_rpm = state[16:20].squeeze()

                if debug:
                    print(f"""
#################################################################
Observations:
Position: {obs[0][0:3]}
Orientation: {in_degrees(obs[0][3:6])}
Linear Velocity: {obs[0][6:9]}
Angular Velocity: {obs[0][9:12]}
-----------------------------------------------------------------
Raw Actions Clipped: type {type(clipped_actions)} value {clipped_actions}
Raw RPM Clipped: {clipped_rpm}
Terminated: {terminated}
Truncated: {truncated}
-----------------------------------------------------------------
Policy Architecture: {policy.policy}
#################################################################
""")

                logger.log(
                    drone=0,
                    timestamp=i / test_env.CTRL_FREQ,
                    state=np.hstack([position,
                                     quaternion,
                                     rpy,
                                     linear_velocity,
                                     angular_velocity,
                                     clipped_rpm
                    ]),
                    reward=reward,
                    control=np.zeros(12)
                )

                if gui:
                    test_env.render()
                    print(terminated)
                    sync(i, start, test_env.CTRL_TIMESTEP)

                if reset and terminated:
                    obs, info = test_env.reset(seed=42, options={})

    finally:
        test_env.close()

    if video_path is not None:
        print(f"Video saved to: {video_path}")

    if plot:
        logger.plot_position_and_orientation()
        # logger.plot_instantaneous_reward()
        # logger.plot()
        # logger.plot_pwms()
        # logger.plot_trajectory()

    if save:
        logger.save_as_csv(comment)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run a simulation given a trained policy")
    parser.add_argument('--policy_path', help='The path to a zip file containing the trained policy')
    parser.add_argument('--model', help='The zip file containing the trained policy')
    parser.add_argument('--algorithm', default='ppo', help='The algorithm used for training')
    parser.add_argument(
        '--test_env',
        default='RecoveryEnv',
        type=str,
        help='The name of the environment to learn'
        )
    parser.add_argument('--simulation-length', default=20, type=int, help='The length of the simulation in seconds')
    parser.add_argument(
        '--reset',
        default=False,
        type=str2bool,
        help="If you want to reset the environment, every time that the drone achieve the target position"
        )
    parser.add_argument(
        '--save',
        default=False,
        type=str2bool,
        help='Allow to save the trained data using csv and npy files'
        )
    parser.add_argument('--comment', default="", type=str, help="A comment to describe de simulation saved data")
    parser.add_argument('--gui', default=True, type=str2bool, help="Shows the simulation GUI")
    parser.add_argument('--plot', default=False, type=str2bool, help="If are shown demo plots")
    parser.add_argument('--debug', default=False, type=str2bool, help="Prints debug information")
    parser.add_argument('--record-video', default=False, type=str2bool, help="Record simulation video")

    video_group = parser.add_argument_group("Video recording configuration")

    video_group.add_argument("--video-width", type=int, default=1920)
    video_group.add_argument("--video-height", type=int, default=1080)
    video_group.add_argument("--video-fps", type=int, default=30)
    video_group.add_argument("--camera-distance", type=float, default=2.0)
    video_group.add_argument("--camera-yaw", type=float, default=-30)
    video_group.add_argument("--camera-pitch", type=float, default=-20)
    video_group.add_argument("--camera-target", nargs=3, type=float, default=(0.0, 0.0, 0.5), metavar=("X", "Y", "Z"))
    video_group.add_argument("--camera-fov", type=float, default=60.0)

    args = parser.parse_args()

    video_config = VideoRecordingConfig(
        width=args.video_width,
        height=args.video_height,
        fps=args.video_fps,
        camera_distance=args.camera_distance,
        camera_yaw=args.camera_yaw,
        camera_pitch=args.camera_pitch,
        camera_target=tuple(args.camera_target),
        field_of_view=args.camera_fov
    )

    environment_class = environment_map.get(args.test_env)
    if environment_class is None:
        raise ValueError(f"Unknown environment: {args.test_env}")

    run_simulation(
        test_env=environment_class,
        policy_path=args.policy_path,
        algorithm=args.algorithm,
        model=args.model,
        gui=args.gui,
        record_video=args.record_video,
        simulation_length=args.simulation_length,
        reset=args.reset,
        save=args.save,
        comment=args.comment,
        plot=args.plot,
        debug=args.debug,
        video_config=video_config
    )
