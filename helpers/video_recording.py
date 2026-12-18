import shutil
import subprocess
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Iterator
from tempfile import TemporaryFile

import numpy as np
import pybullet as p


@dataclass(frozen=True)
class VideoRecordingConfig:
    width: int = 1920
    height: int = 1080
    fps: int = 30
    camera_distance: float = 2.0
    camera_yaw: float = -30.0
    camera_pitch: float = -20.0
    camera_target: tuple[float, float, float] = (
        0.0, 0.0, 0.5
    )
    field_of_view: float = 60.0
    near_plane: float = 0.01
    far_plane: float = 100.0


def validate_video_config(config: VideoRecordingConfig, control_frequency: int) -> None:
    if config.width <= 0 or config.height <= 0:
        raise ValueError("Video dimensions must be positive.")

    if config.width % 2 or config.height % 2:
        raise ValueError("Video dimensions must be even.")

    if not 0 < config.fps <= control_frequency:
        raise ValueError(f"Video FPS must be between 1 and {control_frequency}.")

    if config.camera_distance <= 0:
        raise ValueError("Field or vide must be between 0 and 180 degrees.")

    if not 0 < config.field_of_view < 180:
        raise ValueError("Field of view must be between 0 and 180 degrees.")

    if not 0 < config.near_plane < config.far_plane:
        raise ValueError("Invalid camera clipping planes.")


def create_video_path(output_directory: str | Path) -> Path:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    return output_directory / f"simulation_{timestamp}.mp4"


def create_camera_matrices(
    physics_client_id: int,
    config: VideoRecordingConfig
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=config.camera_target,
        distance=config.camera_distance,
        yaw=config.camera_yaw,
        pitch=config.camera_pitch,
        roll=0.0,
        upAxisIndex=2,
        physicsClientId=physics_client_id
    )

    projection_matrix = p.computeProjectionMatrixFOV(
        fov=config.field_of_view,
        aspect=config.width / config.height,
        nearVal=config.near_plane,
        farVal=config.far_plane
    )

    return view_matrix, projection_matrix


def is_video_frame_due(step_index: int, control_frequency: int, video_fps: int) -> bool:
    if step_index == 0:
        return True

    current_frame_index = step_index * video_fps // control_frequency

    previous_frame_index = (step_index - 1) * video_fps // control_frequency

    return current_frame_index > previous_frame_index


def capture_video_frame(
    physics_client_id: int,
    config: VideoRecordingConfig,
    view_matrix: tuple[float, ...],
    projection_matrix: tuple[float, ...]
) -> np.ndarray:
    width, height, rgba, _, _ = p.getCameraImage(
        width=config.width,
        height=config.height,
        viewMatrix=view_matrix,
        projectionMatrix=projection_matrix,
        shadow=1,
        renderer=p.ER_TINY_RENDERER,
        physicsClientId=physics_client_id
    )

    rgba_image = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)

    return np.ascontiguousarray(rgba_image[:, :, :3])

def read_encoder_error(error_log: BinaryIO, return_code: int) -> str:
    error_log.seek(0)
    error_message = error_log.read().decode("utf-8", errors="replace").strip()

    return(
        f"FFmpeg failed with exit code {return_code}, \n"
        f"{error_message or 'No diagnostic information available.'}"
    )


@contextmanager
def open_video_stream(output_path: Path, config: VideoRecordingConfig) -> Iterator[BinaryIO]:

    ffmpeg_executable = shutil.which("ffmpeg")

    if ffmpeg_executable is None:
        raise RuntimeError("FFmpeg is required for video recording.")

    command = [
        ffmpeg_executable,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-n",
        "-f", "rawvideo",
        "-pixel_format", "rgb24",
        "-video_size", f"{config.width}x{config.height}",
        "-framerate", str(config.fps),
        "-i", "pipe:0",
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path)
    ]

    with TemporaryFile(mode="w+b") as error_log:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=error_log)

        assert encoder.stdin is not None

        try:
            yield encoder.stdin
            encoder.stdin.close()
        except BrokenPipeError as error:
            with suppress(BrokenPipeError):
                encoder.stdin.close()
            return_code = encoder.wait()
            raise RuntimeError(read_encoder_error(error_log, return_code)) from error
        except BaseException:
            if encoder.poll() is None:
                encoder.kill()
            with suppress(BrokenPipeError):
                encoder.stdin.close()
            encoder.wait()
            raise
        return_code = encoder.wait()

        if return_code != 0:
            raise RuntimeError(read_encoder_error(error_log, return_code))

def write_video_frame(video_stream: BinaryIO, frame: np.ndarray, config: VideoRecordingConfig) -> None:
    expected_shape = (config.height, config.width, 3)

    if frame.shape != expected_shape:
        raise ValueError(
            f"Invalid video frame shape: {frame.shpae}. "
            f"Expected: {expected_shape}."
        )

    if frame.dtype != np.uint8:
        raise ValueError(f"Invalid video frame dtype: {frame.dtype}.")

    video_stream.write(frame.tobytes())
