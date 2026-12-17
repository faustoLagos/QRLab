import shutil
import subprocess
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Iterator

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


def validate_video_config()
