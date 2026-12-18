# Quadrotor Recovery Reinforcement Learning Lab
**QRLab** is a PyBulled-based Python framework for Reinforcement Learning (RL) applied for quadrotor control. It provides policy training for Crazyflie, simulation evaluation, data logging and video recording, and tools for exporting trained neural networks to C for embedded integration.

## Features
- Reinforcement Learning training with Stable-Baselines3: PPO, SAC, DDPG and TD3, and Gymnasium.
- Quadrotor recovery training and simulation environment with randomized initial conditions and mass and inertia randomization.
- Policy evaluation, CSV data login and headless MP4 video recording.
- TensorBoard training logs and plotting utilities.
- Optional PPO hyperparameter optimization with Optuna.
- Optional C-source generation from compatible PPO actor networks for integration with real Crazyflie firmware.

## Requirements
- Python 3.10 or later (validates on Python 3.10.21 under GNU/Linux).
- `uv` for environment dependency management.
- FFmpeg with H.264 (`libx264`) support for video recording: `ffprobe` is useful for inspecting recorded videos.
> On Debian or Ubuntu, FFmpeg can be installed with:
```bash
sudo apt install ffmpeg
```

PyTorch supports different CPU and accelerator distributions. Consult the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) if a hardware-specific installation is needed. _GPU execution is not required for QRLab_.

## Installation
### From source
Clone the repository and create the project environment using the committed lockfile:
```bash
git clone https://github.com/faustoLagos/QRLab.git
cd QRLab
uv sync --locked --python 3.10
```

To install all optional dependencies:
```bash
uv sync --locked --python 3.10 --all-extras
```

Individual optional dependency groups are available:
| **Extra**      | **Purpose**                                  |
|----------------|----------------------------------------------|
| `optimization` | Optuna-based PPO hyperparameter optimization |
| `appearance`   | Rich, Textual and Aquarel utilities          |
| `firmware`     | Crazyflie neural-network C-code generation   |
|----------------|----------------------------------------------|

For example:
```bash
uv sync --locked --extra optimization --extra firmware
```

### From a whell
Build the distribution from a clean checkout:
```bash
uv build
```

From a separate working directory, create an isolated environment and install the generated wheel (replace `/path/to/QRLab` with the checkout path):
```bash
uv venv --python 3.10 .venv

uv pip install --python .venv/bin/python \
/path/to/QRLab/dist/qrlab-1.0.0-py3-none-any.whl

uv pip check --python .venv/bin/python
```

To install the wheel with all extras instead:
```bash
uv pip install --python .venv/bin/python \
"qrlab[optimization,appearance,firmware] @ file:///path/to/QRLab/dist/qrlab-1.0.0-py3-none-any-whl"
```
The wheel resolves dependencies from its declared requirements. Source installation with `uv sync --locked` uses the committed dependency resolution.

The examples below use `uv run` from the source checkout. When using a separately installed wheel, replace `uv run --locked python` with the Python executable from the installation environment. Optional commands require their corresponding extras.
