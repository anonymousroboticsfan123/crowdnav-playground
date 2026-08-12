#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax[cpu]==0.7.2",
#   "numpy==2.5.1",
#   "PyYAML==6.0.3",
# ]
# ///
"""Generate deterministic native-JAX PPO-GNN browser parity fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping


os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
from export_policy import (  # noqa: E402
    DEFAULT_ROBOT_TYPE,
    MANIFEST_NAME,
    PPO_GNN_POLICY_PROFILES,
    REFERENCE_ROOT,
    _atomic_write,
    _mapping,
    _read_checkpoint,
    _validate_checkpoint_tree,
)

sys.path.insert(0, str(REFERENCE_ROOT))

from model import jax_actor_critic, jax_ppo_gnn  # noqa: E402


FIXTURE_OUTPUTS = {
    "single_integrator": ROOT / "tests" / "fixtures" / "ppo_gnn_one_step_single_integrator.json",
    "unicycle": ROOT / "tests" / "fixtures" / "ppo_gnn_one_step_unicycle.json",
}
FIXTURE_VERSION = 1


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256(path.read_bytes())


def _to_jax_tree(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _to_jax_tree(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_to_jax_tree(child) for child in value]
    if isinstance(value, tuple):
        return tuple(_to_jax_tree(child) for child in value)
    if isinstance(value, np.ndarray):
        return jnp.asarray(value)
    raise TypeError(f"unsupported checkpoint value: {type(value).__name__}")


def _deterministic_history(robot_type: str) -> np.ndarray:
    history_len = 3
    obstacle_count = 20
    frame_dim = 126
    dt = np.float32(0.1)
    robot_current = np.asarray([-2.1, -0.65], dtype=np.float32)
    robot_velocity = np.asarray([0.58, 0.14], dtype=np.float32)
    robot_theta_current = np.float32(0.27 if robot_type == "unicycle" else 0.0)
    robot_turn_rate = np.float32(0.18 if robot_type == "unicycle" else 0.0)
    robot_radius = np.float32(0.3)
    goal = np.asarray([4.15, 1.55], dtype=np.float32)

    obstacle_positions = []
    obstacle_velocities = []
    obstacle_radii = []
    golden_angle = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    for obstacle_id in range(obstacle_count):
        angle = np.float32(0.16) + np.float32(obstacle_id) * golden_angle
        obstacle_distance = np.float32(0.95 + 0.145 * obstacle_id)
        direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float32)
        obstacle_positions.append(robot_current + obstacle_distance * direction)
        speed = np.float32(0.16 + 0.035 * (obstacle_id % 6))
        velocity_angle = angle + np.float32(1.05 + 0.08 * (obstacle_id % 4))
        obstacle_velocities.append(
            speed * np.asarray([np.cos(velocity_angle), np.sin(velocity_angle)], dtype=np.float32)
        )
        obstacle_radii.append(np.float32(0.30 + 0.02 * (obstacle_id % 5)))

    frames = np.zeros((history_len, frame_dim), dtype=np.float32)
    for frame_index in range(history_len):
        age = np.float32(frame_index - history_len + 1) * dt
        robot_position = robot_current + age * robot_velocity
        robot_theta = robot_theta_current + age * robot_turn_rate
        frame = frames[frame_index]
        frame[0:2] = robot_position - goal
        frame[2:4] = robot_velocity
        frame[4] = robot_theta
        frame[5] = robot_radius
        for obstacle_id in range(obstacle_count):
            obstacle_position = obstacle_positions[obstacle_id] + age * obstacle_velocities[obstacle_id]
            offset = 6 + obstacle_id * 6
            frame[offset : offset + 2] = robot_position - obstacle_position
            frame[offset + 2 : offset + 4] = obstacle_velocities[obstacle_id]
            frame[offset + 4] = obstacle_radii[obstacle_id]
            frame[offset + 5] = np.float32(1.0)
    return frames


def _finite_list(value: Any, name: str) -> list[Any]:
    array = np.asarray(jax.device_get(value))
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array.tolist()


def _build_fixture(robot_type: str) -> dict[str, Any]:
    profile = PPO_GNN_POLICY_PROFILES[robot_type]
    checkpoint_path = profile["checkpoint"]
    config_path = checkpoint_path.with_name("config.yaml")
    manifest_path = profile["output_dir"] / MANIFEST_NAME
    config = _mapping(yaml.safe_load(config_path.read_bytes()), "config")
    payload, _checkpoint_bytes = _read_checkpoint(checkpoint_path)
    numpy_params = _mapping(payload["params"], "params")
    _validate_checkpoint_tree(numpy_params, config)
    params = _to_jax_tree(numpy_params)

    model_config = _mapping(config["model"], "model")
    critic_config = _mapping(model_config["critic"], "model.critic")
    model_object = type(
        "Config",
        (),
        {**model_config, "actor": type("Actor", (), model_config["actor"])()},
    )()
    critic_object = type("Critic", (), critic_config)()
    hparams = jax_ppo_gnn.hparams_from_config(
        model_object,
        critic_object,
        act_dim=int(config["env"]["act_dim"]),
    )
    frames = _deterministic_history(robot_type)
    observation = jnp.asarray(frames.reshape((1, -1)), dtype=jnp.float32)
    robot_latent, policy_mean = jax_ppo_gnn._actor_outputs(params, hparams, observation)
    final_action = jax_actor_critic.policy_action_to_env_action(params, policy_mean)

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["source"]["checkpointSha256"] != _file_sha256(checkpoint_path):
        raise ValueError("browser manifest and PPO-GNN fixture checkpoint do not match")
    if manifest["config"]["modelType"] != "ppo_gnn":
        raise ValueError("browser manifest is not PPO-GNN")

    return {
        "version": FIXTURE_VERSION,
        "name": "crowdnav-native-jax-ppo-gnn-one-step",
        "oracle": {
            "implementation": "native-jax",
            "jaxVersion": jax.__version__,
            "semantics": "ppo-gnn-robot-latent-mean-and-tanh-action-scaling",
            "referenceCheckoutCommit": manifest["source"]["referenceCommit"],
            "moduleSha256": {
                "jaxPpoGnn": _file_sha256(REFERENCE_ROOT / "model" / "jax_ppo_gnn.py"),
                "jaxGnnEncoder": _file_sha256(REFERENCE_ROOT / "model" / "jax_gnn_encoder.py"),
                "jaxActorCritic": _file_sha256(REFERENCE_ROOT / "model" / "jax_actor_critic.py"),
            },
        },
        "model": {
            "robotType": robot_type,
            "manifest": manifest_path.relative_to(ROOT).as_posix(),
            "manifestSha256": _sha256(manifest_bytes),
            "weightsSha256": manifest["sha256"],
            "checkpointSha256": manifest["source"]["checkpointSha256"],
            "checkpointStep": manifest["source"]["checkpointStep"],
        },
        "input": {
            "dtype": "float32",
            "shape": list(frames.shape),
            "historyOrder": "oldest-to-newest",
            "activeObstacleCount": 20,
            "frames": frames.tolist(),
        },
        "expected": {
            "robotLatent": _finite_list(robot_latent[0], "robotLatent"),
            "policyMean": _finite_list(policy_mean[0], "policyMean"),
            "finalAction": _finite_list(final_action[0], "finalAction"),
        },
        "tolerances": {
            "actorAbsolute": 1e-5,
            "actorRelative": 1e-4,
            "finalActionAbsolute": 1e-5,
        },
    }


def _fixture_bytes(fixture: Mapping[str, Any]) -> bytes:
    return (json.dumps(fixture, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot-type",
        choices=tuple(PPO_GNN_POLICY_PROFILES),
        default=DEFAULT_ROBOT_TYPE,
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = (args.output or FIXTURE_OUTPUTS[args.robot_type]).resolve()
    expected = _fixture_bytes(_build_fixture(args.robot_type))
    if args.check:
        if output_path.read_bytes() != expected:
            raise ValueError(f"{output_path} does not match native JAX PPO-GNN")
        mode = "verified"
    else:
        _atomic_write(output_path, expected)
        mode = "generated"
    print(f"{mode} native-JAX PPO-GNN fixture: {output_path}")


if __name__ == "__main__":
    main()
