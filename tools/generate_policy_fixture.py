#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax[cpu]==0.7.2",
#   "numpy==2.5.1",
#   "PyYAML==6.0.3",
#   "scipy==1.18.0",
# ]
# ///
"""Generate a deterministic one-step native-JAX CrowdNav policy fixture.

This uses the checked-out reference GNN and jax_qpth forward implementation and
evaluates the jax_clean_v2 risk-budget and radius-aware margin semantics from
inference semantic commit 4921e31:

    r_safe = robot_radius + human_radius + margin_base
             + margin_extra_max * sigmoid(human_rsafe_logit)

Run from the repository root:

    uv run tools/generate_policy_fixture.py
    uv run tools/generate_policy_fixture.py --check
    uv run tools/generate_policy_fixture.py --robot-type single_integrator
    uv run tools/generate_policy_fixture.py --robot-type single_integrator --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Mapping


os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax

jax.config.update("jax_enable_x64", True)

import jax.nn as jnn
import jax.numpy as jnp
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
from export_policy import (  # noqa: E402
    DEFAULT_ROBOT_TYPE,
    INFERENCE_SEMANTIC_COMMIT,
    MANIFEST_NAME,
    POLICY_PROFILES,
    REFERENCE_ROOT,
    _atomic_write,
    _mapping,
    _read_checkpoint,
    _validate_checkpoint_tree,
)

sys.path.insert(0, str(REFERENCE_ROOT))

from model import jax_actor_critic, jax_cvar_qp  # noqa: E402
from model.jax_gnn_encoder import spatio_temporal_graph_encode  # noqa: E402
from model.jax_ppo_base import activation, dense, mlp  # noqa: E402


DEFAULT_OUTPUT = ROOT / "tests" / "fixtures" / "crowdnav_policy_one_step.json"
FIXTURE_OUTPUTS = {
    "single_integrator": (
        ROOT / "tests" / "fixtures" / "crowdnav_policy_one_step_single_integrator.json"
    ),
    "unicycle": DEFAULT_OUTPUT,
}
FIXTURE_VERSION = 2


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


def _deterministic_history(
    history_len: int, obstacle_count: int, frame_dim: int, robot_type: str
) -> np.ndarray:
    if history_len != 3 or obstacle_count != 20 or frame_dim != 126:
        raise ValueError("the canonical fixture requires history=3, obstacles=20, frame_dim=126")

    dt = np.float32(0.1)
    robot_current = np.asarray([-2.1, -0.65], dtype=np.float32)
    robot_velocity = np.asarray([0.58, 0.14], dtype=np.float32)
    robot_theta_current = np.float32(0.27 if robot_type == "unicycle" else 0.0)
    robot_turn_rate = np.float32(0.18 if robot_type == "unicycle" else 0.0)
    robot_radius = np.float32(0.3)
    goal = np.asarray([4.15, 1.55], dtype=np.float32)

    obstacle_positions: list[np.ndarray] = []
    obstacle_velocities: list[np.ndarray] = []
    obstacle_radii: list[np.float32] = []
    golden_angle = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    for obstacle_id in range(obstacle_count):
        angle = np.float32(0.16) + np.float32(obstacle_id) * golden_angle
        distance = np.float32(0.95 + 0.145 * obstacle_id)
        direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float32)
        obstacle_positions.append(robot_current + distance * direction)

        speed = np.float32(0.16 + 0.035 * (obstacle_id % 6))
        velocity_angle = angle + np.float32(1.05 + 0.08 * (obstacle_id % 4))
        obstacle_velocities.append(
            speed
            * np.asarray([np.cos(velocity_angle), np.sin(velocity_angle)], dtype=np.float32)
        )
        obstacle_radii.append(np.float32(0.30 + 0.02 * (obstacle_id % 5)))

    frames = np.zeros((history_len, frame_dim), dtype=np.float32)
    for frame_index in range(history_len):
        age = np.float32(frame_index - (history_len - 1)) * dt
        robot_position = robot_current + age * robot_velocity
        robot_theta = robot_theta_current + age * robot_turn_rate
        frame = frames[frame_index]
        frame[0:2] = robot_position - goal
        frame[2:4] = robot_velocity
        frame[4] = robot_theta
        frame[5] = robot_radius

        for obstacle_id in range(obstacle_count):
            obstacle_position = (
                obstacle_positions[obstacle_id] + age * obstacle_velocities[obstacle_id]
            )
            offset = 6 + obstacle_id * 6
            frame[offset : offset + 2] = robot_position - obstacle_position
            frame[offset + 2 : offset + 4] = obstacle_velocities[obstacle_id]
            frame[offset + 4] = obstacle_radii[obstacle_id]
            frame[offset + 5] = np.float32(1.0)
    return frames


def _hparams(config: Mapping[str, Any]) -> SimpleNamespace:
    environment = _mapping(config["env"], "env")
    model = _mapping(config["model"], "model")
    actor = _mapping(model["actor"], "model.actor")
    frame_dim = int(model["obs_frame_dim"])
    return SimpleNamespace(
        act_dim=int(environment["act_dim"]),
        robot_type=str(model["robot_type"]),
        actor_act=str(actor["act"]),
        margin_base=float(actor["margin_base"]),
        margin_extra_max=float(actor["margin_extra_max"]),
        alpha=float(actor["alpha"]),
        beta_min=float(actor["beta_min"]),
        beta_max=float(actor["beta"]),
        lookahead_distance=float(actor["lookahead_distance"]),
        gmm_lateral_ratio=float(actor["gmm_lateral_ratio"]),
        qp_max_iter=int(actor["qp_max_iter"]),
        qp_eps=float(actor["qp_eps"]),
        qp_not_improved_lim=int(actor["qp_not_improved_lim"]),
        qp_verbose=int(actor["qp_verbose"]),
        qp_check_q_spd=bool(actor["qp_check_q_spd"]),
        qp_slack_weight=float(actor["qp_slack_weight"]),
        history_len=int(model["history_len"]),
        obs_frame_dim=frame_dim,
        num_humans=(frame_dim - 6) // 6,
        graph_hidden_dim=int(actor["graph_hidden_dim"]),
        graph_latent_dim=int(actor["graph_latent_dim"]),
        graph_layers=int(actor["graph_layers"]),
        position_scale=float(actor["position_scale"]),
        velocity_scale=float(actor["velocity_scale"]),
        qp_obs_top_k=int(actor["qp_obs_top_k"]),
    )


def _finite_list(value: Any, name: str) -> list[Any]:
    array = np.asarray(jax.device_get(value))
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array.tolist()


def _one_step_expected(params: Mapping[str, Any], hp: SimpleNamespace, frames: np.ndarray) -> dict[str, Any]:
    actor = params["actor"]
    observation_history = jnp.asarray(frames[None, :, :], dtype=jnp.float32)
    robot_latent, human_latents = spatio_temporal_graph_encode(
        actor["graph_encoder"],
        hp,
        observation_history,
        return_human_latents=True,
    )

    robot_hidden = activation(dense(actor["fc1"], robot_latent), hp.actor_act)
    nominal_body = mlp(actor["nominal_head"], robot_hidden, hp.actor_act)

    human_hidden = activation(dense(actor["human_fc1"], human_latents), hp.actor_act)
    beta_logits = dense(actor["human_beta_head"], human_hidden).squeeze(-1)
    safe_distance_logits = dense(actor["human_rsafe_head"], human_hidden).squeeze(-1)

    current = observation_history[:, -1, :]
    blocks = current[:, 6:].reshape((1, hp.num_humans, 6))
    robot_radius = current[:, 5:6]
    r_safe_all = (
        robot_radius
        + blocks[:, :, 4]
        + hp.margin_base
        + hp.margin_extra_max * jnn.sigmoid(safe_distance_logits)
    )
    active = jnp.clip(blocks[:, :, 5], 0.0, 1.0) > 0.5
    distance = jnp.linalg.norm(blocks[:, :, 0:2], axis=2)
    sort_key = jnp.where(active, distance, jnp.inf)
    _topk_values, topk_ids = jax.lax.top_k(-sort_key, hp.qp_obs_top_k)
    batch = jnp.arange(1)[:, None]
    topk_blocks = blocks[batch, topk_ids]
    beta_logits_topk = beta_logits[batch, topk_ids]
    topk_active = jnp.clip(topk_blocks[:, :, 5], 0.0, 1.0) > 0.5
    topk_active_float = topk_active.astype(beta_logits_topk.dtype)
    masked_logits = jnp.where(topk_active, beta_logits_topk, -1e9)
    beta_weights = jnn.softmax(masked_logits, axis=-1) * topk_active_float
    beta_weights = beta_weights / jnp.maximum(
        jnp.sum(beta_weights, axis=-1, keepdims=True), 1e-8
    )
    valid_count = jnp.sum(topk_active_float, axis=-1, keepdims=True)
    remaining_budget = jnp.maximum(hp.beta_max - hp.beta_min * valid_count, 0.0)
    beta_topk = jnp.where(
        topk_active,
        hp.beta_min + remaining_budget * beta_weights,
        hp.beta_min,
    )
    beta_all = jnp.full_like(beta_logits, hp.beta_min)
    beta_all = beta_all.at[batch, topk_ids].set(beta_topk)
    r_safe_topk = r_safe_all[batch, topk_ids]
    qp_observation = jnp.concatenate(
        [current[:, :6], topk_blocks.reshape((1, -1))], axis=1
    )

    theta = current[:, 4]
    cos_theta = jnp.cos(theta)
    sin_theta = jnp.sin(theta)
    nominal_world = jnp.stack(
        [
            cos_theta * nominal_body[:, 0] - sin_theta * nominal_body[:, 1],
            sin_theta * nominal_body[:, 0] + cos_theta * nominal_body[:, 1],
        ],
        axis=1,
    )
    qp_policy_action, qp_slack = jax_cvar_qp.solve_slack_qp(
        params,
        hp,
        qp_observation,
        nominal_world,
        beta_topk,
        r_safe_topk,
    )
    final_action = jax_actor_critic.policy_action_to_env_action(params, qp_policy_action)

    return {
        "robotLatent": _finite_list(robot_latent[0], "robotLatent"),
        "nominalBody": _finite_list(nominal_body[0], "nominalBody"),
        "nominalWorld": _finite_list(nominal_world[0], "nominalWorld"),
        "betaAll": _finite_list(beta_all[0], "betaAll"),
        "rSafeAll": _finite_list(r_safe_all[0], "rSafeAll"),
        "qpTopKIds": np.asarray(jax.device_get(topk_ids[0]), dtype=np.int32).tolist(),
        "qpObservation": _finite_list(qp_observation[0], "qpObservation"),
        "betaTopK": _finite_list(beta_topk[0], "betaTopK"),
        "rSafeTopK": _finite_list(r_safe_topk[0], "rSafeTopK"),
        "qpPolicyAction": _finite_list(qp_policy_action[0], "qpPolicyAction"),
        "qpSlack": _finite_list(qp_slack[0], "qpSlack"),
        "finalAction": _finite_list(final_action[0], "finalAction"),
    }


def _build_fixture(checkpoint_path: Path, manifest_path: Path) -> dict[str, Any]:
    config_path = checkpoint_path.with_name("config.yaml")
    config = _mapping(yaml.safe_load(config_path.read_bytes()), "config")
    payload, _checkpoint_bytes = _read_checkpoint(checkpoint_path)
    numpy_params = _mapping(payload["params"], "params")
    _validate_checkpoint_tree(numpy_params, config)
    params = {
        "actor": _to_jax_tree(numpy_params["actor"]),
        "action_low": jnp.asarray(numpy_params["action_low"]),
        "action_high": jnp.asarray(numpy_params["action_high"]),
    }
    hp = _hparams(config)
    frames = _deterministic_history(
        hp.history_len, hp.num_humans, hp.obs_frame_dim, hp.robot_type
    )

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["source"]["checkpointSha256"] != _file_sha256(checkpoint_path):
        raise ValueError("browser manifest and fixture checkpoint do not match")
    if manifest["config"]["robotType"] != hp.robot_type:
        raise ValueError("browser manifest and fixture robot type do not match")
    if manifest["source"]["inferenceSemanticCommit"] != INFERENCE_SEMANTIC_COMMIT:
        raise ValueError("browser manifest has the wrong inference semantic commit")

    return {
        "version": FIXTURE_VERSION,
        "name": "crowdnav-native-jax-one-step",
        "oracle": {
            "implementation": "native-jax",
            "jaxVersion": jax.__version__,
            "inferenceSemanticCommit": INFERENCE_SEMANTIC_COMMIT,
            "semantics": "top-k-beta-budget-radius-aware-margin-and-jax-qpth-forward",
            "safeDistanceFormula": (
                "robotRadius + humanRadius + marginBase + marginExtraMax * sigmoid(logit)"
            ),
            "referenceCheckoutCommit": manifest["source"]["referenceCommit"],
            "referenceCompatibility": {
                "jaxGnnEncoder": "current-reference-checkout",
                "jaxActorCritic": "current-reference-checkout",
                "jaxCvarQp": "current-jax-qpth-forward-path",
                "adaptiveRisk": "v2-formulas-applied-explicitly",
            },
            "moduleSha256": {
                "jaxGnnEncoder": _file_sha256(REFERENCE_ROOT / "model" / "jax_gnn_encoder.py"),
                "jaxCvarQp": _file_sha256(REFERENCE_ROOT / "model" / "jax_cvar_qp.py"),
                "jaxActorCritic": _file_sha256(
                    REFERENCE_ROOT / "model" / "jax_actor_critic.py"
                ),
                "jaxQpth": _file_sha256(REFERENCE_ROOT / "solver" / "jax_qpth" / "qp.py"),
            },
        },
        "model": {
            "robotType": hp.robot_type,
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
            "activeObstacleCount": hp.num_humans,
            "frames": frames.tolist(),
        },
        "expected": _one_step_expected(params, hp, frames),
        "tolerances": {
            "actorAbsolute": 1e-5,
            "actorRelative": 1e-4,
            "qpAbsolute": 1e-4,
            "finalActionAbsolute": 1e-4,
        },
    }


def _fixture_bytes(fixture: Mapping[str, Any]) -> bytes:
    return (json.dumps(fixture, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot-type",
        choices=tuple(POLICY_PROFILES),
        default=DEFAULT_ROBOT_TYPE,
        help=f"policy profile to evaluate (default: {DEFAULT_ROBOT_TYPE})",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--manifest", type=Path
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="verify the existing fixture without rewriting it"
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    profile = POLICY_PROFILES[args.robot_type]
    checkpoint = (args.checkpoint or profile["checkpoint"]).resolve()
    manifest = (args.manifest or profile["output_dir"] / MANIFEST_NAME).resolve()
    output = (args.output or FIXTURE_OUTPUTS[args.robot_type]).resolve()
    fixture = _build_fixture(checkpoint, manifest)
    if fixture["model"]["robotType"] != args.robot_type:
        raise ValueError(
            f"selected profile {args.robot_type!r} does not match fixture robot type "
            f"{fixture['model']['robotType']!r}"
        )
    expected_bytes = _fixture_bytes(fixture)
    if args.check:
        if output.read_bytes() != expected_bytes:
            raise ValueError(f"{output} does not match the native-JAX oracle")
        mode = "verified"
    else:
        _atomic_write(output, expected_bytes)
        mode = "generated and verified"
        if output.read_bytes() != expected_bytes:
            raise ValueError(f"failed to verify {output}")

    expected = fixture["expected"]
    print(f"{mode}: {output}")
    print(f"fixture sha256: {_sha256(expected_bytes)}")
    print(f"nominal body: {expected['nominalBody']}")
    print(f"QP policy action: {expected['qpPolicyAction']}")
    print(f"final action: {expected['finalAction']}")


if __name__ == "__main__":
    main()
