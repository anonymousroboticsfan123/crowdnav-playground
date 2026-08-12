#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "numpy>=1.26,<3",
#   "PyYAML>=6,<7",
# ]
# ///
"""Export deterministic JAX CrowdNav actors to browser-loadable float32 assets.

Run from the repository root:

    uv run tools/export_policy.py
    uv run tools/export_policy.py --check
    uv run tools/export_policy.py --robot-type single_integrator
    uv run tools/export_policy.py --robot-type single_integrator --check
    uv run tools/export_policy.py --method ppo_gnn --robot-type unicycle
    uv run tools/export_policy.py --method ppo_gnn --robot-type single_integrator

The source checkpoint is a Python pickle, but this exporter never uses the
general-purpose pickle loader.  Its restricted unpickler permits only the two
NumPy constructors used by this checkpoint and the decoded object tree is
validated before any tensors are accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import subprocess
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_CANDIDATES = (ROOT / "crowd_env", ROOT.parent / "crowd_env")
REFERENCE_ROOT = next(
    (candidate for candidate in REFERENCE_CANDIDATES if (candidate / ".git").exists()),
    REFERENCE_CANDIDATES[0],
)
UNICYCLE_CHECKPOINT_DIR_NAME = (
    "diffcvar_qp_reward_003_top3_bf010_buf000-diff_cvar_gnn-bs4096-ep4-"
    "lr1.0e-04-ent0.01-braxppo"
)
SINGLE_INTEGRATOR_CHECKPOINT_DIR_NAME = (
    "single_diffcvar_top3_bf010_buf000_rw003-diff_cvar_gnn-bs4096-ep4-"
    "lr1.0e-04-ent0.01-braxppo"
)
PPO_GNN_UNICYCLE_CHECKPOINT_DIR_NAME = (
    "uni_ppo_gnn_bf010_buf000-ppo_gnn-bs4096-ep4-lr1.0e-04-ent0.01-braxppo"
)
PPO_GNN_SINGLE_INTEGRATOR_CHECKPOINT_DIR_NAME = (
    "single_ppo_gnn_bf010_buf000-ppo_gnn-bs4096-ep4-lr1.0e-04-ent0.01-braxppo"
)
DEFAULT_OUTPUT_DIR = ROOT / "app" / "assets" / "models" / "crowdnav"
DEFAULT_CHECKPOINT = (
    REFERENCE_ROOT
    / "analysis"
    / "ablation_data"
    / UNICYCLE_CHECKPOINT_DIR_NAME
    / "ckpt_14336000.pkl"
)
DIFF_CVAR_POLICY_PROFILES = {
    "single_integrator": {
        "checkpoint": (
            REFERENCE_ROOT
            / "analysis"
            / "ablation_data"
            / "si"
            / SINGLE_INTEGRATOR_CHECKPOINT_DIR_NAME
            / "ckpt_10649600.pkl"
        ),
        "output_dir": DEFAULT_OUTPUT_DIR / "single_integrator",
    },
    "unicycle": {
        "checkpoint": DEFAULT_CHECKPOINT,
        "output_dir": DEFAULT_OUTPUT_DIR,
    },
}
PPO_GNN_POLICY_PROFILES = {
    "single_integrator": {
        "checkpoint": (
            REFERENCE_ROOT
            / "analysis"
            / "ablation_data"
            / "si"
            / PPO_GNN_SINGLE_INTEGRATOR_CHECKPOINT_DIR_NAME
            / "ckpt_17612800.pkl"
        ),
        "output_dir": DEFAULT_OUTPUT_DIR / "ppo_gnn" / "single_integrator",
    },
    "unicycle": {
        "checkpoint": (
            REFERENCE_ROOT
            / "analysis"
            / "ablation_data"
            / PPO_GNN_UNICYCLE_CHECKPOINT_DIR_NAME
            / "ckpt_14745600.pkl"
        ),
        "output_dir": DEFAULT_OUTPUT_DIR / "ppo_gnn" / "unicycle",
    },
}
POLICY_METHOD_PROFILES = {
    "diff_cvar_rl": DIFF_CVAR_POLICY_PROFILES,
    "ppo_gnn": PPO_GNN_POLICY_PROFILES,
}
# Backwards-compatible import for the existing Diff-CVaR fixture generator.
POLICY_PROFILES = DIFF_CVAR_POLICY_PROFILES
DEFAULT_ROBOT_TYPE = "unicycle"
DEFAULT_METHOD = "diff_cvar_rl"

CHECKPOINT_FORMAT = "jax_diff_cvar_params_v1"
INFERENCE_SEMANTIC_COMMIT = "4921e3195621cf9f3c026e8be152ee392ae905cc"
MANIFEST_VERSION = 2
BINARY_NAME = "policy.f32.bin"
MANIFEST_NAME = "policy.manifest.json"
MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024


def _numpy_from_buffer(buffer: bytes, dtype: np.dtype[Any], shape: Sequence[int], order: str) -> np.ndarray:
    """Narrow replacement for NumPy's private pickle reconstruction helper."""

    if not isinstance(buffer, bytes):
        raise pickle.UnpicklingError("NumPy array buffer must be immutable bytes")
    dtype = np.dtype(dtype)
    if dtype.hasobject or dtype.kind != "f" or dtype.itemsize != 4:
        raise pickle.UnpicklingError(f"only float32 arrays are allowed, got {dtype}")
    if order not in ("C", "F"):
        raise pickle.UnpicklingError(f"unsupported array order: {order!r}")
    if not isinstance(shape, tuple) or not all(isinstance(value, int) and value >= 0 for value in shape):
        raise pickle.UnpicklingError(f"invalid array shape: {shape!r}")
    expected_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if expected_bytes != len(buffer):
        raise pickle.UnpicklingError(
            f"array buffer has {len(buffer)} bytes but shape {shape} requires {expected_bytes}"
        )
    return np.frombuffer(buffer, dtype=dtype).reshape(shape, order=order)


class _RestrictedCheckpointUnpickler(pickle.Unpickler):
    """Allow only the NumPy primitives present in the trusted checkpoint format."""

    def find_class(self, module: str, name: str) -> Any:
        if module in ("numpy.core.numeric", "numpy._core.numeric") and name == "_frombuffer":
            return _numpy_from_buffer
        if module == "numpy" and name == "dtype":
            return np.dtype
        raise pickle.UnpicklingError(f"blocked pickle global: {module}.{name}")

    def persistent_load(self, pid: object) -> Any:
        raise pickle.UnpicklingError(f"persistent pickle IDs are not supported: {pid!r}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_checkpoint(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    if len(raw) > MAX_CHECKPOINT_BYTES:
        raise ValueError(f"checkpoint is unexpectedly large: {len(raw)} bytes")
    handle = io.BytesIO(raw)
    payload = _RestrictedCheckpointUnpickler(handle).load()
    if handle.read(1):
        raise ValueError("checkpoint contains trailing data")
    if not isinstance(payload, dict) or set(payload) != {"format", "params", "step"}:
        raise ValueError("checkpoint must contain exactly format, params, and step")
    if payload["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format: {payload['format']!r}")
    if not isinstance(payload["step"], int) or payload["step"] < 0:
        raise ValueError("checkpoint step must be a non-negative integer")
    if not isinstance(payload["params"], dict):
        raise ValueError("checkpoint params must be a mapping")
    return payload, raw


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a mapping")
    return value


def _sequence(value: Any, path: str, length: int) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{path} must contain exactly {length} items")
    return value


def _number(mapping: Mapping[str, Any], key: str, path: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path}.{key} must be numeric")
    return float(value)


def _integer(mapping: Mapping[str, Any], key: str, path: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path}.{key} must be an integer")
    return int(value)


def _text(mapping: Mapping[str, Any], key: str, path: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{path}.{key} must be text")
    return value


def _array(value: Any, path: str, shape: tuple[int, ...]) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise ValueError(f"{path} must be a NumPy array")
    if value.dtype != np.dtype("float32"):
        raise ValueError(f"{path} must be float32, got {value.dtype}")
    if value.shape != shape:
        raise ValueError(f"{path} must have shape {shape}, got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{path} contains non-finite values")
    return value


def _validate_linear(value: Any, path: str, out_dim: int, in_dim: int) -> None:
    layer = _mapping(value, path)
    if set(layer) != {"bias", "weight"}:
        raise ValueError(f"{path} must contain exactly bias and weight")
    _array(layer["bias"], f"{path}.bias", (out_dim,))
    _array(layer["weight"], f"{path}.weight", (out_dim, in_dim))


def _validate_diff_cvar_checkpoint_tree(
    params: Mapping[str, Any], config: Mapping[str, Any]
) -> None:
    if set(params) != {"action_high", "action_low", "actor", "critic"}:
        raise ValueError("checkpoint params have an unexpected top-level structure")

    model = _mapping(config.get("model"), "model")
    environment = _mapping(config.get("env"), "env")
    actor_config = _mapping(model.get("actor"), "model.actor")
    actor = _mapping(params["actor"], "params.actor")
    expected_actor_keys = {
        "fc1",
        "gmm_variances",
        "gmm_weights",
        "graph_encoder",
        "human_beta_head",
        "human_fc1",
        "human_rsafe_head",
        "logstd",
        "nominal_head",
    }
    if set(actor) != expected_actor_keys:
        raise ValueError(f"checkpoint actor keys differ from expected: {sorted(actor)}")

    if not bool(actor_config.get("learn_beta", True)):
        raise ValueError("browser deployment requires model.actor.learn_beta=true")
    if not bool(actor_config.get("learn_r_safe", True)):
        raise ValueError("browser deployment requires model.actor.learn_r_safe=true")

    action_dim = _integer(environment, "act_dim", "env")
    latent_dim = _integer(actor_config, "graph_latent_dim", "model.actor")
    graph_hidden_dim = _integer(actor_config, "graph_hidden_dim", "model.actor")
    graph_layers = _integer(actor_config, "graph_layers", "model.actor")
    hidden_dim = _integer(actor_config, "hidden_dim", "model.actor")
    control_hidden_dim = _integer(actor_config, "control_hidden_dim", "model.actor")
    scalar_hidden_dim = _integer(actor_config, "scalar_hidden_dim", "model.actor")

    _array(params["action_low"], "params.action_low", (action_dim,))
    _array(params["action_high"], "params.action_high", (action_dim,))
    _array(actor["logstd"], "params.actor.logstd", (action_dim,))
    _validate_linear(actor["fc1"], "params.actor.fc1", hidden_dim, latent_dim)
    _validate_linear(actor["human_fc1"], "params.actor.human_fc1", scalar_hidden_dim, latent_dim)
    _validate_linear(actor["human_beta_head"], "params.actor.human_beta_head", 1, scalar_hidden_dim)
    _validate_linear(actor["human_rsafe_head"], "params.actor.human_rsafe_head", 1, scalar_hidden_dim)

    nominal_head = _sequence(actor["nominal_head"], "params.actor.nominal_head", 2)
    _validate_linear(nominal_head[0], "params.actor.nominal_head.0", control_hidden_dim, hidden_dim)
    _validate_linear(nominal_head[1], "params.actor.nominal_head.1", action_dim, control_hidden_dim)

    graph_encoder = _mapping(actor["graph_encoder"], "params.actor.graph_encoder")
    if set(graph_encoder) != {"layers"}:
        raise ValueError("params.actor.graph_encoder must contain exactly layers")
    layers = _sequence(
        graph_encoder["layers"], "params.actor.graph_encoder.layers", graph_layers
    )
    for index, value in enumerate(layers):
        path = f"params.actor.graph_encoder.layers.{index}"
        layer = _mapping(value, path)
        if set(layer) != {"psi1", "psi2", "psi3"}:
            raise ValueError(f"{path} must contain exactly psi1, psi2, and psi3")
        node_dim = 3 if index == 0 else latent_dim
        psi1 = _sequence(layer["psi1"], f"{path}.psi1", 2)
        psi2 = _sequence(layer["psi2"], f"{path}.psi2", 2)
        psi3 = _sequence(layer["psi3"], f"{path}.psi3", 2)
        _validate_linear(psi1[0], f"{path}.psi1.0", graph_hidden_dim, 2 * node_dim + 6)
        _validate_linear(psi1[1], f"{path}.psi1.1", latent_dim, graph_hidden_dim)
        _validate_linear(psi2[0], f"{path}.psi2.0", latent_dim, latent_dim)
        _validate_linear(psi2[1], f"{path}.psi2.1", 1, latent_dim)
        _validate_linear(psi3[0], f"{path}.psi3.0", graph_hidden_dim, latent_dim)
        _validate_linear(psi3[1], f"{path}.psi3.1", latent_dim, graph_hidden_dim)

    gmm_weights = [float(value) for value in _sequence(
        actor_config["gmm_weights"], "model.actor.gmm_weights", 3
    )]
    gmm_stds = [float(value) for value in _sequence(
        actor_config["gmm_stds"], "model.actor.gmm_stds", 3
    )]
    checkpoint_weights = _array(actor["gmm_weights"], "params.actor.gmm_weights", (3,))
    checkpoint_variances = _array(actor["gmm_variances"], "params.actor.gmm_variances", (3,))
    np.testing.assert_allclose(checkpoint_weights, np.asarray(gmm_weights, dtype=np.float32))
    np.testing.assert_allclose(
        checkpoint_variances, np.square(np.asarray(gmm_stds, dtype=np.float32))
    )

    robot = _mapping(config.get("robot"), "robot")
    robot_type = _text(robot, "type", "robot")
    model_robot_type = _text(model, "robot_type", "model")
    if robot_type != model_robot_type:
        raise ValueError("robot.type and model.robot_type must match")
    v_max = _number(robot, "v_max", "robot")
    if robot_type == "single_integrator":
        expected_low = np.asarray([-v_max, -v_max], dtype=np.float32)
    elif robot_type == "unicycle":
        expected_low = np.asarray(
            [-v_max, -_number(robot, "omega_max", "robot")], dtype=np.float32
        )
    else:
        raise ValueError(f"unsupported robot.type: {robot_type!r}")
    expected_high = -expected_low
    np.testing.assert_allclose(params["action_low"], expected_low)
    np.testing.assert_allclose(params["action_high"], expected_high)


def _validate_ppo_gnn_checkpoint_tree(
    params: Mapping[str, Any], config: Mapping[str, Any]
) -> None:
    if set(params) != {"action_high", "action_low", "actor", "critic"}:
        raise ValueError("checkpoint params have an unexpected top-level structure")

    model = _mapping(config.get("model"), "model")
    environment = _mapping(config.get("env"), "env")
    actor_config = _mapping(model.get("actor"), "model.actor")
    actor = _mapping(params["actor"], "params.actor")
    if set(actor) != {"control_head", "fc1", "graph_encoder", "logstd"}:
        raise ValueError(f"checkpoint actor keys differ from expected: {sorted(actor)}")

    action_dim = _integer(environment, "act_dim", "env")
    history_len = _integer(model, "history_len", "model")
    frame_dim = _integer(model, "obs_frame_dim", "model")
    observation_dim = _integer(model, "obs_dim", "model")
    if history_len <= 0 or frame_dim < 6 or (frame_dim - 6) % 6:
        raise ValueError("ppo_gnn requires a positive history and 6 + human_slots * 6 frame size")
    if observation_dim != history_len * frame_dim:
        raise ValueError("model.obs_dim must equal history_len * obs_frame_dim")
    if _text(actor_config, "graph_coordinate_frame", "model.actor") != "robot_body":
        raise ValueError("browser PPO-GNN deployment requires robot_body graph coordinates")

    latent_dim = _integer(actor_config, "graph_latent_dim", "model.actor")
    graph_hidden_dim = _integer(actor_config, "graph_hidden_dim", "model.actor")
    graph_layers = _integer(actor_config, "graph_layers", "model.actor")
    hidden_dim = _integer(actor_config, "hidden_dim", "model.actor")
    control_hidden_dim = _integer(actor_config, "control_hidden_dim", "model.actor")

    _array(params["action_low"], "params.action_low", (action_dim,))
    _array(params["action_high"], "params.action_high", (action_dim,))
    _array(actor["logstd"], "params.actor.logstd", (action_dim,))
    _validate_linear(actor["fc1"], "params.actor.fc1", hidden_dim, latent_dim)

    control_head = _sequence(actor["control_head"], "params.actor.control_head", 2)
    _validate_linear(
        control_head[0], "params.actor.control_head.0", control_hidden_dim, hidden_dim
    )
    _validate_linear(
        control_head[1], "params.actor.control_head.1", action_dim, control_hidden_dim
    )

    graph_encoder = _mapping(actor["graph_encoder"], "params.actor.graph_encoder")
    if set(graph_encoder) != {"layers"}:
        raise ValueError("params.actor.graph_encoder must contain exactly layers")
    layers = _sequence(
        graph_encoder["layers"], "params.actor.graph_encoder.layers", graph_layers
    )
    for index, value in enumerate(layers):
        path = f"params.actor.graph_encoder.layers.{index}"
        layer = _mapping(value, path)
        if set(layer) != {"psi1", "psi2", "psi3"}:
            raise ValueError(f"{path} must contain exactly psi1, psi2, and psi3")
        node_dim = 3 if index == 0 else latent_dim
        psi1 = _sequence(layer["psi1"], f"{path}.psi1", 2)
        psi2 = _sequence(layer["psi2"], f"{path}.psi2", 2)
        psi3 = _sequence(layer["psi3"], f"{path}.psi3", 2)
        _validate_linear(psi1[0], f"{path}.psi1.0", graph_hidden_dim, 2 * node_dim + 6)
        _validate_linear(psi1[1], f"{path}.psi1.1", latent_dim, graph_hidden_dim)
        _validate_linear(psi2[0], f"{path}.psi2.0", latent_dim, latent_dim)
        _validate_linear(psi2[1], f"{path}.psi2.1", 1, latent_dim)
        _validate_linear(psi3[0], f"{path}.psi3.0", graph_hidden_dim, latent_dim)
        _validate_linear(psi3[1], f"{path}.psi3.1", latent_dim, graph_hidden_dim)

    robot = _mapping(config.get("robot"), "robot")
    robot_type = _text(robot, "type", "robot")
    if robot_type != _text(model, "robot_type", "model"):
        raise ValueError("robot.type and model.robot_type must match")
    v_max = _number(robot, "v_max", "robot")
    if robot_type == "single_integrator":
        expected_low = np.asarray([-v_max, -v_max], dtype=np.float32)
    elif robot_type == "unicycle":
        expected_low = np.asarray(
            [-v_max, -_number(robot, "omega_max", "robot")], dtype=np.float32
        )
    else:
        raise ValueError(f"unsupported robot.type: {robot_type!r}")
    np.testing.assert_allclose(params["action_low"], expected_low)
    np.testing.assert_allclose(params["action_high"], -expected_low)


def _validate_checkpoint_tree(params: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    model = _mapping(config.get("model"), "model")
    model_type = _text(model, "type", "model")
    if model_type == "diff_cvar_gnn":
        _validate_diff_cvar_checkpoint_tree(params, config)
        return
    if model_type == "ppo_gnn":
        _validate_ppo_gnn_checkpoint_tree(params, config)
        return
    raise ValueError(f"unsupported browser policy model.type: {model_type!r}")


def _walk_arrays(value: Any, path: str) -> Iterable[tuple[str, np.ndarray]]:
    if isinstance(value, dict):
        for key in sorted(value):
            if not isinstance(key, str) or "." in key:
                raise ValueError(f"invalid tensor path component at {path}: {key!r}")
            child_path = f"{path}.{key}" if path else key
            yield from _walk_arrays(value[key], child_path)
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _walk_arrays(child, f"{path}.{index}")
        return
    if not isinstance(value, np.ndarray):
        raise ValueError(f"non-array actor leaf at {path}: {type(value).__name__}")
    yield path, value


def _deterministic_tensors(params: Mapping[str, Any]) -> list[tuple[str, np.ndarray]]:
    actor = dict(_mapping(params["actor"], "params.actor"))
    actor.pop("logstd")
    tensors = list(_walk_arrays(actor, "actor"))
    tensors.extend(
        [
            ("action_high", params["action_high"]),
            ("action_low", params["action_low"]),
        ]
    )
    tensors.sort(key=lambda item: item[0])
    expected_count = 44 if set(actor) == {"control_head", "fc1", "graph_encoder"} else 52
    if len(tensors) != expected_count:
        raise ValueError(
            f"expected {expected_count} deployable tensors, found {len(tensors)}"
        )
    names = [name for name, _array_value in tensors]
    if len(names) != len(set(names)):
        raise ValueError("duplicate canonical tensor names")
    return tensors


def _resolved_config(config: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    robot = _mapping(config.get("robot"), "robot")
    environment = _mapping(config.get("env"), "env")
    humans = _mapping(environment.get("humans"), "env.humans")
    model = _mapping(config.get("model"), "model")
    actor = _mapping(model.get("actor"), "model.actor")
    actor_params = _mapping(params.get("actor"), "params.actor")

    frame_dim = _integer(model, "obs_frame_dim", "model")
    if frame_dim < 6 or (frame_dim - 6) % 6:
        raise ValueError("model.obs_frame_dim must equal 6 + obstacle_slots * 6")
    trained_obstacle_slots = (frame_dim - 6) // 6
    model_type = _text(model, "type", "model")
    action_low = [float(value) for value in np.asarray(params["action_low"])]
    action_high = [float(value) for value in np.asarray(params["action_high"])]

    if model_type == "ppo_gnn":
        return {
            "modelType": model_type,
            "robotType": _text(robot, "type", "robot"),
            "actorActivation": _text(actor, "act", "model.actor"),
            "actionDim": _integer(environment, "act_dim", "env"),
            "historyLen": _integer(model, "history_len", "model"),
            "observationFrameDim": frame_dim,
            "observationDim": _integer(model, "obs_dim", "model"),
            "trainedObstacleSlots": trained_obstacle_slots,
            "observationAdapter": "nearest-with-stable-identity-and-zero-padding",
            "graphEncoderType": "spatio_temporal",
            "graphBackend": "sparse",
            "graphCoordinateFrame": _text(actor, "graph_coordinate_frame", "model.actor"),
            "actorHiddenDim": _integer(actor, "hidden_dim", "model.actor"),
            "controlHiddenDim": _integer(actor, "control_hidden_dim", "model.actor"),
            "graphHiddenDim": _integer(actor, "graph_hidden_dim", "model.actor"),
            "graphLatentDim": _integer(actor, "graph_latent_dim", "model.actor"),
            "graphLayers": _integer(actor, "graph_layers", "model.actor"),
            "positionScale": _number(actor, "position_scale", "model.actor"),
            "velocityScale": _number(actor, "velocity_scale", "model.actor"),
            "actionTransform": "bounds_scale_bias_of_tanh_policy_mean",
            "actionLow": action_low,
            "actionHigh": action_high,
            "trainingDt": _number(environment, "dt", "env"),
            "trainingRobotRadius": _number(robot, "radius", "robot"),
            "trainingGoalTolerance": _number(robot, "goal_tolerance", "robot"),
            "trainingGoalMinDistance": _number(robot, "goal_min_distance", "robot"),
            "trainingHumanRadius": _number(humans, "radius", "env.humans"),
        }

    if model_type != "diff_cvar_gnn":
        raise ValueError(f"unsupported browser policy model.type: {model_type!r}")
    margin_base = _number(actor, "margin_base", "model.actor")
    margin_extra_max = _number(actor, "margin_extra_max", "model.actor")
    beta_min = _number(actor, "beta_min", "model.actor")
    beta_budget = _number(actor, "beta", "model.actor")
    qp_top_k = _integer(actor, "qp_obs_top_k", "model.actor")
    if not (0 < beta_min < beta_budget < 1):
        raise ValueError("model.actor requires 0 < beta_min < beta < 1")
    if qp_top_k * beta_min > beta_budget:
        raise ValueError("model.actor requires qp_obs_top_k * beta_min <= beta")
    if margin_base < 0 or margin_extra_max < 0:
        raise ValueError("model.actor margin values must be non-negative")
    gmm_stds = [
        float(value) for value in _sequence(actor["gmm_stds"], "model.actor.gmm_stds", 3)
    ]
    gmm_weights = [
        float(value)
        for value in _sequence(actor["gmm_weights"], "model.actor.gmm_weights", 3)
    ]
    return {
        "modelType": model_type,
        "robotType": _text(robot, "type", "robot"),
        "actorActivation": _text(actor, "act", "model.actor"),
        "actionDim": _integer(environment, "act_dim", "env"),
        "historyLen": _integer(model, "history_len", "model"),
        "observationFrameDim": frame_dim,
        "trainedObstacleSlots": trained_obstacle_slots,
        "graphEncoderType": "spatio_temporal",
        "graphBackend": "sparse",
        "graphCoordinateFrame": _text(actor, "graph_coordinate_frame", "model.actor"),
        "actorHiddenDim": _integer(actor, "hidden_dim", "model.actor"),
        "controlHiddenDim": _integer(actor, "control_hidden_dim", "model.actor"),
        "scalarHiddenDim": _integer(actor, "scalar_hidden_dim", "model.actor"),
        "graphHiddenDim": _integer(actor, "graph_hidden_dim", "model.actor"),
        "graphLatentDim": _integer(actor, "graph_latent_dim", "model.actor"),
        "graphLayers": _integer(actor, "graph_layers", "model.actor"),
        "positionScale": _number(actor, "position_scale", "model.actor"),
        "velocityScale": _number(actor, "velocity_scale", "model.actor"),
        "alpha": _number(actor, "alpha", "model.actor"),
        "betaMin": beta_min,
        "betaBudget": beta_budget,
        "betaAllocation": "top_k_budget",
        "betaAllocationFormula": (
            "betaMin + (betaBudget - activeCount * betaMin) * softmax(logit)"
        ),
        "marginBase": margin_base,
        "marginExtraMax": margin_extra_max,
        "safeDistanceFormula": (
            "robotRadius + humanRadius + marginBase + marginExtraMax * sigmoid(logit)"
        ),
        "lookaheadDistance": _number(actor, "lookahead_distance", "model.actor"),
        "qpMode": "diff_cvar_slack",
        "qpTopK": qp_top_k,
        "qpSlackWeight": _number(actor, "qp_slack_weight", "model.actor"),
        "qpMaxIterations": _integer(actor, "qp_max_iter", "model.actor"),
        "qpEpsilon": _number(actor, "qp_eps", "model.actor"),
        "qpNotImprovedLimit": _integer(actor, "qp_not_improved_lim", "model.actor"),
        "qpCheckQSpd": bool(actor.get("qp_check_q_spd", False)),
        "qpSolver": "jax_qpth",
        "gmmWeights": gmm_weights,
        "gmmStds": gmm_stds,
        "gmmVariances": [
            float(value)
            for value in _array(
                actor_params["gmm_variances"], "params.actor.gmm_variances", (3,)
            )
        ],
        "gmmLateralRatio": _number(actor, "gmm_lateral_ratio", "model.actor"),
        "actionLow": action_low,
        "actionHigh": action_high,
        "trainingDt": _number(environment, "dt", "env"),
        "trainingRobotRadius": _number(robot, "radius", "robot"),
        "trainingGoalTolerance": _number(robot, "goal_tolerance", "robot"),
        "trainingGoalMinDistance": _number(robot, "goal_min_distance", "robot"),
        "trainingHumanRadius": _number(humans, "radius", "env.humans"),
    }


def _git_value(*args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(REFERENCE_ROOT), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _relative_to_reference(path: Path) -> str:
    try:
        return path.resolve().relative_to(REFERENCE_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _build_export(
    checkpoint_path: Path, config_path: Path
) -> tuple[dict[str, Any], bytes]:
    payload, checkpoint_bytes = _read_checkpoint(checkpoint_path)
    config_bytes = config_path.read_bytes()
    config_value = yaml.safe_load(config_bytes)
    config = _mapping(config_value, "config")
    params = _mapping(payload["params"], "params")
    _validate_checkpoint_tree(params, config)

    binary_parts: list[bytes] = []
    tensor_entries: list[dict[str, Any]] = []
    byte_offset = 0
    for name, value in _deterministic_tensors(params):
        little_endian = np.ascontiguousarray(value, dtype=np.dtype("<f4"))
        tensor_bytes = little_endian.tobytes(order="C")
        tensor_entries.append(
            {
                "name": name,
                "shape": list(value.shape),
                "dtype": "float32",
                "byteOffset": byte_offset,
                "byteLength": len(tensor_bytes),
                "elementCount": int(value.size),
                "sha256": _sha256(tensor_bytes),
            }
        )
        binary_parts.append(tensor_bytes)
        byte_offset += len(tensor_bytes)

    binary = b"".join(binary_parts)
    manifest = {
        "version": MANIFEST_VERSION,
        "format": "crowdnav-policy-f32",
        "binary": BINARY_NAME,
        "byteOrder": "little",
        "alignment": 4,
        "tensorCount": len(tensor_entries),
        "elementCount": len(binary) // 4,
        "byteLength": len(binary),
        "sha256": _sha256(binary),
        "tensors": tensor_entries,
        "config": _resolved_config(config, params),
        "source": {
            "repository": "redacted",
            "branch": _git_value("branch", "--show-current"),
            "referenceCommit": _git_value("rev-parse", "HEAD"),
            "inferenceSemanticCommit": INFERENCE_SEMANTIC_COMMIT,
            "checkpoint": _relative_to_reference(checkpoint_path),
            "checkpointFormat": payload["format"],
            "checkpointStep": payload["step"],
            "checkpointByteLength": len(checkpoint_bytes),
            "checkpointSha256": _sha256(checkpoint_bytes),
            "config": _relative_to_reference(config_path),
            "configByteLength": len(config_bytes),
            "configSha256": _sha256(config_bytes),
        },
        "generator": "tools/export_policy.py",
    }
    return manifest, binary


def _manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    return (json.dumps(manifest, indent=2, sort_keys=False) + "\n").encode("utf-8")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o644)
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _check_assets(
    output_dir: Path, expected_manifest: Mapping[str, Any], expected_binary: bytes
) -> None:
    manifest_path = output_dir / MANIFEST_NAME
    binary_path = output_dir / BINARY_NAME
    actual_manifest_bytes = manifest_path.read_bytes()
    actual_binary = binary_path.read_bytes()
    expected_manifest_bytes = _manifest_bytes(expected_manifest)
    if actual_manifest_bytes != expected_manifest_bytes:
        raise ValueError(f"{manifest_path} does not match the source checkpoint")
    if actual_binary != expected_binary:
        raise ValueError(f"{binary_path} does not match the source checkpoint")

    decoded = json.loads(actual_manifest_bytes)
    if decoded["byteLength"] != len(actual_binary):
        raise ValueError("manifest binary byteLength is incorrect")
    if decoded["sha256"] != _sha256(actual_binary):
        raise ValueError("manifest binary SHA-256 is incorrect")
    cursor = 0
    for tensor in decoded["tensors"]:
        if tensor["byteOffset"] != cursor or tensor["byteOffset"] % 4:
            raise ValueError(f"invalid tensor offset for {tensor['name']}")
        start = tensor["byteOffset"]
        end = start + tensor["byteLength"]
        raw = actual_binary[start:end]
        if tensor["byteLength"] != tensor["elementCount"] * 4:
            raise ValueError(f"invalid tensor byte length for {tensor['name']}")
        if tensor["sha256"] != _sha256(raw):
            raise ValueError(f"invalid tensor SHA-256 for {tensor['name']}")
        cursor = end
    if cursor != len(actual_binary):
        raise ValueError("tensor table does not span the complete binary")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=tuple(POLICY_METHOD_PROFILES),
        default=DEFAULT_METHOD,
        help=f"policy method to export (default: {DEFAULT_METHOD})",
    )
    parser.add_argument(
        "--robot-type",
        choices=tuple(DIFF_CVAR_POLICY_PROFILES),
        default=DEFAULT_ROBOT_TYPE,
        help=f"policy profile to export (default: {DEFAULT_ROBOT_TYPE})",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="source checkpoint (default: selected robot profile)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="source YAML config (default: config.yaml next to the checkpoint)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="asset output directory (default: selected robot profile)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify existing assets without rewriting them",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    profile = POLICY_METHOD_PROFILES[args.method][args.robot_type]
    checkpoint_path = (args.checkpoint or profile["checkpoint"]).resolve()
    config_path = (args.config or checkpoint_path.with_name("config.yaml")).resolve()
    output_dir = (args.output_dir or profile["output_dir"]).resolve()

    manifest, binary = _build_export(checkpoint_path, config_path)
    if manifest["config"]["robotType"] != args.robot_type:
        raise ValueError(
            f"selected profile {args.robot_type!r} does not match checkpoint robot type "
            f"{manifest['config']['robotType']!r}"
        )
    if manifest["config"]["modelType"] != (
        "diff_cvar_gnn" if args.method == "diff_cvar_rl" else args.method
    ):
        raise ValueError(
            f"selected method {args.method!r} does not match checkpoint model type "
            f"{manifest['config']['modelType']!r}"
        )
    if not args.check:
        _atomic_write(output_dir / BINARY_NAME, binary)
        _atomic_write(output_dir / MANIFEST_NAME, _manifest_bytes(manifest))
    _check_assets(output_dir, manifest, binary)

    mode = "verified" if args.check else "exported and verified"
    print(
        f"{mode} {manifest['tensorCount']} tensors / {manifest['elementCount']} float32 values "
        f"/ {manifest['byteLength']} bytes"
    )
    print(f"binary sha256: {manifest['sha256']}")
    print(f"checkpoint sha256: {manifest['source']['checkpointSha256']}")
    print(f"manifest: {output_dir / MANIFEST_NAME}")
    print(f"binary: {output_dir / BINARY_NAME}")


if __name__ == "__main__":
    main()
