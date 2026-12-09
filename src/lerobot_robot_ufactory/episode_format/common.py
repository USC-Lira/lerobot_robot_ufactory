"""Conventions shared by every setup that writes the lab dataset format."""

import json
import os
import re

import numpy as np

# Setup, camera, robot and component IDs become file or HDF5 path components.
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")

CONTROL_SOURCE = {"1": "human", "0": "policy"}
HUMAN, POLICY = 1, 0
COLLECTION_MODES = ("teleoperation", "policy", "interactive")
OUTCOMES = ("success", "fail")

POSE_LABELS = ["x", "y", "z", "qx", "qy", "qz", "qw"]
POSE_UNITS = ["m", "m", "m", "1", "1", "1", "1"]
OPTICAL_AXES = "x_right_y_down_z_forward"
TRANSFORM_CONVENTION = "p_parent = T_parent_child @ p_child; homogeneous column vectors; metres"


def safe_id(value, what):
    if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
        raise ValueError(f"{what} {value!r} must be letters, digits, '_' or '-', starting with a letter or digit.")
    return value


def utc_string(timestamp):
    return timestamp.isoformat(timespec="microseconds").replace("+00:00", "Z")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def _reject_constant(name):
    raise ValueError(f"JSON may not contain {name}")


def read_json(path):
    """Strict UTF-8 JSON: NaN and Infinity are not JSON."""
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def flush_to_disk(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def valid_transform(matrix):
    try:
        matrix = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return (matrix.shape == (4, 4) and np.isfinite(matrix).all()
            and np.allclose(matrix[3], [0, 0, 0, 1])
            and np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            and np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-5))


def invert_transform(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    inverse = np.eye(4)
    inverse[:3, :3] = matrix[:3, :3].T
    inverse[:3, 3] = -matrix[:3, :3].T @ matrix[:3, 3]
    return inverse
