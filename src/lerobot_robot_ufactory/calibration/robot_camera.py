"""Robot-base-to-camera-rig calibration from a ChArUco board held by the robot.

The cameras are fixed (eye-to-hand). A board is mounted rigidly on the tool and the
arm is placed in many poses. For a board corner P (board frame) seen by camera c in
sample i:

    p_camera = T_camera_from_reference[c] @ inv(B) @ A_i @ Y @ P

A_i is the arm's reported pose (T_base_from_tcp), T_camera_from_reference comes from
the existing camera calibration archive, and the unknowns are

    B = T_robot_base_from_camera_reference   (what recordings need)
    Y = T_tcp_from_board                      (how the board sits on the tool)

B and Y are initialized in closed form (Park and Martin's rotation solution of
C X = X D, then linear least squares for translation) and refined by minimizing the
pixel reprojection error over every corner in every view. Pixels are "ideal"
(undistorted) pixels, the same convention as the camera calibration archive.
"""

from dataclasses import dataclass

import numpy as np

MIN_CORNERS = 12
DEFAULT_LIMITS = {
    "min_samples": 10,
    "max_reprojection_rms_px": 2.0,
    "max_leave_one_out_p95_px": 4.0,
    "min_rotation_range_deg": 30.0,
    "min_rotation_axis_spread": 0.2,
    "max_board_offset_m": 0.5,
}


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)


def rotvec_to_matrix(rotvec):
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec)
    if angle < 1e-12:
        return np.eye(3) + skew(rotvec)
    k = skew(rotvec / angle)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def matrix_to_rotvec(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    angle = np.arccos(np.clip((np.trace(matrix) - 1) / 2, -1.0, 1.0))
    vee = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]])
    if angle < 1e-8:
        return vee / 2
    if np.pi - angle < 1e-4:
        symmetric = (matrix + np.eye(3)) / 2
        column = int(np.argmax(np.diag(symmetric)))
        axis = symmetric[:, column] / np.sqrt(symmetric[column, column])
        return axis * angle
    return vee * angle / (2 * np.sin(angle))


def transform(rotvec, translation):
    result = np.eye(4)
    result[:3, :3] = rotvec_to_matrix(rotvec)
    result[:3, 3] = translation
    return result


def invert(matrix):
    inverse = np.eye(4)
    inverse[:3, :3] = matrix[:3, :3].T
    inverse[:3, 3] = -matrix[:3, :3].T @ matrix[:3, 3]
    return inverse


def xarm_pose_to_matrix(pose):
    """xArm get_position_aa(is_radian=True): x, y, z in mm and an axis-angle rotation in radians."""
    pose = np.asarray(pose, dtype=np.float64)
    return transform(pose[3:6], pose[:3] / 1000.0)


def project_rotation(matrix):
    """The rotation nearest to a 3x3 matrix (chordal mean of a sum of rotations)."""
    u, _, vt = np.linalg.svd(matrix)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


@dataclass
class View:
    """Board corners one camera saw in one sample."""
    sample: int
    camera: str
    points: np.ndarray  # (N, 3) board-frame corner positions, metres
    pixels: np.ndarray  # (N, 2) ideal (undistorted) pixel coordinates


def project(camera, T_camera_from_board, points):
    in_camera = points @ T_camera_from_board[:3, :3].T + T_camera_from_board[:3, 3]
    depth = in_camera[:, 2:3]
    homogeneous = (in_camera / np.where(depth > 1e-6, depth, 1e-6)) @ camera["K"].T
    return homogeneous[:, :2], depth[:, 0]


def board_pose_in_camera(camera, view):
    """PnP for one planar board view in ideal pixels."""
    import cv2

    ok, rvec, tvec = cv2.solvePnP(view.points.astype(np.float64), view.pixels.astype(np.float64),
                                  camera["K"], None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(view.points.astype(np.float64), view.pixels.astype(np.float64),
                                      camera["K"], None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError(f"Board pose could not be estimated in sample {view.sample}, camera {view.camera}.")
    return transform(rvec.ravel(), tvec.ravel())


def initial_estimate(robot_poses, views, cameras):
    """Closed-form B and Y from one board pose per sample (its best view)."""
    best = {}
    for view in views:
        if view.sample not in best or len(view.points) > len(best[view.sample].points):
            best[view.sample] = view
    samples = sorted(best)
    # W_i = T_reference_from_board = X A_i Y with X = inv(B).
    W = {i: invert(cameras[best[i].camera]["T_camera_from_reference"])
         @ board_pose_in_camera(cameras[best[i].camera], best[i]) for i in samples}
    pairs = [(i, j) for a, i in enumerate(samples) for j in samples[a + 1:]]
    C = [W[j] @ invert(W[i]) for i, j in pairs]
    D = [robot_poses[j] @ invert(robot_poses[i]) for i, j in pairs]
    alpha = np.array([matrix_to_rotvec(c[:3, :3]) for c in C])
    beta = np.array([matrix_to_rotvec(d[:3, :3]) for d in D])
    # C X = X D  =>  log R_C = R_X log R_D: an orthogonal Procrustes problem.
    u, _, vt = np.linalg.svd(beta.T @ alpha)
    R_X = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    lhs = np.vstack([c[:3, :3] - np.eye(3) for c in C])
    rhs = np.concatenate([R_X @ d[:3, 3] - c[:3, 3] for c, d in zip(C, D, strict=True)])
    t_X = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R_X, t_X
    Ys = [invert(robot_poses[i]) @ invert(X) @ W[i] for i in samples]
    Y = np.eye(4)
    Y[:3, :3] = project_rotation(sum(y[:3, :3] for y in Ys))
    Y[:3, 3] = np.mean([y[:3, 3] for y in Ys], axis=0)
    return invert(X), Y


def unpack(params):
    return transform(params[0:3], params[3:6]), transform(params[6:9], params[9:12])


def pack(B, Y):
    return np.concatenate([matrix_to_rotvec(B[:3, :3]), B[:3, 3], matrix_to_rotvec(Y[:3, :3]), Y[:3, 3]])


def view_errors(B, Y, robot_poses, views, cameras):
    """Per view, the pixel error vector of each corner."""
    X = invert(B)
    errors = []
    for view in views:
        camera = cameras[view.camera]
        predicted, depth = project(camera, camera["T_camera_from_reference"] @ X @ robot_poses[view.sample] @ Y,
                                   view.points)
        error = predicted - view.pixels
        error[depth <= 1e-6] = 1e3  # A corner behind the camera is a gross error.
        errors.append(error)
    return errors


def refine(B, Y, robot_poses, views, cameras, iterations=100):
    """Levenberg-Marquardt on the reprojection error, with a numerical Jacobian."""
    params = pack(B, Y)

    def residual(p):
        return np.concatenate([e.ravel() for e in view_errors(*unpack(p), robot_poses, views, cameras)])

    current = residual(params)
    cost = current @ current
    damping = 1e-3
    for _ in range(iterations):
        jacobian = np.empty((len(current), len(params)))
        for k in range(len(params)):
            step = np.zeros_like(params)
            step[k] = 1e-6
            jacobian[:, k] = (residual(params + step) - current) / 1e-6
        normal, gradient = jacobian.T @ jacobian, jacobian.T @ current
        improved = False
        while damping < 1e10:
            delta = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-12), -gradient)
            candidate = params + delta
            trial = residual(candidate)
            trial_cost = trial @ trial
            if trial_cost < cost:
                improved = True
                converged = (cost - trial_cost) <= 1e-12 * max(cost, 1e-12) or np.linalg.norm(delta) < 1e-12
                params, current, cost = candidate, trial, trial_cost
                damping = max(damping / 10, 1e-12)
                break
            damping *= 10
        if not improved or converged:
            break
    return unpack(params)


def statistics(errors):
    norms = np.concatenate([np.linalg.norm(e, axis=1) for e in errors]) if errors else np.zeros(0)
    if not len(norms):
        return {"corners": 0, "rms_px": None, "p95_px": None, "max_px": None}
    return {"corners": int(len(norms)), "rms_px": float(np.sqrt(np.mean(norms ** 2))),
            "p95_px": float(np.quantile(norms, .95)), "max_px": float(norms.max())}


def pose_diversity(robot_poses):
    """How much the tool orientation varied: one-axis or small rotations cannot determine B and Y."""
    rotations = [pose[:3, :3] for pose in robot_poses]
    relative = np.array([matrix_to_rotvec(rotations[j] @ rotations[i].T)
                         for i in range(len(rotations)) for j in range(i + 1, len(rotations))])
    if not len(relative):
        return {"rotation_range_deg": 0.0, "rotation_axis_spread": 0.0, "position_range_m": [0.0] * 3}
    singular = np.linalg.svd(relative, compute_uv=False)
    positions = np.array([pose[:3, 3] for pose in robot_poses])
    return {"rotation_range_deg": float(np.degrees(np.linalg.norm(relative, axis=1).max())),
            "rotation_axis_spread": float(singular[-1] / singular[0]) if singular[0] > 0 else 0.0,
            "position_range_m": (positions.max(axis=0) - positions.min(axis=0)).tolist()}


def calibrate(robot_poses, views, cameras, limits=None):
    """Solve B and Y, then judge the result with accuracy checks that do not reuse each sample's data.

    robot_poses: list of 4x4 T_base_from_tcp (metres), indexed by View.sample.
    cameras: serial -> {"K": 3x3, "T_camera_from_reference": 4x4}.
    Returns a dict with B, Y, residual statistics, held-out errors, checks and status.
    """
    limits = {**DEFAULT_LIMITS, **(limits or {})}
    robot_poses = [np.asarray(pose, dtype=np.float64) for pose in robot_poses]
    samples = sorted({view.sample for view in views})
    if len(samples) < 3:
        raise ValueError("At least three board samples are needed to solve the calibration.")
    B, Y = initial_estimate(robot_poses, views, cameras)
    B, Y = refine(B, Y, robot_poses, views, cameras)
    # Leave each sample out, refit, and predict its corners: an honest accuracy estimate.
    held_out = []
    for sample in samples:
        others = [view for view in views if view.sample != sample]
        mine = [view for view in views if view.sample == sample]
        B_i, Y_i = refine(B, Y, robot_poses, others, cameras, iterations=30)
        held_out += view_errors(B_i, Y_i, robot_poses, mine, cameras)
    errors = view_errors(B, Y, robot_poses, views, cameras)
    per_camera = {serial: statistics([e for e, v in zip(errors, views, strict=True) if v.camera == serial])
                  for serial in sorted({view.camera for view in views})}
    per_sample = {str(sample): statistics([e for e, v in zip(errors, views, strict=True) if v.sample == sample])
                  for sample in samples}
    residuals = {"reprojection": statistics(errors), "leave_one_sample_out": statistics(held_out),
                 "per_camera": per_camera, "per_sample": per_sample}
    diversity = pose_diversity([robot_poses[i] for i in samples])
    checks = {
        "enough_samples": len(samples) >= limits["min_samples"],
        "reprojection": residuals["reprojection"]["rms_px"] <= limits["max_reprojection_rms_px"],
        "held_out_accuracy": residuals["leave_one_sample_out"]["p95_px"] <= limits["max_leave_one_out_p95_px"],
        "rotation_range": diversity["rotation_range_deg"] >= limits["min_rotation_range_deg"],
        "rotation_axes": diversity["rotation_axis_spread"] >= limits["min_rotation_axis_spread"],
        "plausible_board_mount": float(np.linalg.norm(Y[:3, 3])) <= limits["max_board_offset_m"],
    }
    return {"T_robot_base_from_camera_reference": B, "T_tcp_from_board": Y, "samples": len(samples),
            "views": len(views), "residuals": residuals, "pose_diversity": diversity,
            "limits": limits, "checks": checks, "status": "PASS" if all(checks.values()) else "FAIL"}


def board_from_spec(spec):
    """An OpenCV ChArUco board from a camera-calibration board.json."""
    import cv2

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    square = spec.get("effective_square_length_m", spec["square_length_m"])
    marker = spec.get("effective_marker_length_m", spec["marker_length_m"])
    board = cv2.aruco.CharucoBoard((spec["squares_x"], spec["squares_y"]), square, marker, dictionary,
                                   np.asarray(spec["marker_ids"], dtype=np.int32))
    board.setLegacyPattern(bool(spec.get("legacy_pattern", False)))
    return board


class BoardDetector:
    def __init__(self, spec):
        import cv2

        self.board = board_from_spec(spec)
        self.detector = cv2.aruco.CharucoDetector(self.board)
        self.corners = np.asarray(self.board.getChessboardCorners(), dtype=np.float64)

    def detect(self, image_rgb):
        """(corner IDs, raw pixel coordinates) of the ChArUco corners found, or empty arrays."""
        import cv2

        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        corners, ids, _, _ = self.detector.detectBoard(gray)
        if ids is None or len(ids) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 2))
        return ids.reshape(-1).astype(np.int64), corners.reshape(-1, 2).astype(np.float64)


def ideal_pixels(pixels, intrinsics):
    """Remove lens distortion the way the camera calibration archive does (RealSense SDK model)."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    if not any(intrinsics["coeffs"]):
        return pixels.copy()
    import pyrealsense2 as rs

    intr = rs.intrinsics()
    intr.width, intr.height = intrinsics["image_size"]
    intr.fx, intr.fy, intr.ppx, intr.ppy = intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"]
    name = intrinsics["distortion_model"].split(".")[-1]
    if name not in ("none", "brown_conrady", "inverse_brown_conrady"):
        raise ValueError(f"Unsupported distortion model {name}.")
    intr.model = getattr(rs.distortion, name)
    intr.coeffs = list(intrinsics["coeffs"])
    rays = np.asarray([rs.rs2_deproject_pixel_to_point(intr, list(map(float, p)), 1.0) for p in pixels])
    return rays[:, :2] / rays[:, 2:] * [intr.fx, intr.fy] + [intr.ppx, intr.ppy]


def camera_model(archive_camera):
    f = archive_camera["factory_intrinsics"]
    return {"K": np.array([[f["fx"], 0, f["cx"]], [0, f["fy"], f["cy"]], [0, 0, 1.0]]),
            "T_camera_from_reference": np.asarray(archive_camera["T_camera_from_reference"], dtype=np.float64),
            "intrinsics": f}
