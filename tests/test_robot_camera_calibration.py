"""Robot-camera calibration: solver accuracy on synthetic scenes, board detection, and the read-only tool."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot_robot_ufactory.calibration import robot_camera as rc
from lerobot_robot_ufactory.scripts import uf_robot_camera_calibrate as tool
from lerobot_robot_ufactory.scripts._uf_lerobot.setup_config import load_robot_camera_calibration

BOARD = {"name": "test board", "dictionary": "DICT_4X4_250", "squares_x": 7, "squares_y": 10,
         "square_length_m": 0.025, "marker_length_m": 0.01875, "legacy_pattern": False,
         "marker_ids": list(range(35, 70))}
K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])


def look_at(position, target):
    forward = np.asarray(target, float) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
    pose[:3, 3] = position
    return pose


def scene(seed=0, samples=16, noise=0.3, single_axis=False):
    """Two cameras watching a board on the tool; returns poses, views, cameras and the true B, Y."""
    rng = np.random.default_rng(seed)
    target = np.array([0.45, 0.0, 0.25])
    base_from_camera = {"cam0": look_at(np.array([1.25, 0.1, 0.75]), target),
                        "cam1": look_at(np.array([0.6, 0.95, 0.85]), target)}
    B = base_from_camera["cam0"]  # The reference frame is camera 0's optical frame.
    cameras = {name: {"K": K, "T_camera_from_reference": rc.invert(pose) @ B}
               for name, pose in base_from_camera.items()}
    Y = rc.transform([0.3, -0.2, 0.1], [0.02, -0.03, 0.12])
    corners = rc.BoardDetector(BOARD).corners
    facing = base_from_camera["cam0"][:3, :3] @ rc.rotvec_to_matrix([np.pi, 0, 0])
    poses, views = [], []
    while len(poses) < samples:
        axis = np.array([0, 0, 1.0]) if single_axis else rng.normal(size=3)
        tilt = rc.rotvec_to_matrix(axis / np.linalg.norm(axis) * rng.uniform(-0.6, 0.6))
        board = np.eye(4)
        board[:3, :3] = tilt @ facing
        board[:3, 3] = target + rng.uniform(-0.15, 0.15, size=3)
        index = len(poses)
        found = []
        for name, camera in cameras.items():
            in_camera = rc.invert(base_from_camera[name]) @ board
            if in_camera[2, 2] > -0.2:  # The camera sees the back of the board.
                continue
            pixels, depth = rc.project(camera, in_camera, corners)
            inside = (depth > 0) & (pixels[:, 0] > 0) & (pixels[:, 0] < 1280) & (pixels[:, 1] > 0) & (pixels[:, 1] < 720)
            if inside.sum() >= rc.MIN_CORNERS:
                found.append(rc.View(index, name, corners[inside],
                                     pixels[inside] + rng.normal(scale=noise, size=(inside.sum(), 2))))
        if found:
            poses.append(board @ rc.invert(Y))
            views += found
    return poses, views, cameras, B, Y


def angle_between(a, b):
    return np.degrees(np.linalg.norm(rc.matrix_to_rotvec(a[:3, :3].T @ b[:3, :3])))


def test_recovers_robot_base_and_board_mount_from_noisy_corners():
    poses, views, cameras, B, Y = scene()
    result = rc.calibrate(poses, views, cameras)
    assert result["status"] == "PASS", result["checks"]
    assert np.linalg.norm(result["T_robot_base_from_camera_reference"][:3, 3] - B[:3, 3]) < 0.002
    assert angle_between(result["T_robot_base_from_camera_reference"], B) < 0.1
    assert np.linalg.norm(result["T_tcp_from_board"][:3, 3] - Y[:3, 3]) < 0.002
    assert result["residuals"]["reprojection"]["rms_px"] < 0.6
    assert result["residuals"]["leave_one_sample_out"]["p95_px"] < 2.0


def test_rotation_about_one_axis_is_reported_as_insufficient():
    poses, views, cameras, _, _ = scene(single_axis=True)
    result = rc.calibrate(poses, views, cameras)
    assert result["status"] == "FAIL"
    assert not result["checks"]["rotation_axes"]


def test_wrong_robot_poses_fail_the_accuracy_check():
    poses, views, cameras, _, _ = scene(seed=3)
    poses[4] = poses[4] @ rc.transform([0, 0, 0.05], [0.03, 0, 0])  # A stale pose: 3 cm and 3 degrees off.
    result = rc.calibrate(poses, views, cameras)
    assert result["status"] == "FAIL"
    assert not result["checks"]["held_out_accuracy"]


def test_rotation_vector_round_trip_including_half_turns():
    rng = np.random.default_rng(1)
    for rotvec in [*rng.normal(size=(20, 3)), [np.pi, 0, 0], [0, 0, np.pi - 1e-6], [1e-10, 0, 0]]:
        rotvec = np.asarray(rotvec, float)
        if np.linalg.norm(rotvec) > np.pi:
            rotvec *= (np.pi - 0.1) / np.linalg.norm(rotvec)
        back = rc.rotvec_to_matrix(rc.matrix_to_rotvec(rc.rotvec_to_matrix(rotvec)))
        assert np.allclose(back, rc.rotvec_to_matrix(rotvec), atol=1e-6)


def test_detected_corner_ids_match_the_board_geometry_under_perspective():
    import cv2

    board = rc.board_from_spec(BOARD)
    scale = 2000.0  # Pixels per metre in the flat rendering.
    flat = board.generateImage((int(0.175 * scale), int(0.25 * scale)), marginSize=0)
    detector = rc.BoardDetector(BOARD)
    ids, pixels = detector.detect(cv2.cvtColor(flat, cv2.COLOR_GRAY2RGB))
    assert len(ids) >= 40
    # Learn how board coordinates map onto the flat image, then view it in perspective.
    flat_map, _ = cv2.findHomography(detector.corners[ids, :2], pixels)
    # View the printed side: from -z if the rendering keeps the board's handedness, else from +z.
    side = -np.sign(np.linalg.det(flat_map[:2, :2]))
    view = rc.invert(look_at(np.array([0.15, -0.12, 0.35 * side]), [0.09, 0.12, 0]))
    to_camera = K @ np.column_stack([view[:3, 0], view[:3, 1], view[:3, 3]])
    warp = to_camera @ np.linalg.inv(flat_map)
    canvas = cv2.warpPerspective(flat, warp, (1280, 720), borderValue=255)
    seen_ids, seen = detector.detect(cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB))
    assert len(seen_ids) >= 30
    expected, _ = rc.project({"K": K}, view, detector.corners[seen_ids])
    assert np.median(np.linalg.norm(seen - expected, axis=1)) < 0.5


class StillSession:
    def __init__(self, image):
        self.image, self.calls = image, 0

    def snapshot(self, serial):
        import time
        return self.image, time.monotonic() + 1


class StrictArm:
    """Fails the test if the tool calls anything but pose reads."""

    def __init__(self, poses):
        self.poses = iter(poses)

    def pose(self):
        return next(self.poses)


def board_image():
    import cv2

    board = rc.board_from_spec(BOARD)
    flat = board.generateImage((350, 500), marginSize=40)
    canvas = np.full((720, 1280), 255, np.uint8)
    canvas[100:100 + flat.shape[0], 400:400 + flat.shape[1]] = flat
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)


def test_sample_is_rejected_if_the_arm_moved(tmp_path):
    session, detector = StillSession(board_image()), rc.BoardDetector(BOARD)
    moving = StrictArm([[400, 0, 300, 3.14, 0, 0], [401, 0, 300, 3.14, 0, 0]])
    with pytest.raises(tool.SampleRejected, match="arm moved"):
        tool.capture_sample(session, moving, ["cam0"], detector, 0, tmp_path)
    still = StrictArm([[400, 0, 300, 3.14, 0, 0], [400.05, 0, 300, 3.14, 0, 0]])
    sample = tool.capture_sample(session, still, ["cam0"], detector, 0, tmp_path)
    assert len(sample["detections"]["cam0"]["ids"]) >= rc.MIN_CORNERS
    assert (tmp_path / "sample-00-cam0.png").is_file()


def test_read_only_arm_never_commands_motion():
    called = []

    class Controller:
        connected = True
        _arm = SimpleNamespace(reported=True, _is_first_report=False)
        default_is_radian, version_number, sn = True, (2, 5, 0), "arm-sn"
        tcp_offset, world_offset = [0, 0, 100, 0, 0, 0], [0] * 6

        def __init__(self, address, is_radian):
            assert is_radian

        def get_position_aa(self, is_radian):
            called.append("get_position_aa")
            return 0, [400, 0, 300, 3.1, 0, 0]

        def disconnect(self):
            called.append("disconnect")

        def __getattr__(self, name):
            raise AssertionError(f"The calibration tool must not call {name}")

    with tool.ReadOnlyArm("192.168.1.216", factory=Controller) as arm:
        assert arm.pose()[0] == 400
        assert arm.controller()["world_offset"]["translation_m"] == [0, 0, 0]
    assert called == ["get_position_aa", "disconnect"]


def test_document_round_trip_and_setup_loader(tmp_path):
    poses, views, cameras, _, _ = scene(seed=2)
    result = rc.calibrate(poses, views, cameras)
    controller = {"world_offset": {"source": "x", "translation_m": [0, 0, 0], "rotation_rpy_rad": [0, 0, 0]},
                  "tcp_offset": {"status": "unavailable"}, "serial": "sn", "firmware": [2, 5, 0]}
    document = tool.calibration_document(
        result, robot={"arm_id": "arm216", "robot_ip": "192.168.1.216"}, camera_calibration_id="cal-1",
        archive={"reference_serial": "035622251296"}, board_spec=BOARD, controller=controller, evidence="run")
    path = tmp_path / "robot_camera_arm216.json"
    path.write_text(json.dumps(document))
    loaded = load_robot_camera_calibration(path)
    assert loaded["arm"] == {"arm_id": "arm216", "robot_ip": "192.168.1.216"}
    document["status"] = "FAIL"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="did not pass"):
        load_robot_camera_calibration(path)


def test_saved_run_is_solved_again_without_installing(tmp_path, capsys):
    poses, views, cameras, B, _ = scene(seed=5)
    corners = rc.BoardDetector(BOARD).corners
    samples = [{"index": i, "pose_mm_axis_angle_rad": [*(pose[:3, 3] * 1000), *rc.matrix_to_rotvec(pose[:3, :3])],
                "detections": {}} for i, pose in enumerate(poses)]
    for view in views:
        ids = [int(np.flatnonzero((corners == point).all(axis=1))[0]) for point in view.points]
        samples[view.sample]["detections"][view.camera] = {"ids": ids, "pixels": view.pixels.tolist()}
    factory = {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "coeffs": [0.0] * 5,
               "distortion_model": "distortion.inverse_brown_conrady", "image_size": [1280, 720]}
    archive = {"reference_serial": "cam0", "cameras": {
        name: {"factory_intrinsics": factory, "T_camera_from_reference": camera["T_camera_from_reference"].tolist()}
        for name, camera in cameras.items()}}
    controller = {"world_offset": {"source": "x", "translation_m": [0, 0, 0], "rotation_rpy_rad": [0, 0, 0]},
                  "tcp_offset": {"status": "unavailable"}, "serial": "sn", "firmware": [2, 5, 0]}
    (tmp_path / "samples.json").write_text(json.dumps({"samples": samples}))
    (tmp_path / "run.json").write_text(json.dumps({"camera_calibration_id": "cal-1", "archive": archive,
                                                   "board": BOARD, "controller": controller}))
    profile = rc.__file__.split("/src/")[0] + "/config/liralab/xarm7_216_gello.yaml"
    assert tool.main(["--config_path", profile, "--solve-only", str(tmp_path)]) == 0
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["status"] == "PASS" and result["arm"]["arm_id"] == "arm216"
    solved = np.asarray(result["T_robot_base_from_camera_reference"])
    assert np.linalg.norm(solved[:3, 3] - B[:3, 3]) < 0.002
    assert "Result: PASS" in capsys.readouterr().out
