"""Check recordings against the lab dataset format and summarize them.

Works for any setup: it reads only the recorded files. Give it an episode folder,
a session folder or a whole collection folder.

    uf-episode-inspect /data/xarm-collection
    uf-episode-inspect /data/xarm-collection/<session>/episodes/episode_000003 --json
"""

import argparse
import json
import sys
from pathlib import Path

import h5py

from lerobot_robot_ufactory.episode_format.collection import read_registry
from lerobot_robot_ufactory.episode_format.common import read_json
from lerobot_robot_ufactory.episode_format.validate import (
    EPISODE_FOLDER, validate_episode, validate_session_metadata,
)


def summarize(folder):
    metadata = read_json(folder / "metadata.json")
    cameras = {}
    with h5py.File(folder / "trajectory.h5", "r") as trajectory:
        for camera_id, camera in metadata["cameras"].items():
            for modality, desc in camera["modalities"].items():
                count = len(trajectory[desc["hdf5_group"] + "/timestamp_ns"])
                steps = trajectory[desc["step_frame_index_path"]][:]
                cameras[f"{camera_id}/{modality}"] = {"frames": count, "steps_without_frame": int((steps < 0).sum())}
    return {"episode_id": metadata["episode_id"], "outcome": metadata["outcome"],
            "collection_mode": metadata["collection_mode"], "num_timesteps": metadata["num_timesteps"],
            "duration_s": round(metadata["duration_ns"] / 1e9, 3), "task": metadata["task"]["name"],
            "user": metadata["user_name"], "components": sorted({c["component_id"] for c in metadata["control"]}),
            "cameras": cameras}


def inspect_episode(folder, session=None):
    try:
        warnings = validate_episode(folder, session)
    except ValueError as exc:
        return {"path": str(folder), "valid": False, "error": str(exc)}
    return {"path": str(folder), "valid": True, "warnings": warnings, **summarize(folder)}


def inspect_session(folder, users=None, tasks=None):
    report = {"path": str(folder), "episodes": [], "problems": [], "notes": []}
    try:
        session = read_json(folder / "session.json")
        validate_session_metadata(session, folder)
    except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
        report["problems"].append(f"session.json: {exc}")
        return report
    report["session_id"] = session["session_id"]
    if users is not None and session["user_id"] not in users:
        report["notes"].append(f"user {session['user_id']} is no longer in users.json")
    if tasks is not None and session["task_id"] not in tasks:
        report["notes"].append(f"task {session['task_id']} is no longer in tasks.json")
    episodes = folder / "episodes"
    if not episodes.is_dir():
        report["problems"].append("no episodes folder")
        return report
    for path in sorted(episodes.iterdir()):
        if path.name.endswith(".tmp"):
            report["problems"].append(f"{path.name}: unfinished recording left behind (crash or full disk?)")
        elif EPISODE_FOLDER.fullmatch(path.name):
            report["episodes"].append(inspect_episode(path, session))
        else:
            report["problems"].append(f"{path.name}: not an episode folder")
    if (folder / "failed_saves").is_dir():
        for path in sorted((folder / "failed_saves").iterdir()):
            report["notes"].append(f"failed_saves/{path.name}: a kept trial that could not be saved")
    return report


def inspect_collection(root):
    report = {"path": str(root), "sessions": [], "problems": []}
    registries = {}
    for kind in ("user", "task"):
        try:
            registries[kind] = {entry[kind + "_id"] for entry in read_registry(root / f"{kind}s.json", kind)}
        except (ValueError, OSError) as exc:
            report["problems"].append(f"{kind}s.json: {exc}")
            registries[kind] = None
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "session.json").exists():
            report["sessions"].append(inspect_session(path, registries["user"], registries["task"]))
    return report


def classify(path):
    if (path / "metadata.json").exists():
        return "episode"
    if (path / "session.json").exists():
        return "session"
    if (path / "users.json").exists() or (path / "tasks.json").exists() or any(
            (child / "session.json").exists() for child in path.iterdir() if child.is_dir()):
        return "collection"
    raise ValueError(f"{path} is not an episode, session or collection folder.")


def episode_line(episode):
    name = Path(episode["path"]).name
    if not episode["valid"]:
        return f"  INVALID {name}: {episode['error']}"
    cameras = ", ".join(f"{camera} {info['frames']} frames" for camera, info in episode["cameras"].items())
    line = (f"  OK      {name}: {episode['outcome']}, {episode['num_timesteps']} steps, "
            f"{episode['duration_s']} s, {episode['collection_mode']}; {cameras or 'no cameras'}")
    return "\n".join([line] + [f"          warning: {text}" for text in episode["warnings"]])


def print_session(session):
    print(f"Session {Path(session['path']).name}")
    for problem in session["problems"]:
        print(f"  PROBLEM {problem}")
    for note in session["notes"]:
        print(f"  note    {note}")
    for episode in session["episodes"]:
        print(episode_line(episode))


def failures(report):
    if "episodes" in report:
        return len(report["problems"]) + sum(not episode["valid"] for episode in report["episodes"])
    if "sessions" in report:
        return len(report["problems"]) + sum(failures(session) for session in report["sessions"])
    return 0 if report["valid"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check recordings against the lab dataset format.")
    parser.add_argument("path", type=Path, help="An episode, session or collection folder")
    parser.add_argument("--json", action="store_true", help="Print the full report as JSON")
    args = parser.parse_args(argv)
    path = args.path.expanduser().resolve()
    try:
        kind = classify(path)
    except (ValueError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    if kind == "episode":
        session_file = path.parent.parent / "session.json"
        session = read_json(session_file) if session_file.exists() else None
        report = inspect_episode(path, session)
    elif kind == "session":
        report = inspect_session(path)
    else:
        report = inspect_collection(path)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif kind == "episode":
        print(episode_line(report))
    elif kind == "session":
        print_session(report)
    else:
        for problem in report["problems"]:
            print(f"PROBLEM {problem}")
        for session in report["sessions"]:
            print_session(session)
        episodes = [episode for session in report["sessions"] for episode in session["episodes"]]
        print(f"{len(report['sessions'])} session(s), {len(episodes)} episode(s), "
              f"{sum(not episode['valid'] for episode in episodes)} invalid.")
    return 1 if failures(report) else 0


if __name__ == "__main__":
    raise SystemExit(main())
