"""The shared collection folder: user and task registries, and session folders."""

import fcntl
import os
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4

from .common import read_json, safe_id, utc_string, write_json


def check_collection_root(root):
    """The shared folder is created once by an administrator, never implicitly by a recorder."""
    if not root.is_dir():
        raise ValueError(f"The collection folder {root} does not exist. "
                         "A lab administrator creates it once; see the setup guide.")
    if not os.access(root, os.W_OK | os.X_OK):
        raise ValueError(f"Your account cannot write to {root}. Ask a lab administrator to add you "
                         "to its group, then log out and back in.")
    if (root / "meta" / "info.json").exists():
        raise ValueError("Choose a shared collection root outside any LeRobot dataset.")


def share_with_group(path, root, mode):
    """Give a new shared file or folder the collection folder's group, so every lab account can use it."""
    try:
        os.chown(path, -1, root.stat().st_gid)
    except PermissionError:
        pass  # Not a member of that group; the folder's setgid bit already set the group.
    os.chmod(path, mode)


@contextmanager
def registry_lock(root):
    lock_path = root / ".registry.lock"
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDONLY, 0o664)
        share_with_group(lock_path, root, 0o664)
    except FileExistsError:
        fd = os.open(lock_path, os.O_RDONLY)  # Read access is enough to lock it.
    with os.fdopen(fd, "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def registry_fields(kind):
    return [kind + "_id", "name"] + (["instruction"] if kind == "task" else [])


def read_registry(path, kind):
    if not path.exists():
        return []
    document = read_json(path)
    entries = document.get(kind + "s") if isinstance(document, dict) else None
    fields = registry_fields(kind)
    if not isinstance(entries, list) or any(
        not isinstance(entry, dict) or any(
            not isinstance(entry.get(key), str) or not entry[key].strip() for key in fields
        ) for entry in entries
    ):
        raise ValueError(f"Invalid {kind} registry: {path}")
    if len({entry[fields[0]] for entry in entries}) != len(entries):
        raise ValueError(f"Duplicate IDs in {path}")
    return entries


def write_registry(path, key, entries):
    temporary = path.with_name(f".{path.name}.{uuid4()}.tmp")
    try:
        write_json(temporary, {key: entries})
        share_with_group(temporary, path.parent, 0o664)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def select_registry_entry(root, kind):
    path = root / (kind + "s.json")
    with registry_lock(root):
        entries = read_registry(path, kind)
        if not path.exists():
            write_registry(path, kind + "s", entries)
    if not entries:
        print(f"No {kind}s registered yet.")
    for index, entry in enumerate(entries, 1):
        detail = f" — {entry['instruction']}" if kind == "task" else ""
        print(f"{index}. {entry['name']}{detail}")
    while True:
        choice = input(f"Select a {kind} by number or enter N to add one: ").strip().lower()
        if choice == "n" or not choice and not entries:
            name = input(f"New {kind} name: ").strip()
            instruction = input("Task instructions: ").strip() if kind == "task" else None
            if not name or instruction == "":
                print("Enter a name and, for a task, instructions.")
                continue
            # A random ID can never collide with one used by an old recording,
            # even after its registry entry was edited or removed.
            entry = {kind + "_id": f"{kind}_{uuid4()}", "name": name}
            if instruction is not None:
                entry["instruction"] = instruction
            with registry_lock(root):
                current = read_registry(path, kind)
                write_registry(path, kind + "s", [*current, entry])
            return entry
        if choice.isascii() and choice.isdecimal() and len(choice) <= len(str(len(entries))):
            index = int(choice)
            if 1 <= index <= len(entries):
                return entries[index - 1]
        print("Choose a listed number or N.")


def new_session_id(setup_id, start):
    return f"{safe_id(setup_id, 'Setup ID')}__{start:%Y%m%dT%H%M%SZ}__{uuid4()}"


def create_session(root, setup_id):
    """Ask for the user and task, then create the session folder and its session.json."""
    root = root.expanduser().resolve()
    check_collection_root(root)
    safe_id(setup_id, "Setup ID")
    user = select_registry_entry(root, "user")
    task = select_registry_entry(root, "task")
    start = datetime.now(timezone.utc)
    session_id = new_session_id(setup_id, start)
    session = {"session_id": session_id, "setup_id": setup_id, "user_id": user["user_id"],
               "user_name": user["name"], "task_id": task["task_id"], "task_name": task["name"],
               "task_instruction": task["instruction"], "started_at_utc": utc_string(start)}
    folder = root / session_id
    folder.mkdir()
    try:
        share_with_group(folder, root, 0o2775)  # Episodes created inside inherit the group.
        (folder / "episodes").mkdir()
        write_json(folder / "session.json", session)
    except BaseException:
        shutil.rmtree(folder)
        raise
    print(f"Recording session: {folder}", flush=True)
    return folder, session


def remove_if_empty(session_folder):
    """Drop a session that ended before anything was kept. Returns True if it was removed."""
    episodes = session_folder / "episodes"
    entries = {path.name for path in session_folder.iterdir()}
    if entries - {"session.json", "episodes"} or (episodes.is_dir() and any(episodes.iterdir())):
        return False
    shutil.rmtree(session_folder)
    return True
