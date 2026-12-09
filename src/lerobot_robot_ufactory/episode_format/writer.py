"""Write one episode into a temporary folder and publish it only once it is complete and valid."""

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import h5py
import numpy as np

from . import validate
from .common import flush_to_disk, write_json


@dataclass
class Dataset:
    """An HDF5 dataset with storage options, e.g. lossless compression for depth images."""
    data: np.ndarray
    options: dict = field(default_factory=dict)


class EpisodeFolder:
    """The temporary folder of one episode, renamed to its final name when published.

    Use as a context manager: an unpublished temporary folder is deleted on exit,
    unless a kept trial could neither be saved nor moved aside.
    """

    def __init__(self, session_folder, session, number):
        self.session, self.number = session, number
        self.final = Path(session_folder) / "episodes" / f"episode_{number:06d}"
        self.temporary = self.final.with_name(self.final.name + ".tmp")
        self.episode_id = str(uuid4())
        self.keep_temporary = False

    def __enter__(self):
        if self.final.exists():
            raise FileExistsError(self.final)
        self.temporary.mkdir()  # Never reuses an occupied temporary path.
        try:
            (self.temporary / "videos").mkdir()
        except BaseException:
            self.temporary.rmdir()
            raise
        return self

    def __exit__(self, *exception):
        if self.temporary.exists() and not self.keep_temporary:
            shutil.rmtree(self.temporary)

    def publish(self, metadata, datasets, *, checks=()):
        """Write trajectory.h5 and metadata.json, validate, then rename into place.

        datasets maps HDF5 paths to arrays (or Dataset). checks are extra
        setup-specific requirements, called as check(metadata) after validation.
        If anything fails, the trial the operator chose to keep is moved aside.
        """
        try:
            self._publish(metadata, datasets, checks)
        except BaseException:
            self._keep_failed_save()
            raise

    def _publish(self, metadata, datasets, checks):
        with h5py.File(self.temporary / "trajectory.h5", "x") as trajectory:
            for path, value in datasets.items():
                options = {}
                if isinstance(value, Dataset):
                    value, options = value.data, value.options
                trajectory.create_dataset(path.lstrip("/"), data=value, **options)
        write_json(self.temporary / "metadata.json", metadata)
        # Looked up at call time so tests can simulate a failing validation.
        validate.validate_episode(self.temporary, self.session)
        for check in checks:
            check(metadata)
        # Only a complete episode may ever appear under its final name, even after a power cut.
        for path in [*self.temporary.rglob("*"), self.temporary]:
            flush_to_disk(path)
        if self.final.exists():
            raise FileExistsError(self.final)
        self.temporary.rename(self.final)
        flush_to_disk(self.final.parent)

    def _keep_failed_save(self):
        # The operator asked to keep this trial: move it aside rather than delete it.
        if not self.temporary.exists():
            return
        target = self.final.parent.parent / "failed_saves" / f"{self.final.name}-{self.episode_id[:8]}"
        try:
            target.parent.mkdir(exist_ok=True)
            self.temporary.rename(target)
        except OSError:
            # For example a full disk. Leave the files where they are rather than delete them.
            self.keep_temporary = True
            logging.exception("Saving %s failed. Its recorded files were left in %s",
                              self.final.name, self.temporary)
            return
        logging.error("Saving %s failed. Its recorded files were kept in %s", self.final.name, target)
