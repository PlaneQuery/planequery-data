import filecmp
import hashlib
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path


LOCAL_ARCHIVE_ENABLED_ENV = "SWIM_LOCAL_ARCHIVE_ENABLED"
LOCAL_ARCHIVE_PATH_ENV = "SWIM_LOCAL_ARCHIVE_PATH"
DEFAULT_LOCAL_ARCHIVE_PATH = "/app/output"

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


def enabled_from_env(
    name: str,
    default: bool = True,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Read a strict boolean environment variable."""
    environ = os.environ if environ is None else environ
    default_value = "true" if default else "false"
    raw_enabled = environ.get(name, default_value).strip().lower()

    if raw_enabled in _TRUE_VALUES:
        return True
    if raw_enabled in _FALSE_VALUES:
        return False

    accepted = ", ".join(sorted(_TRUE_VALUES | _FALSE_VALUES))
    raise ValueError(f"{name} must be one of: {accepted}; got {raw_enabled!r}")


def local_archive_path_from_env(
    environ: Mapping[str, str] | None = None,
) -> Path | None:
    """Return the configured archive path, or None when local archiving is off."""
    environ = os.environ if environ is None else environ
    if not enabled_from_env(LOCAL_ARCHIVE_ENABLED_ENV, environ=environ):
        return None

    return Path(environ.get(LOCAL_ARCHIVE_PATH_ENV, DEFAULT_LOCAL_ARCHIVE_PATH))


def archive_file(
    file_path: str | Path,
    base_path: str | Path,
    archive_path: str | Path,
    prefix: str = "",
) -> Path:
    """Atomically archive a log without replacing any existing file."""
    source = Path(file_path)
    relative_path = source.relative_to(Path(base_path))
    destination = Path(archive_path)
    if prefix:
        destination /= prefix.strip("/")
    destination /= relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)

    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        shutil.copy2(source, temporary_path)
        return _publish_without_replacing(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _publish_without_replacing(temporary_path: Path, destination: Path) -> Path:
    """Publish with a hard link so an existing destination cannot be replaced."""
    try:
        os.link(temporary_path, destination)
        return destination
    except FileExistsError:
        if filecmp.cmp(temporary_path, destination, shallow=False):
            return destination

    digest = _sha256(temporary_path)[:12]
    counter = 0
    while True:
        counter_suffix = "" if counter == 0 else f"-{counter}"
        collision_path = destination.with_name(
            f"{destination.stem}.conflict-{digest}{counter_suffix}"
            f"{destination.suffix}"
        )
        try:
            os.link(temporary_path, collision_path)
            return collision_path
        except FileExistsError:
            if filecmp.cmp(temporary_path, collision_path, shallow=False):
                return collision_path
            counter += 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
