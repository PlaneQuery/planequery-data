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
    """Atomically copy a source log into the same key layout used in S3."""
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
        os.replace(temporary_path, destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise

    return destination
