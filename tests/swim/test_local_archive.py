from pathlib import Path

import pytest

from swim.local_archive import (
    archive_file,
    enabled_from_env,
    local_archive_path_from_env,
)


def test_archive_file_preserves_hive_partition_and_source(tmp_path: Path):
    source_root = tmp_path / "source"
    source = (
        source_root
        / "year=2026"
        / "month=11"
        / "day=13"
        / "messages-1.log.gz"
    )
    source.parent.mkdir(parents=True)
    source.write_bytes(b"compressed log bytes")

    destination = archive_file(
        file_path=source,
        base_path=source_root,
        archive_path=tmp_path / "archive",
        prefix="sfdps-logs",
    )

    assert destination == (
        tmp_path
        / "archive"
        / "sfdps-logs"
        / "year=2026"
        / "month=11"
        / "day=13"
        / "messages-1.log.gz"
    )
    assert destination.read_bytes() == source.read_bytes()
    assert source.exists()
    assert list(destination.parent.glob("*.tmp")) == []


def test_archive_file_does_not_replace_existing_file(tmp_path: Path):
    source_root = tmp_path / "source"
    relative_path = Path("year=2026/month=11/day=14/messages-1.log.gz")
    source = source_root / relative_path
    source.parent.mkdir(parents=True)
    source.write_bytes(b"new log bytes")

    archive_root = tmp_path / "archive"
    existing = archive_root / "sfdps-logs" / relative_path
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"existing log bytes")

    destination = archive_file(
        file_path=source,
        base_path=source_root,
        archive_path=archive_root,
        prefix="sfdps-logs",
    )

    assert existing.read_bytes() == b"existing log bytes"
    assert destination != existing
    assert destination.name.startswith("messages-1.log.conflict-")
    assert destination.suffix == ".gz"
    assert destination.read_bytes() == b"new log bytes"


def test_archive_file_reuses_identical_existing_file(tmp_path: Path):
    source_root = tmp_path / "source"
    relative_path = Path("year=2026/month=11/day=14/messages-1.log.gz")
    source = source_root / relative_path
    source.parent.mkdir(parents=True)
    source.write_bytes(b"same log bytes")

    archive_root = tmp_path / "archive"
    existing = archive_root / "sfdps-logs" / relative_path
    existing.parent.mkdir(parents=True)
    existing.write_bytes(source.read_bytes())

    destination = archive_file(
        file_path=source,
        base_path=source_root,
        archive_path=archive_root,
        prefix="sfdps-logs",
    )

    assert destination == existing
    assert list(existing.parent.glob("*.conflict-*.gz")) == []


@pytest.mark.parametrize("disabled_value", ["0", "false", "FALSE", "no", "off"])
def test_local_archive_can_be_disabled(disabled_value: str):
    assert (
        local_archive_path_from_env(
            {"SWIM_LOCAL_ARCHIVE_ENABLED": disabled_value}
        )
        is None
    )


def test_local_archive_defaults_to_app_output():
    assert local_archive_path_from_env({}) == Path("/app/output")


def test_local_archive_path_can_be_overridden():
    assert local_archive_path_from_env(
        {
            "SWIM_LOCAL_ARCHIVE_ENABLED": "true",
            "SWIM_LOCAL_ARCHIVE_PATH": "/data/swim",
        }
    ) == Path("/data/swim")


def test_local_archive_rejects_unknown_boolean():
    with pytest.raises(ValueError, match="SWIM_LOCAL_ARCHIVE_ENABLED"):
        local_archive_path_from_env({"SWIM_LOCAL_ARCHIVE_ENABLED": "sometimes"})


@pytest.mark.parametrize("disabled_value", ["0", "false", "FALSE", "no", "off"])
def test_s3_upload_can_be_disabled(disabled_value: str):
    assert not enabled_from_env(
        "SWIM_S3_UPLOAD_ENABLED",
        environ={"SWIM_S3_UPLOAD_ENABLED": disabled_value},
    )


def test_s3_upload_defaults_to_enabled():
    assert enabled_from_env("SWIM_S3_UPLOAD_ENABLED", environ={})
