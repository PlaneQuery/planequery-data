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
