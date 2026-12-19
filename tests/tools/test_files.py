"""read_file and write_file: inside the workspace only, UTF-8 text only, within a size limit."""

import os
from pathlib import Path

import pytest

from orchestrator.config import get_settings


def _workspace() -> Path:
    root = Path(get_settings().workspace_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _write(registry, path, content):
    return registry.execute("write_file", {"path": path, "content": content})


def _read(registry, path):
    return registry.execute("read_file", {"path": path})


def test_risk_levels(registry):
    assert registry.risk_of("read_file").value == "low"
    assert registry.risk_of("write_file").value == "medium"
    assert not registry.requires_approval("write_file")


def test_write_then_read_round_trip(registry):
    result = _write(registry, "notes/today.md", "# Notes\nCafé ✓\n")
    assert result.ok and result.content == "wrote 15 characters to notes/today.md"
    assert (_workspace() / "notes" / "today.md").read_bytes() == "# Notes\nCafé ✓\n".encode()
    assert _read(registry, "notes/today.md").content == "# Notes\nCafé ✓\n"


def test_write_overwrites(registry):
    _write(registry, "a.txt", "first")
    _write(registry, "a.txt", "second")
    assert _read(registry, "a.txt").content == "second"


def test_reading_a_missing_file_is_an_error(registry):
    result = _read(registry, "nope.txt")
    assert not result.ok and result.content == "no such file: nope.txt"


def test_reading_a_directory_is_an_error(registry):
    (_workspace() / "folder").mkdir()
    assert not _read(registry, "folder").ok


def test_writing_over_a_directory_is_an_error(registry):
    (_workspace() / "folder").mkdir()
    for path in ("folder", ".", ""):
        result = _write(registry, path, "x")
        assert not result.ok and "is a directory" in result.content


def test_binary_files_are_refused_not_crashed_on(registry):
    (_workspace() / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")
    result = _read(registry, "image.png")
    assert not result.ok and result.content == "image.png is not UTF-8 text"


ESCAPES = ["../outside.txt", "notes/../../outside.txt", "/etc/passwd"]
if os.name == "nt":  # on Linux these are ordinary file names inside the workspace
    ESCAPES += ["C:/Windows/win.ini", "..\\outside.txt"]


@pytest.mark.parametrize("path", ESCAPES)
def test_paths_cannot_escape_the_workspace(registry, path):
    for result in (_read(registry, path), _write(registry, path, "x")):
        assert not result.ok
        assert "escapes the workspace" in result.content or "no such file" in result.content
    assert not (_workspace().parent / "outside.txt").exists()


def test_a_symlink_out_of_the_workspace_is_not_followed(registry, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("do not read")
    try:
        os.symlink(secret, _workspace() / "link.txt")
    except (OSError, NotImplementedError):
        pytest.skip("this system does not let the test create symlinks")
    for result in (_read(registry, "link.txt"), _write(registry, "link.txt", "x")):
        assert not result.ok and "escapes the workspace" in result.content
    assert secret.read_text() == "do not read"


BAD_NAMES = ["bad\x00name.txt"]
if os.name == "nt":
    BAD_NAMES += ["CON", "aux.txt", "what?.txt"]


@pytest.mark.parametrize("path", BAD_NAMES)
def test_unusable_names_are_errors_not_crashes(registry, path):
    for result in (_read(registry, path), _write(registry, path, "x")):
        assert not result.ok  # a ToolResult, not an exception that fails the run


def test_size_limits(registry, monkeypatch):
    monkeypatch.setenv("ORCH_MAX_FILE_BYTES", "10")
    get_settings.cache_clear()
    assert _write(registry, "small.txt", "0123456789").ok
    result = _write(registry, "big.txt", "0123456789A")
    assert not result.ok and "larger than 10 bytes" in result.content
    assert not (_workspace() / "big.txt").exists()

    (_workspace() / "big.txt").write_text("x" * 11)
    result = _read(registry, "big.txt")
    assert not result.ok and "larger than 10 bytes" in result.content
