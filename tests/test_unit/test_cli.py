import importlib
import subprocess
import sys
import types

import pytest

from poseinterface import cli
from poseinterface.tools import TOOLS, Tool


@pytest.mark.parametrize("entry_point", ["poseinterface", "extract-clips"])
def test_smoke(entry_point):
    """Smoke test to check entry points."""
    result = subprocess.run([entry_point, "--help"])
    assert result.returncode == 0


@pytest.fixture
def fake_tool(monkeypatch):
    """Register a tool named ``fake`` and return its module."""
    module = types.ModuleType("fake_tool")
    monkeypatch.setitem(sys.modules, "fake_tool", module)
    monkeypatch.setitem(
        TOOLS,
        "fake",
        Tool(module="fake_tool", kind="point-tracker", inputs=()),
    )
    return module


def test_infer_forwards_tool_argv(fake_tool):
    """Test that ``infer`` forwards the tool's argv to the tool's main()."""
    received = []
    fake_tool.main = received.append
    cli.main(
        ["infer", "--tool", "fake", "--video", "v.mp4", "--device", "cuda"]
    )
    assert received == [["--video", "v.mp4", "--device", "cuda"]]


@pytest.mark.parametrize(
    "missing, expected_error, expected_message",
    [
        ("torch", SystemExit, r"(?s)needs 'torch'.*poseinterface\[fake\]"),
        ("poseinterface.notfound", ModuleNotFoundError, None),
        (None, ModuleNotFoundError, None),
    ],
    ids=["third-party", "internal", "unnamed"],
)
def test_infer_import_errors(
    monkeypatch, fake_tool, missing, expected_error, expected_message
):
    """Test how ``infer`` handles tool import errors."""

    # simulate the tool module failing to import ``missing``
    def raise_missing(name):
        raise ModuleNotFoundError(name=missing)

    monkeypatch.setattr(importlib, "import_module", raise_missing)
    with pytest.raises(expected_error, match=expected_message):
        cli.main(["infer", "--tool", "fake"])
