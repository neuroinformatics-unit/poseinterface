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


def test_infer_forwards_tool_argv(monkeypatch):
    """Test that ``infer`` forwards the tool's argv to the tool's main()."""
    received = []
    fake = types.ModuleType("fake_tool")
    fake.main = received.append
    monkeypatch.setitem(sys.modules, "fake_tool", fake)
    monkeypatch.setitem(
        TOOLS,
        "fake",
        Tool(module="fake_tool", kind="point-tracker", inputs=()),
    )

    cli.main(
        ["infer", "--tool", "fake", "--video", "v.mp4", "--device", "cuda"]
    )

    assert received == [["--video", "v.mp4", "--device", "cuda"]]
