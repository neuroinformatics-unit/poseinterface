import subprocess
import sys
import types

from poseinterface import cli
from poseinterface.tools import TOOLS, Tool


def test_smoke():
    """Smoke test to check entry point."""
    result = subprocess.run(["extract-clips", "--help"])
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
