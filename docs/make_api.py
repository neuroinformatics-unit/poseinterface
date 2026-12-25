"""Generate the Sphinx autosummary index from public package functions.

Only functions defined at module top level are included. Imported functions,
private names, and command-line entry points are excluded.
"""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = REPO_ROOT / "poseinterface"
OUTPUT_PATH = REPO_ROOT / "docs" / "source" / "api_index.rst"
EXCLUDED_FUNCTIONS = {
    "clips": {"main", "parse_args", "wrapper"},
}


def discover_public_functions(
    package_dir: Path,
    excluded_functions: dict[str, set[str]] | None = None,
) -> dict[str, list[str]]:
    """Return module names and their public, locally defined functions."""
    excluded_functions = excluded_functions or {}
    modules = {}
    for path in sorted(package_dir.rglob("*.py")):
        if path.name == "__init__.py":
            continue
        relative_path = path.relative_to(package_dir).with_suffix("")
        module = ".".join(relative_path.parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        functions = sorted(
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not node.name.startswith("_")
            and node.name not in excluded_functions.get(module, set())
        )
        if functions:
            modules[module] = functions
    return modules


def render_api_index(modules: dict[str, list[str]]) -> str:
    """Render a stable Sphinx autosummary index."""
    sections = ["API\n==="]
    for module, functions in sorted(modules.items()):
        section = [
            module,
            "-" * len(module),
            "",
            f".. currentmodule:: poseinterface.{module}",
            "",
            ".. autosummary::",
            "    :toctree: api_generated",
            "    :template: function.rst",
            "",
            *(f"    {name}" for name in sorted(functions)),
        ]
        sections.append("\n".join(section))
    return "\n\n".join(sections) + "\n"


def generate_api_index(package_dir: Path, output_path: Path) -> str:
    """Write and return the generated API index."""
    rendered = render_api_index(
        discover_public_functions(package_dir, EXCLUDED_FUNCTIONS)
    )
    output_path.write_text(rendered, encoding="utf-8")
    return rendered


if __name__ == "__main__":
    generate_api_index(PACKAGE_DIR, OUTPUT_PATH)
