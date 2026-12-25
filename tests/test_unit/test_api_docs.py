import importlib.util
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "docs" / "make_api.py"
SPEC = importlib.util.spec_from_file_location("make_api", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
make_api = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(make_api)


def test_discovery_ignores_private_imported_and_cli_functions(tmp_path):
    package = tmp_path / "poseinterface"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "example.py").write_text(
        "from elsewhere import imported_function\n"
        "def public_function(): pass\n"
        "async def public_async_function(): pass\n"
        "def _private_helper(): pass\n"
        "def wrapper(): pass\n",
        encoding="utf-8",
    )

    actual = make_api.discover_public_functions(
        package, {"example": {"wrapper"}}
    )

    assert actual == {"example": ["public_async_function", "public_function"]}


def test_generated_api_index_matches_current_public_functions():
    repo_root = SCRIPT_PATH.parents[1]
    expected = make_api.render_api_index(
        make_api.discover_public_functions(
            repo_root / "poseinterface", make_api.EXCLUDED_FUNCTIONS
        )
    )

    assert (repo_root / "docs" / "source" / "api_index.rst").read_text(
        encoding="utf-8"
    ) == expected


def test_api_index_generation_is_deterministic(tmp_path):
    package = tmp_path / "poseinterface"
    package.mkdir()
    (package / "zeta.py").write_text("def zebra(): pass\n", encoding="utf-8")
    (package / "alpha.py").write_text("def apple(): pass\n", encoding="utf-8")
    output_path = tmp_path / "api_index.rst"

    first = make_api.generate_api_index(package, output_path)
    second = make_api.generate_api_index(package, output_path)

    assert first == second
    assert output_path.read_text(encoding="utf-8") == first
    assert first.index("alpha") < first.index("zeta")
