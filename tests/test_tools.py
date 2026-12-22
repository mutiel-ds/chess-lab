"""Resolution of external binaries (Stockfish, fastchess) from env vars or configs/local.yaml."""

from pathlib import Path

import pytest
import yaml

from chess_engine import tools

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("CHESS_LAB_STOCKFISH", raising=False)
    monkeypatch.delenv("CHESS_LAB_FASTCHESS", raising=False)
    monkeypatch.delenv("CHESS_LAB_DATA_DIR", raising=False)


def fake_binary(directory, name="engine.exe"):
    path = directory / name
    path.write_text("not a real binary", encoding="utf-8")
    return path


def write_config(directory, data):
    path = directory / "local.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_env_var_names():
    assert tools.ENV_VARS == {
        "stockfish": "CHESS_LAB_STOCKFISH",
        "fastchess": "CHESS_LAB_FASTCHESS",
    }


def test_resolves_from_the_config_file(tmp_path):
    binary = fake_binary(tmp_path)
    config = write_config(tmp_path, {"stockfish": str(binary)})

    assert tools.resolve_tool("stockfish", config_path=config) == binary


def test_each_tool_has_its_own_key(tmp_path):
    stockfish = fake_binary(tmp_path, "sf.exe")
    fastchess = fake_binary(tmp_path, "fc.exe")
    config = write_config(tmp_path, {"stockfish": str(stockfish), "fastchess": str(fastchess)})

    assert tools.resolve_tool("stockfish", config_path=config) == stockfish
    assert tools.resolve_tool("fastchess", config_path=config) == fastchess


def test_env_var_has_priority_over_the_file(tmp_path, monkeypatch):
    from_file = fake_binary(tmp_path, "from_file.exe")
    from_env = fake_binary(tmp_path, "from_env.exe")
    config = write_config(tmp_path, {"fastchess": str(from_file)})
    monkeypatch.setenv("CHESS_LAB_FASTCHESS", str(from_env))

    assert tools.resolve_tool("fastchess", config_path=config) == from_env


def test_env_var_works_without_a_config_file(tmp_path, monkeypatch):
    binary = fake_binary(tmp_path)
    monkeypatch.setenv("CHESS_LAB_STOCKFISH", str(binary))

    assert tools.resolve_tool("stockfish", config_path=tmp_path / "missing.yaml") == binary


def test_the_env_var_of_one_tool_does_not_affect_the_other(tmp_path, monkeypatch):
    monkeypatch.setenv("CHESS_LAB_STOCKFISH", str(fake_binary(tmp_path)))

    with pytest.raises(tools.ToolNotConfiguredError):
        tools.resolve_tool("fastchess", config_path=tmp_path / "missing.yaml")


def test_empty_env_var_counts_as_unset(tmp_path, monkeypatch):
    binary = fake_binary(tmp_path)
    config = write_config(tmp_path, {"stockfish": str(binary)})
    monkeypatch.setenv("CHESS_LAB_STOCKFISH", "")

    assert tools.resolve_tool("stockfish", config_path=config) == binary


def test_returns_a_path_object(tmp_path):
    config = write_config(tmp_path, {"stockfish": str(fake_binary(tmp_path))})

    assert isinstance(tools.resolve_tool("stockfish", config_path=config), Path)


def test_user_home_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    binary = fake_binary(tmp_path, "sf.exe")
    config = write_config(tmp_path, {"stockfish": "~/sf.exe"})

    assert tools.resolve_tool("stockfish", config_path=config) == binary


def test_not_configured_error_names_the_env_var_and_the_file(tmp_path):
    config = tmp_path / "missing.yaml"

    with pytest.raises(tools.ToolNotConfiguredError) as error:
        tools.resolve_tool("stockfish", config_path=config)

    message = str(error.value)
    assert "stockfish" in message
    assert "CHESS_LAB_STOCKFISH" in message
    assert str(config) in message


def test_null_value_in_the_file_counts_as_not_configured(tmp_path):
    config = write_config(tmp_path, {"stockfish": None, "fastchess": ""})

    for name in ("stockfish", "fastchess"):
        with pytest.raises(tools.ToolNotConfiguredError):
            tools.resolve_tool(name, config_path=config)


def test_empty_config_file_counts_as_not_configured(tmp_path):
    config = tmp_path / "local.yaml"
    config.write_text("# only comments\n", encoding="utf-8")

    with pytest.raises(tools.ToolNotConfiguredError):
        tools.resolve_tool("stockfish", config_path=config)


def test_missing_binary_in_the_file_says_where_the_path_came_from(tmp_path):
    ghost = tmp_path / "ghost.exe"
    config = write_config(tmp_path, {"stockfish": str(ghost)})

    with pytest.raises(tools.ToolNotFoundError) as error:
        tools.resolve_tool("stockfish", config_path=config)

    message = str(error.value)
    assert str(ghost) in message
    assert str(config) in message


def test_missing_binary_in_the_env_var_says_where_the_path_came_from(tmp_path, monkeypatch):
    ghost = tmp_path / "ghost.exe"
    monkeypatch.setenv("CHESS_LAB_FASTCHESS", str(ghost))

    with pytest.raises(tools.ToolNotFoundError) as error:
        tools.resolve_tool("fastchess", config_path=tmp_path / "missing.yaml")

    assert str(ghost) in str(error.value)
    assert "CHESS_LAB_FASTCHESS" in str(error.value)


def test_a_directory_is_not_a_binary(tmp_path):
    config = write_config(tmp_path, {"stockfish": str(tmp_path)})

    with pytest.raises(tools.ToolNotFoundError):
        tools.resolve_tool("stockfish", config_path=config)


def test_both_errors_are_runtime_errors():
    assert issubclass(tools.ToolNotConfiguredError, tools.ToolError)
    assert issubclass(tools.ToolNotFoundError, tools.ToolError)
    assert issubclass(tools.ToolError, RuntimeError)


def test_unknown_tool_name_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="lc0"):
        tools.resolve_tool("lc0", config_path=tmp_path / "missing.yaml")


def test_unknown_key_in_the_file_is_rejected(tmp_path):
    config = write_config(tmp_path, {"stokfish": "typo"})

    with pytest.raises(ValueError, match="stokfish"):
        tools.resolve_tool("stockfish", config_path=config)


def test_config_that_is_not_a_mapping_is_rejected(tmp_path):
    config = tmp_path / "local.yaml"
    config.write_text("- a\n- list\n", encoding="utf-8")

    with pytest.raises(ValueError, match="mapping"):
        tools.resolve_tool("stockfish", config_path=config)


def test_find_tool_returns_none_when_not_configured(tmp_path):
    assert tools.find_tool("stockfish", config_path=tmp_path / "missing.yaml") is None


def test_find_tool_returns_the_path_when_configured(tmp_path):
    binary = fake_binary(tmp_path)
    config = write_config(tmp_path, {"stockfish": str(binary)})

    assert tools.find_tool("stockfish", config_path=config) == binary


def test_find_tool_still_reports_a_configured_but_missing_binary(tmp_path):
    config = write_config(tmp_path, {"stockfish": str(tmp_path / "ghost.exe")})

    with pytest.raises(tools.ToolNotFoundError):
        tools.find_tool("stockfish", config_path=config)


def test_default_config_path_is_configs_local_yaml_in_the_repo():
    assert tools.default_config_path() == ROOT / "configs" / "local.yaml"


def test_resolve_uses_the_default_config_when_no_path_is_given(tmp_path, monkeypatch):
    binary = fake_binary(tmp_path)
    config = write_config(tmp_path, {"stockfish": str(binary)})
    monkeypatch.setattr(tools, "default_config_path", lambda: config)

    assert tools.resolve_tool("stockfish") == binary


def test_example_config_documents_both_tools():
    example = yaml.safe_load((ROOT / "configs" / "local.example.yaml").read_text("utf-8"))
    assert set(example) == {"stockfish", "fastchess"}


def test_example_config_is_commented_for_windows_and_macos():
    text = (ROOT / "configs" / "local.example.yaml").read_text("utf-8")
    assert "Windows" in text
    assert "macOS" in text
    assert "CHESS_LAB_STOCKFISH" in text


def test_local_config_is_git_ignored():
    lines = (ROOT / ".gitignore").read_text("utf-8").splitlines()
    assert "configs/local.yaml" in lines


def test_external_marker_is_registered():
    text = (ROOT / "pyproject.toml").read_text("utf-8")
    assert "external" in text


def test_config_file_is_read_as_utf8(tmp_path):
    binary = fake_binary(tmp_path)
    config = tmp_path / "local.yaml"
    config.write_bytes(f"# Árbol de binarios\nstockfish: {binary.as_posix()}\n".encode())

    assert tools.resolve_tool("stockfish", config_path=config) == binary


def test_error_messages_mention_what_to_do(tmp_path):
    with pytest.raises(tools.ToolNotConfiguredError, match=r"configs.local\.example\.yaml"):
        tools.resolve_tool("fastchess", config_path=tmp_path / "x.yaml")
    with pytest.raises(
        ValueError, match=r"Unknown tool 'lc0'; known: \['fastchess', 'stockfish'\]"
    ):
        tools.find_tool("lc0")


# --- Data directory --------------------------------------------------------------------------


def test_data_dir_env_var_name():
    assert tools.DATA_DIR_ENV_VAR == "CHESS_LAB_DATA_DIR"


def test_data_dir_defaults_to_data_in_the_repo_root(tmp_path):
    assert tools.resolve_data_dir(config_path=tmp_path / "missing.yaml") == ROOT / "data"


def test_data_dir_comes_from_the_config_file(tmp_path):
    config = write_config(tmp_path, {"data_dir": str(tmp_path / "mine")})

    assert tools.resolve_data_dir(config_path=config) == tmp_path / "mine"


def test_data_dir_env_var_has_priority_over_the_file(tmp_path, monkeypatch):
    config = write_config(tmp_path, {"data_dir": str(tmp_path / "from_file")})
    monkeypatch.setenv("CHESS_LAB_DATA_DIR", str(tmp_path / "from_env"))

    assert tools.resolve_data_dir(config_path=config) == tmp_path / "from_env"


def test_empty_data_dir_env_var_counts_as_unset(tmp_path, monkeypatch):
    config = write_config(tmp_path, {"data_dir": str(tmp_path / "from_file")})
    monkeypatch.setenv("CHESS_LAB_DATA_DIR", "")

    assert tools.resolve_data_dir(config_path=config) == tmp_path / "from_file"


def test_null_or_empty_data_dir_in_the_file_counts_as_unset(tmp_path):
    for value in (None, ""):
        config = write_config(tmp_path, {"data_dir": value})

        assert tools.resolve_data_dir(config_path=config) == ROOT / "data"


def test_data_dir_does_not_need_to_exist(tmp_path):
    config = write_config(tmp_path, {"data_dir": str(tmp_path / "not" / "yet")})

    assert not tools.resolve_data_dir(config_path=config).exists()


def test_data_dir_expands_the_user_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    config = write_config(tmp_path, {"data_dir": "~/chess-data"})

    assert tools.resolve_data_dir(config_path=config) == tmp_path / "chess-data"


def test_relative_data_dir_in_the_file_is_relative_to_the_repo_root(tmp_path):
    config = write_config(tmp_path, {"data_dir": "../shared-data"})

    assert tools.resolve_data_dir(config_path=config) == ROOT / ".." / "shared-data"


def test_relative_data_dir_in_the_env_var_is_relative_to_the_working_directory(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHESS_LAB_DATA_DIR", "rel-data")

    assert tools.resolve_data_dir(config_path=tmp_path / "x.yaml") == Path.cwd() / "rel-data"


def test_data_dir_must_be_a_string(tmp_path):
    config = write_config(tmp_path, {"data_dir": ["a", "b"]})

    with pytest.raises(ValueError, match="data_dir"):
        tools.resolve_data_dir(config_path=config)


def test_data_dir_and_tools_live_in_the_same_file(tmp_path):
    binary = fake_binary(tmp_path)
    config = write_config(tmp_path, {"stockfish": str(binary), "data_dir": str(tmp_path / "d")})

    assert tools.resolve_tool("stockfish", config_path=config) == binary
    assert tools.resolve_data_dir(config_path=config) == tmp_path / "d"


def test_a_typo_next_to_data_dir_is_still_rejected(tmp_path):
    config = write_config(tmp_path, {"data_dir": str(tmp_path), "datadir": "x"})

    with pytest.raises(ValueError, match="datadir"):
        tools.resolve_data_dir(config_path=config)


def test_unknown_key_error_lists_data_dir_among_the_known_keys(tmp_path):
    config = write_config(tmp_path, {"oops": "x"})

    with pytest.raises(ValueError, match="data_dir"):
        tools.resolve_tool("stockfish", config_path=config)


def test_the_example_config_documents_data_dir():
    text = (ROOT / "configs" / "local.example.yaml").read_text(encoding="utf-8")

    assert "data_dir" in text
    assert "CHESS_LAB_DATA_DIR" in text


def test_the_default_paths_are_spelled_exactly():
    # Compared as text: on Windows and macOS paths are equal whatever their case.
    assert str(tools.default_config_path()) == str(ROOT / "configs" / "local.yaml")
    assert str(tools.resolve_data_dir(config_path=ROOT / "no-such-file.yaml")) == str(ROOT / "data")
