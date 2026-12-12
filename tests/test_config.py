import os

import pytest

from loopsmith.config import (
    API_KEY_VAR,
    GITHUB_TOKEN_VAR,
    HOME_ENV_FILE,
    ConfigError,
    find_env_file,
    get_api_key,
    get_github_token,
    load_env_file,
    without_secrets,
)


def test_env_file_values_are_loaded(tmp_path, monkeypatch):
    monkeypatch.delenv(API_KEY_VAR, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"# a comment\n\n{API_KEY_VAR}=abc123\n")

    load_env_file(env_file)

    assert get_api_key() == "abc123"


def test_quotes_and_spaces_are_stripped(tmp_path, monkeypatch):
    monkeypatch.delenv(API_KEY_VAR, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f'{API_KEY_VAR} = "abc123" \n')

    load_env_file(env_file)

    assert get_api_key() == "abc123"


def test_real_environment_wins_over_file(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_VAR, "from-environment")
    env_file = tmp_path / ".env"
    env_file.write_text(f"{API_KEY_VAR}=from-file\n")

    load_env_file(env_file)

    assert get_api_key() == "from-environment"


def test_missing_file_is_ignored(tmp_path):
    load_env_file(tmp_path / "does-not-exist")


def test_missing_key_raises_helpful_error(monkeypatch):
    monkeypatch.delenv(API_KEY_VAR, raising=False)

    with pytest.raises(ConfigError, match=".env.example"):
        get_api_key()


def test_model_name_defaults_when_unset_or_empty(monkeypatch):
    from loopsmith.config import DEFAULT_MODEL, MODEL_VAR, get_model_name

    monkeypatch.delenv(MODEL_VAR, raising=False)
    assert get_model_name() == DEFAULT_MODEL

    monkeypatch.setenv(MODEL_VAR, "  ")
    assert get_model_name() == DEFAULT_MODEL

    monkeypatch.setenv(MODEL_VAR, "custom-model")
    assert get_model_name() == "custom-model"


# --- Locating the settings file ---


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    return home


KEY_LINE = f"{API_KEY_VAR}=k\n"


def test_env_file_is_found_in_the_starting_folder(tmp_path, fake_home):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text(KEY_LINE, encoding="utf-8")

    assert find_env_file(project) == project / ".env"


def test_env_file_is_found_in_a_parent_folder(tmp_path, fake_home):
    project = tmp_path / "project"
    deep = project / "examples" / "demo"
    deep.mkdir(parents=True)
    (project / ".env").write_text(KEY_LINE, encoding="utf-8")

    assert find_env_file(deep) == project / ".env"


def test_home_file_is_the_fallback(tmp_path, fake_home):
    project = tmp_path / "project"
    project.mkdir()
    (fake_home / HOME_ENV_FILE).write_text(KEY_LINE, encoding="utf-8")

    assert find_env_file(project) == fake_home / HOME_ENV_FILE


def test_project_file_wins_over_home_file(tmp_path, fake_home):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text(KEY_LINE, encoding="utf-8")
    (fake_home / HOME_ENV_FILE).write_text(KEY_LINE, encoding="utf-8")

    assert find_env_file(project) == project / ".env"


def test_a_project_env_without_the_key_is_passed_over(tmp_path, fake_home):
    # A Spring Boot or Node project often has its own .env. It used to
    # hide ~/.loopsmith.env, so loopsmith said the key was not set.
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("DB_PASSWORD=hunter2\n", encoding="utf-8")
    (fake_home / HOME_ENV_FILE).write_text(KEY_LINE, encoding="utf-8")

    assert find_env_file(project) == fake_home / HOME_ENV_FILE


def test_an_unreadable_env_file_is_passed_over(tmp_path, fake_home):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_bytes(b"\xff\xfe not text")
    (fake_home / HOME_ENV_FILE).write_text(KEY_LINE, encoding="utf-8")

    assert find_env_file(project) == fake_home / HOME_ENV_FILE


def test_only_loopsmiths_own_settings_are_loaded(tmp_path, monkeypatch):
    from loopsmith.config import MODEL_VAR

    for name in (API_KEY_VAR, MODEL_VAR, "DB_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"{API_KEY_VAR}=abc123\n{MODEL_VAR}=some-model\nDB_PASSWORD=hunter2\n",
        encoding="utf-8",
    )

    load_env_file(env_file)

    assert get_api_key() == "abc123"
    assert os.environ[MODEL_VAR] == "some-model"
    # The project's own secrets are none of loopsmith's business.
    assert "DB_PASSWORD" not in os.environ


def test_the_github_token_is_read_from_the_same_settings_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(f"{API_KEY_VAR}=abc123\n{GITHUB_TOKEN_VAR}=gh-token\n", encoding="utf-8")

    load_env_file(env_file)

    assert get_github_token() == "gh-token"


def test_a_missing_github_token_says_how_to_make_one():
    with pytest.raises(ConfigError) as error_info:
        get_github_token()

    message = str(error_info.value)
    assert GITHUB_TOKEN_VAR in message
    assert "Pull requests: Read and write" in message


def test_secrets_are_left_out_of_a_childs_environment():
    environment = {API_KEY_VAR: "k", GITHUB_TOKEN_VAR: "t", "PATH": "/bin"}

    assert without_secrets(environment) == {"PATH": "/bin"}


# --- No test sees another test's settings, or the user's real ones ---
# (the shared fixture in conftest.py; decision 65)


def test_a_setting_written_straight_into_the_environment_part_1():
    os.environ[API_KEY_VAR] = "written-directly"  # as load_env_file does


def test_a_setting_written_straight_into_the_environment_part_2():
    # pytest runs the tests of a file in order, so part 1 has just run.
    # Its setting must not have outlived it.
    assert API_KEY_VAR not in os.environ


def test_inside_tests_the_search_for_a_settings_file_finds_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(f"{API_KEY_VAR}=real-looking\n", encoding="utf-8")

    load_env_file()  # what main() calls: no path, so it would search

    assert API_KEY_VAR not in os.environ


def test_no_file_anywhere_returns_none(tmp_path, fake_home):
    project = tmp_path / "project"
    project.mkdir()

    assert find_env_file(project) is None
