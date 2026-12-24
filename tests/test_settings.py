from pathlib import Path

import pytest

from recsys.settings import Settings


def test_defaults():
    settings = Settings.from_env({})
    assert settings.data_dir == Path("data")
    assert settings.seed == 42
    assert settings.top_k == 10
    assert settings.batch_size == 64


def test_env_overrides():
    env = {"RECSYS_SEED": "7", "RECSYS_DATA_DIR": "/tmp/data", "RECSYS_MODEL_NAME": "tiny"}
    settings = Settings.from_env(env)
    assert settings.seed == 7
    assert settings.data_dir == Path("/tmp/data")
    assert settings.model_name == "tiny"


def test_invalid_number_names_the_variable():
    with pytest.raises(ValueError, match="RECSYS_SEED"):
        Settings.from_env({"RECSYS_SEED": "abc"})


def test_top_k_must_be_positive():
    with pytest.raises(ValueError, match="top_k"):
        Settings.from_env({"RECSYS_TOP_K": "0"})


def test_batch_size_must_be_positive():
    with pytest.raises(ValueError, match="batch_size"):
        Settings.from_env({"RECSYS_BATCH_SIZE": "0"})


def test_settings_are_immutable():
    settings = Settings.from_env({})
    with pytest.raises(AttributeError):
        settings.seed = 1
