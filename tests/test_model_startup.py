import runpy
from unittest.mock import Mock

import pytest

import app as app_model


@pytest.fixture(autouse=True)
def reset_model(monkeypatch):
    monkeypatch.setattr(app_model, "model", None)


def test_initialize_model_loads_successfully(monkeypatch):
    expected_model = Mock()

    load_model = Mock(return_value=expected_model)

    monkeypatch.setattr(
        app_model.keras.saving,
        "load_model",
        load_model,
    )

    app_model.initialize_model()

    assert app_model.get_model() is expected_model

    load_model.assert_called_once_with(
        app_model.MODEL_PATH,
        compile=False,
    )


def test_initialize_model_propagates_load_failure(monkeypatch):
    load_model = Mock(side_effect=OSError("Model loading failed"))

    monkeypatch.setattr(
        app_model.keras.saving,
        "load_model",
        load_model,
    )

    with pytest.raises(OSError, match="Model loading failed"):
        app_model.initialize_model()

    assert app_model.model is None

    with pytest.raises(RuntimeError, match="Model is not initialized"):
        app_model.get_model()

    load_model.assert_called_once()


def test_get_model_rejects_uninitialized_model(monkeypatch):
    load_model = Mock()

    monkeypatch.setattr(
        app_model.keras.saving,
        "load_model",
        load_model,
    )

    with pytest.raises(RuntimeError, match="Model is not initialized"):
        app_model.get_model()

    load_model.assert_not_called()


def test_initialize_model_reuses_loaded_model(monkeypatch):
    expected_model = Mock()

    load_model = Mock(return_value=expected_model)

    monkeypatch.setattr(
        app_model.keras.saving,
        "load_model",
        load_model,
    )

    app_model.initialize_model()
    app_model.initialize_model()

    assert app_model.get_model() is expected_model

    load_model.assert_called_once()


def test_wsgi_startup_fails_when_model_loading_fails(monkeypatch):
    load_model = Mock(side_effect=OSError("Model loading failed"))

    monkeypatch.setattr(
        app_model.keras.saving,
        "load_model",
        load_model,
    )

    with pytest.raises(OSError, match="Model loading failed"):
        runpy.run_module("wsgi")

    assert app_model.model is None
    load_model.assert_called_once()
