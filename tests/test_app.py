from io import BytesIO

import numpy as np
import pytest
import logging
from PIL import Image

import app as app_model

from struct import pack
from zlib import crc32
from unittest.mock import Mock


from werkzeug.datastructures import FileStorage


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(app_model.app.config, "TESTING", True)
    with app_model.app.test_client() as test_client:
        yield test_client


@pytest.fixture
def upload_save(monkeypatch):
    save = Mock(side_effect=AssertionError("Unexpected upload save"))
    monkeypatch.setattr(FileStorage, "save", save)
    return save


def test_homepage_loads(client):
    response = client.get("/")

    assert response.status_code == 200


def test_result_rejects_missing_file(client):
    response = client.post("/result")

    assert response.status_code == 400
    assert "画像ファイルを1枚選択してください。" in response.get_data(as_text=True)


def test_result_redirects_invalid_extension(client):
    data = {"file": (BytesIO(b"not an image"), "test.txt")}
    response = client.post("/result", data=data, content_type="multipart/form-data")

    assert response.status_code == 415
    assert "PNGまたはJPEG画像を選択してください。".encode() in response.data


def create_test_image():
    img = Image.new("RGB", (32, 32), color="red")
    img_bytes = BytesIO()
    img.save(img_bytes, format="PNG")
    img_bytes.seek(0)
    return img_bytes


# 本物のモデル読み込みを避け、/result の画面表示までを安定してテストする
class DummyModel:
    def predict(self, x, verbose=0):
        return np.array([[0.9, 0.05, 0.03, 0.01, 0.01, 0, 0, 0, 0, 0]])


def test_result_returns_predictions_for_valid_png(client, monkeypatch, upload_save):
    monkeypatch.setattr(app_model, "get_model", lambda: DummyModel())

    response = client.post(
        "/result",
        data={"file": (create_test_image(), "test.png")},
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    upload_save.assert_not_called()
    payload = response.get_json()
    assert set(payload) == {"predictions"}
    assert len(payload["predictions"]) == 3
    assert payload["predictions"][0] == {
        "label": "飛行機",
        "probability": 90.0,
    }


def test_result_does_not_log_uploaded_filename(client, monkeypatch, caplog):
    monkeypatch.setattr(
        app_model,
        "get_model",
        lambda: DummyModel(),
    )

    filename = "private_photo_7f3a91.png"

    with caplog.at_level(logging.INFO):
        response = client.post(
            "/result",
            data={
                "file": (
                    create_test_image(),
                    filename,
                    "image/png",
                )
            },
            content_type="multipart/form-data",
            headers={"Accept": "application/json"},
        )

    assert response.status_code == 200
    assert len(response.get_json()["predictions"]) == 3
    assert "Inference completed" in caplog.text
    assert filename not in caplog.text
    assert "private_photo_7f3a91" not in caplog.text


@pytest.mark.parametrize(
    ("extra_bytes", "expected_status"),
    [(0, 200), (1, 413)],
)
def test_result_enforces_request_size_limit(
    client, monkeypatch, extra_bytes, expected_status
):
    get_model = Mock(return_value=DummyModel())
    monkeypatch.setattr(app_model, "get_model", get_model)

    boundary = b"classifier-test-boundary"
    delimiter = b"--" + boundary
    file_part = (
        delimiter
        + b'\r\nContent-Disposition: form-data; name="file"; filename="test.png"\r\n'
        + b"Content-Type: image/png\r\n\r\n"
        + create_png_at_file_size_limit()
        + b"\r\n"
    )

    # フォーム項目を4つに分け、本文全体を指定された容量に合わせる。
    field_headers = [
        delimiter
        + f'\r\nContent-Disposition: form-data; name="padding_{index}"\r\n\r\n'.encode()
        for index in range(4)
    ]
    closing = delimiter + b"--\r\n"
    target_size = app_model.MAX_REQUEST_SIZE + extra_bytes
    size_without_values = (
        len(file_part)
        + len(closing)
        + sum(len(header) + len(b"\r\n") for header in field_headers)
    )
    field_size, remainder = divmod(
        target_size - size_without_values, len(field_headers)
    )
    fields = b"".join(
        header + b"x" * (field_size + (index < remainder)) + b"\r\n"
        for index, header in enumerate(field_headers)
    )
    body = file_part + fields + closing
    assert len(body) == target_size

    response = client.post(
        "/result",
        data=BytesIO(body),
        content_type=f"multipart/form-data; boundary={boundary.decode('ascii')}",
        headers={"Accept": "application/json"},
    )

    assert response.status_code == expected_status
    if expected_status == 200:
        assert len(response.get_json()["predictions"]) == 3
        get_model.assert_called_once()
    else:
        get_model.assert_not_called()


def create_png_at_file_size_limit():
    png = create_test_image().getvalue()

    # PNGの終端チャンクの直前に補助チャンクを入れ、容量を上限に合わせる。
    padding_size = app_model.MAX_FILE_SIZE - len(png) - 12
    chunk_data = b"paDd" + b"\x00" * padding_size
    padding_chunk = (
        pack(">I", padding_size) + chunk_data + pack(">I", crc32(chunk_data))
    )
    png_at_limit = png[:-12] + padding_chunk + png[-12:]
    assert len(png_at_limit) == app_model.MAX_FILE_SIZE
    return png_at_limit


def test_result_accepts_png_at_file_size_limit(client, monkeypatch):
    monkeypatch.setattr(app_model, "get_model", lambda: DummyModel())

    png_at_limit = create_png_at_file_size_limit()

    response = client.post(
        "/result",
        data={"file": (BytesIO(png_at_limit), "at-limit.png")},
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )

    assert response.status_code == 200
    assert len(response.get_json()["predictions"]) == 3


class FailingModel:
    def predict(self, *_args, **_kwargs):
        raise RuntimeError("simulated prediction failure")


def test_result_does_not_save_invalid_image(client, upload_save):

    response = client.post(
        "/result",
        data={
            "file": (
                BytesIO(b"not an image"),
                "fake.png",
                "image/png",
            )
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert response.headers["Cache-Control"] == "no-store"
    upload_save.assert_not_called()


def test_result_does_not_log_sensitive_prediction_error(client, monkeypatch, caplog):
    filename = "private_prediction_6b82af.png"
    sensitive_detail = "private_detail_42cd"

    model = Mock()
    model.predict.side_effect = RuntimeError(sensitive_detail)

    monkeypatch.setattr(app_model, "get_model", lambda: model)

    with caplog.at_level(logging.INFO):
        response = client.post(
            "/result",
            data={
                "file": (
                    create_test_image(),
                    filename,
                    "image/png",
                )
            },
            content_type="multipart/form-data",
            headers={"Accept": "application/json"},
        )

    assert response.status_code == 500
    assert response.headers["Cache-Control"] == "no-store"

    assert response.get_json() == {"error": "画像の判定中にエラーが発生しました。"}

    model.predict.assert_called_once()

    assert "Image classification failed" in caplog.text

    assert filename not in caplog.text
    assert "private_prediction_6b82af" not in caplog.text
    assert sensitive_detail not in caplog.text


def test_result_does_not_save_when_prediction_fails(client, monkeypatch, upload_save):

    monkeypatch.setattr(
        app_model,
        "get_model",
        lambda: FailingModel(),
    )
    response = client.post(
        "/result",
        data={
            "file": (
                create_test_image(),
                "sample.png",
                "image/png",
            )
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 500
    assert "画像の判定中にエラーが発生しました。".encode() in response.data
    assert response.headers["Cache-Control"] == "no-store"
    upload_save.assert_not_called()


def test_result_does_not_log_invalid_image_data(client, monkeypatch, caplog):
    filename = "private_invalid_8c42d1.png"
    invalid_content = b"private_image_content_9d73ab"

    get_model = Mock()
    monkeypatch.setattr(app_model, "get_model", get_model)

    with caplog.at_level(logging.INFO):
        response = client.post(
            "/result",
            data={
                "file": (
                    BytesIO(invalid_content),
                    filename,
                    "image/png",
                )
            },
            content_type="multipart/form-data",
            headers={"Accept": "application/json"},
        )

    assert response.status_code == 400
    assert response.headers["Cache-Control"] == "no-store"

    get_model.assert_not_called()

    assert "Invalid image content" in caplog.text
    assert "Upload validation failed" in caplog.text

    assert filename not in caplog.text
    assert "private_invalid_8c42d1" not in caplog.text
    assert "private_image_content_9d73ab" not in caplog.text


def test_result_recovers_after_prediction_failure(client, monkeypatch, upload_save):
    model = DummyModel()
    predict = Mock(
        side_effect=[
            RuntimeError("simulated prediction failure"),
            model.predict(None),
        ]
    )
    monkeypatch.setattr(model, "predict", predict)
    monkeypatch.setattr(app_model, "get_model", lambda: model)

    failed_response = client.post(
        "/result",
        data={"file": (create_test_image(), "first.png")},
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )
    assert failed_response.status_code == 500
    assert failed_response.get_json() == {
        "error": "画像の判定中にエラーが発生しました。"
    }
    assert failed_response.headers["Cache-Control"] == "no-store"

    recovered_response = client.post(
        "/result",
        data={"file": (create_test_image(), "second.png")},
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )

    assert recovered_response.status_code == 200
    assert len(recovered_response.get_json()["predictions"]) == 3
    assert recovered_response.headers["Cache-Control"] == "no-store"
    assert predict.call_count == 2
    upload_save.assert_not_called()


def test_uploaded_image_route_is_removed(client):
    assert all(
        not rule.rule.startswith("/uploads/")
        for rule in app_model.app.url_map.iter_rules()
    )
    assert client.get("/uploads/sample.png").status_code == 404


def test_result_rejects_file_larger_than_limit(client):
    oversized_file = BytesIO(b"x" * (app_model.MAX_FILE_SIZE + 1))

    response = client.post(
        "/result",
        data={"file": (oversized_file, "large.png")},
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )

    assert response.status_code == 413
    assert "ファイルサイズは5MB以下にしてください" in response.get_json()["error"]


def test_result_does_not_log_image_exif(client, monkeypatch, caplog):
    monkeypatch.setattr(
        app_model,
        "get_model",
        lambda: DummyModel(),
    )

    sensitive_metadata = "private_exif_5d71ac"

    image = Image.new("RGB", (64, 64), color="green")

    exif = Image.Exif()
    exif[270] = sensitive_metadata

    image_bytes = BytesIO()
    image.save(image_bytes, format="JPEG", exif=exif)

    image_data = image_bytes.getvalue()

    with Image.open(BytesIO(image_data)) as saved_image:
        assert saved_image.getexif()[270] == sensitive_metadata

    with caplog.at_level(logging.INFO):
        response = client.post(
            "/result",
            data={
                "file": (
                    BytesIO(image_data),
                    "sample.jpg",
                    "image/jpeg",
                )
            },
            content_type="multipart/form-data",
            headers={"Accept": "application/json"},
        )

    assert response.status_code == 200
    assert len(response.get_json()["predictions"]) == 3
    assert response.headers["Cache-Control"] == "no-store"

    assert "Inference completed" in caplog.text
    assert sensitive_metadata not in caplog.text
