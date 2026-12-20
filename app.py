import logging
import os
import warnings
from pathlib import Path
from typing import BinaryIO, TypedDict

from inference import predict_probabilities

#  【設定】TensorFlowのログ（oneDNNなどの通知）を抑制
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # 警告以外は表示しない
import keras  # type: ignore[import-untyped]
import numpy as np
from flask import (
    Flask,
    request,
    jsonify,
    render_template,
)
from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import RequestEntityTooLarge

# ===== ロギング設定 (チーム開発仕様) =====
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "image_classifier.h5"


MAX_FILE_SIZE = 5 * 1024 * 1024
MAX_REQUEST_SIZE = 6 * 1024 * 1024

MAX_IMAGE_WIDTH = 4096
MAX_IMAGE_HEIGHT = 4096
MAX_IMAGE_PIXELS = 16_000_000


class ImageFormatRule(TypedDict):
    extensions: frozenset[str]
    mime_type: str


IMAGE_FORMAT_RULES: dict[str, ImageFormatRule] = {
    "PNG": {
        "extensions": frozenset({".png"}),
        "mime_type": "image/png",
    },
    "JPEG": {
        "extensions": frozenset({".jpg", ".jpeg"}),
        "mime_type": "image/jpeg",
    },
}

ALLOWED_EXTENSIONS = frozenset(
    extension
    for rule in IMAGE_FORMAT_RULES.values()
    for extension in rule["extensions"]
)

ALLOWED_MIME_TYPES = frozenset(
    rule["mime_type"] for rule in IMAGE_FORMAT_RULES.values()
)

LABELS = ["飛行機", "自動車", "鳥", "猫", "鹿", "犬", "カエル", "馬", "船", "トラック"]
RESULT_COUNT = 3
TTA_CROP_RATIOS = (1.0,)

app = Flask(__name__)
app.config.update(
    MAX_CONTENT_LENGTH=MAX_REQUEST_SIZE,
    MAX_FORM_PARTS=8,
)

# ===== 起動時に初期化した推論モデルを保持 =====
model: keras.Model | None = None


class UploadValidationError(Exception):
    """ユーザーへ安全に返せるアップロード検証エラー。"""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def initialize_model() -> None:

    global model

    if model is not None:
        return

    loaded_model = keras.saving.load_model(
        MODEL_PATH,
        compile=False,
    )

    logger.info(
        "Model shape: input=%s output=%s",
        loaded_model.input_shape,
        loaded_model.output_shape,
    )

    model = loaded_model

    logger.info("Model loaded successfully")


def get_model() -> keras.Model:
    if model is None:
        raise RuntimeError("Model is not initialized")

    return model


def get_file_extension(filename):
    return Path(filename).suffix.lower()


def is_allowed_extension(filename: str) -> bool:
    return get_file_extension(filename) in ALLOWED_EXTENSIONS


def get_uploaded_file_size(uploaded_file: FileStorage) -> int:
    try:
        uploaded_file.stream.seek(0, os.SEEK_END)
        file_size = uploaded_file.stream.tell()
        return file_size
    finally:
        uploaded_file.stream.seek(0)


def validate_file_size(uploaded_file: FileStorage) -> None:
    file_size = get_uploaded_file_size(uploaded_file)

    if file_size <= 0:
        raise UploadValidationError(
            "空のファイルはアップロードできません。",
            status_code=400,
        )
    if file_size > MAX_FILE_SIZE:
        raise UploadValidationError(
            "ファイルサイズは5MB以下にしてください。",
            status_code=413,
        )


def validate_declared_mime_type(uploaded_file: FileStorage) -> str:
    declared_mime_type = (uploaded_file.mimetype or "").lower()

    if declared_mime_type not in ALLOWED_MIME_TYPES:
        raise UploadValidationError(
            "PNGまたはJPEG画像を選択してください。",
            status_code=415,
        )
    return declared_mime_type


def validate_detected_image_format(
    filename: str,
    declared_mime_type: str,
    detected_format: str | None,
) -> None:
    normalized_format = (detected_format or "").upper()
    format_rule = IMAGE_FORMAT_RULES.get(normalized_format)

    if format_rule is None:
        raise UploadValidationError(
            "対応していない画像形式です。",
            status_code=415,
        )

    extension = get_file_extension(filename)

    if extension not in format_rule["extensions"]:
        raise UploadValidationError(
            "ファイルの拡張子と画像形式が一致しません。",
            status_code=415,
        )
    normalized_mime_type = declared_mime_type.split(";", 1)[0].strip().lower()

    if normalized_mime_type != format_rule["mime_type"]:
        raise UploadValidationError(
            "MIMEタイプと画像形式が一致しません。",
            status_code=415,
        )


def validate_image_dimensions(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise UploadValidationError(
            "画像サイズが不正です。",
            status_code=400,
        )
    if width > MAX_IMAGE_WIDTH or height > MAX_IMAGE_HEIGHT:
        raise UploadValidationError(
            "画像の縦横サイズが上限を超えています。",
            status_code=400,
        )
    if width * height > MAX_IMAGE_PIXELS:
        raise UploadValidationError(
            "画像の総ピクセル数が上限を超えています。",
            status_code=400,
        )


def validate_image_content(
    uploaded_file: FileStorage,
    declared_mime_type: str,
) -> None:
    detected_format = None

    try:
        with warnings.catch_warnings():
            # 巨大画像によるメモリ消費を通常のエラーとして処理する
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            uploaded_file.stream.seek(0)

            with Image.open(
                uploaded_file.stream,
                formats=("PNG", "JPEG"),
            ) as image:
                detected_format = image.format
                width, height = image.size

                validate_detected_image_format(
                    uploaded_file.filename or "",
                    declared_mime_type,
                    detected_format,
                )
                validate_image_dimensions(width, height)

                image.verify()

            uploaded_file.stream.seek(0)
            with Image.open(
                uploaded_file.stream,
                formats=("PNG", "JPEG"),
            ) as image:
                validate_image_dimensions(*image.size)

                image.load()
    except UploadValidationError:
        raise

    except (
        UnidentifiedImageError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
        OSError,
        ValueError,
    ) as error:
        logger.warning("Invalid image content: error=%s", type(error).__name__)
        raise UploadValidationError(
            "有効なPNGまたはJPEG画像ではありません。",
            status_code=400,
        ) from error

    finally:
        uploaded_file.stream.seek(0)


def validate_uploaded_file(uploaded_file: FileStorage) -> None:
    if not uploaded_file.filename:
        raise UploadValidationError(
            "画像ファイルを選択してください。",
            status_code=400,
        )
    if not is_allowed_extension(uploaded_file.filename):
        raise UploadValidationError(
            "PNGまたはJPEG画像を選択してください。",
            status_code=415,
        )
    validate_file_size(uploaded_file)

    declared_mime_type = validate_declared_mime_type(uploaded_file)

    validate_image_content(
        uploaded_file,
        declared_mime_type,
    )


def predict_image(image_stream: BinaryIO) -> list[dict[str, float | str]]:
    averaged_prediction = predict_probabilities(
        image_stream,
        model=get_model(),
        crop_ratios=TTA_CROP_RATIOS,
        class_count=len(LABELS),
    )

    logger.info(
        "Inference completed: crop_ratios=%s model_calls=%d",
        TTA_CROP_RATIOS,
        len(TTA_CROP_RATIOS),
    )

    sorted_indices = np.argsort(averaged_prediction)[::-1]
    predictions: list[dict[str, float | str]] = []

    for index in sorted_indices[:RESULT_COUNT]:
        label_index = int(index)
        probability = float(averaged_prediction[label_index])

        predictions.append(
            {
                "label": LABELS[label_index],
                "probability": round(probability * 100, 1),
            }
        )

    return predictions


@app.after_request
def set_security_headers(response):
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "img-src 'self' blob:; connect-src 'self'; form-action 'self'; "
        "base-uri 'none'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.endpoint == "result":
        response.headers["Cache-Control"] = "no-store"
        response.vary.add("Accept")
    return response


def wants_json() -> bool:
    return (
        request.accept_mimetypes["application/json"]
        > request.accept_mimetypes["text/html"]
    )


def upload_error(message: str, status_code: int):
    if wants_json():
        return jsonify(error=message), status_code
    return render_template("index.html", error_message=message), status_code


@app.errorhandler(RequestEntityTooLarge)
def handle_request_too_large(error):
    logger.warning("Upload request exceeded multipart limits")
    return upload_error(
        "アップロードの上限を超えました。5MB以下の画像を1枚選択してください。",
        413,
    )


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/result", methods=["POST"])
def result():
    uploaded_files = request.files.getlist("file")
    if len(uploaded_files) != 1 or len(request.files) != 1:
        return upload_error("画像ファイルを1枚選択してください。", 400)

    uploaded_file = uploaded_files[0]
    try:
        validate_uploaded_file(uploaded_file)
    except UploadValidationError as error:
        logger.warning(
            "Upload validation failed: status=%s message=%s",
            error.status_code,
            error.message,
        )
        return upload_error(error.message, error.status_code)

    try:
        predictions = predict_image(uploaded_file.stream)
    except Exception as error:
        logger.error(
            "Image classification failed: error=%s",
            type(error).__name__,
        )
        return upload_error("画像の判定中にエラーが発生しました。", 500)

    if wants_json():
        return jsonify(predictions=predictions)
    return render_template("result.html", predictions=predictions)


if __name__ == "__main__":
    initialize_model()

    logger.info("Starting Flask development server")

    app.run(debug=True, port=5000, use_reloader=False)

# コード内のコメント: 日本語でOK（日本人チームなら理解しやすさ優先）。

# ログ出力（printなど）: 英語推奨（文字化け防止、検索性向上）。

# ユーザーの画面: 日本語（ターゲットユーザーに合わせる）
