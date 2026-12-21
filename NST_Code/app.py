import os
import secrets
import threading
import uuid

import torch
from flask import Flask, render_template, send_from_directory
from flask_bootstrap import Bootstrap
from flask_wtf import FlaskForm
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from werkzeug.utils import secure_filename
from wtforms import FileField, FloatField, HiddenField, SubmitField
from wtforms.validators import InputRequired, NumberRange

from NST_Code.utils.models import VGGEncoder, Decoder
from NST_Code.utils.utils import adaptive_instance_normalization

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
    UPLOAD_FOLDER=UPLOAD_FOLDER,
    MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
    WTF_CSRF_TIME_LIMIT=None,
)
Bootstrap(app)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


class UploadForm(FlaskForm):
    content = FileField("Content Image")
    style = FileField("Style Image")
    content_path = HiddenField()
    style_path = HiddenField()
    alpha = FloatField(
        "Alpha",
        default=1.0,
        validators=[InputRequired(), NumberRange(min=0.0, max=1.0)],
    )
    submit = SubmitField("Transfer Style")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VGG_PATH = os.path.join(BASE_DIR, "vgg_normalised.pth")
DECODER_PATH = os.path.join(BASE_DIR, "experiment", "final_exp", "decoder_final.pth")
encoder = None
decoder = None
model_lock = threading.Lock()


def load_models():
    global encoder, decoder
    if encoder is None or decoder is None:
        with model_lock:
            if encoder is None or decoder is None:
                if not os.path.isfile(VGG_PATH) or not os.path.isfile(DECODER_PATH):
                    raise FileNotFoundError("Model checkpoint files are missing.")
                loaded_encoder = VGGEncoder(VGG_PATH).to(device).eval()
                loaded_decoder = Decoder().to(device)
                state = torch.load(DECODER_PATH, map_location=device)
                loaded_decoder.load_state_dict(state)
                loaded_decoder.eval()
                encoder, decoder = loaded_encoder, loaded_decoder
    return encoder, decoder


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_upload(file_storage, prefix):
    original = secure_filename(file_storage.filename or "")
    if not original or not allowed_file(original):
        raise ValueError("Please upload PNG, JPG, or JPEG images only.")
    extension = original.rsplit(".", 1)[1].lower()
    filename = f"{prefix}_{uuid.uuid4().hex}.{extension}"
    file_storage.save(os.path.join(UPLOAD_FOLDER, filename))
    return filename


def style_transfer(content_image, style_image, model_encoder, model_decoder, alpha):
    transform = transforms.Compose([transforms.Resize(512), transforms.ToTensor()])
    content_tensor = transform(content_image).unsqueeze(0).to(device)
    style_tensor = transform(style_image).unsqueeze(0).to(device)

    with torch.inference_mode():
        content_features = model_encoder(content_tensor, is_test=True)
        style_features = model_encoder(style_tensor, is_test=True)
        target_features = adaptive_instance_normalization(content_features, style_features)
        target_features = alpha * target_features + (1 - alpha) * content_features
        output = model_decoder(target_features)

    output = output.squeeze(0).cpu().clamp(0, 1)
    return transforms.ToPILImage()(output)


@app.route("/", methods=["GET", "POST"])
def index():
    form = UploadForm()
    result_image = None
    content_filename = None
    style_filename = None
    error = None

    if form.validate_on_submit():
        try:
            if form.content.data and form.content.data.filename:
                content_filename = save_upload(form.content.data, "content")
            else:
                content_filename = secure_filename(form.content_path.data or "")

            if form.style.data and form.style.data.filename:
                style_filename = save_upload(form.style.data, "style")
            else:
                style_filename = secure_filename(form.style_path.data or "")

            if not content_filename or not style_filename:
                raise ValueError("Please upload both a content image and a style image.")

            content_path = os.path.join(UPLOAD_FOLDER, content_filename)
            style_path = os.path.join(UPLOAD_FOLDER, style_filename)
            if not os.path.isfile(content_path) or not os.path.isfile(style_path):
                raise ValueError("Your uploaded images have expired. Please upload them again.")

            with Image.open(content_path) as image:
                content_image = image.convert("RGB")
            with Image.open(style_path) as image:
                style_image = image.convert("RGB")

            model_encoder, model_decoder = load_models()
            output_image = style_transfer(
                content_image, style_image, model_encoder, model_decoder, form.alpha.data
            )
            result_filename = f"result_{uuid.uuid4().hex}.png"
            output_image.save(os.path.join(UPLOAD_FOLDER, result_filename), format="PNG")
            result_image = result_filename

        except (ValueError, UnidentifiedImageError, OSError, RuntimeError) as exc:
            error = str(exc) or "Unable to process these images. Please try different files."
        except Exception:
            app.logger.exception("Unexpected style-transfer failure")
            error = "Something went wrong while generating the image. Please try again."

    return render_template(
        "index.html",
        form=form,
        result_image=result_image,
        content_image=content_filename,
        style_image=style_filename,
        error=error,
    )


@app.route("/uploads/<path:filename>")
def send_image(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/health")
def health():
    return {"status": "ok", "device": str(device)}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
