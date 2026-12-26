import time
import uuid
import io
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from flask import Flask, jsonify, render_template, request, url_for
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO


# =====================================================
# Configuration
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "static" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

CLASSIFIER_PATH = MODEL_DIR / "model.onnx"
SEGMENTATION_PATH = MODEL_DIR / "best.pt"

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

IMAGE_SIZE = (300, 300)

ALLOWED_EXTENSIONS = {
    "png", "jpg", "jpeg", "bmp", "webp"
}

MAX_UPLOAD_MB = 12

MASK_COLOR_RGB = (0, 255, 255)
MASK_ALPHA = 0.4

YOLO_CONFIDENCE = 0.25


# =====================================================
# Flask
# =====================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


# =====================================================
# Load ONNX Classification Model
# =====================================================

if not CLASSIFIER_PATH.is_file():
    raise FileNotFoundError(
        f"ONNX model not found: {CLASSIFIER_PATH}"
    )

print("Loading ONNX classification model...")

classifier = ort.InferenceSession(
    str(CLASSIFIER_PATH),
    providers=["CPUExecutionProvider"]
)

classifier_input = classifier.get_inputs()[0]
classifier_output = classifier.get_outputs()[0]

INPUT_NAME = classifier_input.name
OUTPUT_NAME = classifier_output.name

INPUT_SHAPE = classifier_input.shape

print("ONNX model loaded successfully.")

print("Input name:", INPUT_NAME)
print("Input shape:", INPUT_SHAPE)
print("Output name:", OUTPUT_NAME)


# =====================================================
# Detect ONNX Input Format
# =====================================================

# Supports:
# NHWC: [None, 300, 300, 3]
# NCHW: [None, 3, 300, 300]

if len(INPUT_SHAPE) != 4:
    raise RuntimeError(
        f"Expected a 4D ONNX input, got: {INPUT_SHAPE}"
    )

if INPUT_SHAPE[-1] == 3:
    INPUT_LAYOUT = "NHWC"

elif INPUT_SHAPE[1] == 3:
    INPUT_LAYOUT = "NCHW"

else:
    raise RuntimeError(
        f"Could not identify ONNX input layout: {INPUT_SHAPE}"
    )

print("Detected input layout:", INPUT_LAYOUT)


# =====================================================
# Load YOLO Segmentation Model
# =====================================================

if not SEGMENTATION_PATH.is_file():
    raise FileNotFoundError(
        f"YOLO model not found: {SEGMENTATION_PATH}"
    )

print("Loading YOLO segmentation model...")

segmenter = YOLO(str(SEGMENTATION_PATH))

print("YOLO model loaded successfully.")

print("All models are ready!")


# =====================================================
# Image Utilities
# =====================================================

def allowed_file(filename: str) -> bool:

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def decode_uploaded_image(file_storage):

    """
    Decode uploaded image and return RGB uint8 image.
    """

    raw = file_storage.read()

    if not raw:
        raise ValueError("The uploaded file is empty.")

    try:

        with Image.open(io.BytesIO(raw)) as image:

            image = image.convert("RGB")

            return np.asarray(image, dtype=np.uint8)

    except (UnidentifiedImageError, OSError):

        raise ValueError(
            "The uploaded file is not a valid image."
        )


# =====================================================
# Classification - ONNX Runtime
# =====================================================

def classify_image(rgb_image: np.ndarray):

    """
    Run classification using ONNX Runtime.
    """

    # Resize image
    resized = cv2.resize(
        rgb_image,
        IMAGE_SIZE,
        interpolation=cv2.INTER_LINEAR
    )

    # Normalize
    image = resized.astype(np.float32) 

    # Add batch dimension
    batch = np.expand_dims(image, axis=0)

    # Convert NHWC to NCHW if required
    if INPUT_LAYOUT == "NCHW":

        batch = np.transpose(
            batch,
            (0, 3, 1, 2)
        )

    # ONNX inference
    predictions = classifier.run(
        [OUTPUT_NAME],
        {
            INPUT_NAME: batch
        }
    )[0]

    probabilities = np.asarray(
        predictions,
        dtype=np.float64
    ).reshape(-1)

    if probabilities.size != len(CLASS_NAMES):

        raise RuntimeError(
            f"Classifier returned {probabilities.size} scores; "
            f"expected {len(CLASS_NAMES)}."
        )

    # Predicted class
    class_index = int(np.argmax(probabilities))

    predicted_class = CLASS_NAMES[class_index]

    confidence = float(probabilities[class_index])

    return predicted_class, confidence


# =====================================================
# Segmentation - YOLO
# =====================================================

def create_segmentation_overlay(
    rgb_image: np.ndarray,
    output_path: Path
):

    """
    Run YOLO segmentation and overlay all masks
    over the original MRI image.
    """

    height, width = rgb_image.shape[:2]

    predictions = segmenter.predict(
        source=rgb_image,
        conf=YOLO_CONFIDENCE,
        verbose=False,
        retina_masks=True
    )

    result = predictions[0]

    # Convert RGB to BGR
    original_bgr = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2BGR
    )

    output_bgr = original_bgr.copy()

    # Create union mask
    mask_union = np.zeros(
        (height, width),
        dtype=bool
    )

    if (
        result.masks is not None
        and result.masks.data is not None
    ):

        masks = result.masks.data.cpu().numpy()

        for mask in masks:

            if mask.shape != (height, width):

                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST
                )

            mask_union |= mask > 0.5

    # RGB cyan -> BGR cyan
    cyan_bgr = np.zeros_like(output_bgr)

    cyan_bgr[:] = (255, 255, 0)

    # Blend masks
    output_bgr[mask_union] = cv2.addWeighted(
        original_bgr[mask_union],
        1.0 - MASK_ALPHA,
        cyan_bgr[mask_union],
        MASK_ALPHA,
        0
    )

    # Save output
    if not cv2.imwrite(str(output_path), output_bgr):

        raise RuntimeError(
            "Could not save the segmentation result."
        )

    return int(mask_union.sum())


# =====================================================
# Routes
# =====================================================

@app.get("/")
def index():

    return render_template("index.html")


@app.post("/api/predict")
def predict():

    started = time.perf_counter()

    # Check uploaded image
    if "image" not in request.files:

        return jsonify({
            "error": "Please select an MRI image first."
        }), 400

    uploaded = request.files["image"]

    if not uploaded or uploaded.filename == "":

        return jsonify({
            "error": "Please select an MRI image first."
        }), 400

    if not allowed_file(uploaded.filename):

        return jsonify({
            "error": "Unsupported file type. Please upload PNG, JPG, JPEG, BMP, or WEBP."
        }), 400

    try:

        # Decode image
        rgb_image = decode_uploaded_image(uploaded)

        # =============================================
        # Classification
        # =============================================

        classification_started = time.perf_counter()

        predicted_class, confidence = classify_image(
            rgb_image
        )

        classification_ms = (
            time.perf_counter() - classification_started
        ) * 1000

        # =============================================
        # Initial Response
        # =============================================

        response = {

            "predicted_class": predicted_class,

            "confidence": confidence,

            "classification_time_ms": round(
                classification_ms, 1
            ),

            "segmentation_performed": False,

            "segmentation_time_ms": None,

            "segmentation_image_url": None,

            "mask_pixels": 0
        }

        # =============================================
        # Segmentation
        # =============================================

        if predicted_class != "notumor":

            segmentation_started = time.perf_counter()

            filename = f"{uuid.uuid4().hex}.png"

            output_path = RESULT_DIR / filename

            mask_pixels = create_segmentation_overlay(
                rgb_image,
                output_path
            )

            segmentation_ms = (
                time.perf_counter() - segmentation_started
            ) * 1000

            response.update({

                "segmentation_performed": True,

                "segmentation_time_ms": round(
                    segmentation_ms, 1
                ),

                "segmentation_image_url": url_for(
                    "static",
                    filename=f"results/{filename}"
                ),

                "mask_pixels": mask_pixels
            })

        # =============================================
        # Total Processing Time
        # =============================================

        response["total_time_ms"] = round(
            (time.perf_counter() - started) * 1000,
            1
        )

        return jsonify(response)

    except ValueError as exc:

        return jsonify({
            "error": str(exc)
        }), 400

    except Exception as exc:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": f"Prediction failed: {str(exc)}"
        }), 500


# =====================================================
# Error Handler
# =====================================================

@app.errorhandler(413)
def too_large(error):

    return jsonify({

        "error": (
            f"Image is too large. "
            f"Maximum upload size is {MAX_UPLOAD_MB} MB."
        )

    }), 413


# =====================================================
# Run Application
# =====================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=False
    )