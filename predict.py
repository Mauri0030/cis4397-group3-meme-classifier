"""Inference for the Group 3 meme classifier."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_PATH = Path(__file__).with_name("meme_models.joblib")
MODES = ("Image + Text", "Text-only", "Image-only")
LABELS = {0: "Not Funny", 1: "Funny"}


@lru_cache(maxsize=1)
def load_bundle():
    import joblib

    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_encoder():
    from tensorflow.keras.applications import MobileNetV2

    return MobileNetV2(weights="imagenet", include_top=False, pooling="avg",
                       input_shape=(224, 224, 3))


def encode_image(image):
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    if isinstance(image, Image.Image):
        pixels = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32)
    else:
        with Image.open(image) as opened:
            pixels = np.asarray(opened.convert("RGB").resize((224, 224)), dtype=np.float32)
    return load_encoder().predict(preprocess_input(pixels[None, ...]), verbose=0)


def predict_multimodal(image, caption, model_name="Image + Text"):
    """Return Funny and Not Funny scores for a PIL image or an image path."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.preprocessing import normalize

    if image is None and model_name != "Text-only":
        raise ValueError("Supply a meme image.")
    caption = (caption or "").strip()
    if not caption and model_name != "Image-only":
        raise ValueError("Supply the text written on the meme.")
    if model_name not in MODES:
        raise ValueError(f"Unknown model: {model_name}")

    bundle = load_bundle()
    model = bundle["models"][model_name]
    if model_name != "Image-only":
        text_features = bundle["tfidf"].transform([caption])
    if model_name != "Text-only":
        scaled = bundle["scaler"].transform(encode_image(image))
        image_features = csr_matrix(normalize(scaled))
    if model_name == "Text-only":
        features = text_features
    elif model_name == "Image-only":
        features = image_features
    else:
        features = hstack([text_features, image_features * model["w"]]).tocsr()

    classifier = model["clf"]
    scores = classifier.predict_proba(features)[0]
    return {LABELS[int(label)]: float(score)
            for label, score in zip(classifier.classes_, scores)}

