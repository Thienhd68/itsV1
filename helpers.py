import glob
from os.path import basename, splitext

import cv2
import numpy as np

import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

import tensorflow as tf
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras

from utils import detect_lp


def load_model(path):
    try:
        path = splitext(path)[0]
        json_path = f"{path}.json"
        weights_path = f"{path}.h5"

        with open(json_path, "r") as json_file:
            model_json = json_file.read()

        # ✅ Cách load model tương thích TensorFlow mới
        try:
            model = keras.models.model_from_json(model_json)
        except Exception:
            # Nếu vẫn lỗi, thử fallback custom_objects
            model = keras.models.model_from_json(
                model_json,
                custom_objects={"Model": keras.models.Model, "Functional": keras.models.Model}
            )

        model.load_weights(weights_path)
        print("✅ Model loaded successfully.")
        print("🔍 Detecting License Plate ... ")
        return model

    except Exception as e:
        print("❌ Error loading model:", e)
        return None


# ✅ Load model sẵn khi import
wpod_net_path = "./models/wpod-net.json"
wpod_net = load_model(wpod_net_path)


def preprocess_image(image_path, resize=False):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    if resize:
        img = cv2.resize(img, (224, 224))
    return img


def get_plate(image_path, Dmax=608, Dmin=608):
    vehicle = preprocess_image(image_path)
    ratio = float(max(vehicle.shape[:2])) / min(vehicle.shape[:2])
    side = int(ratio * Dmin)
    bound_dim = min(side, Dmax)
    _, LpImg, _, cor = detect_lp(wpod_net, vehicle, bound_dim, lp_threshold=0.5)
    return vehicle, LpImg, cor


def get_text_ocr(image_path: str) -> str:
    vehicle, LpImg, cor = get_plate(image_path)
    value = np.array(LpImg[0], dtype=np.float32)
    pred_img = Image.fromarray((value * 255).astype(np.uint8)).convert("RGB")
    pred_img.save("./images/newimage.jpg")

    # OCR bằng pytesseract
    custom_config = r"-l eng --oem 3 --psm 6"
    text = pytesseract.image_to_string(pred_img, config=custom_config)

    # Xử lý ký tự đặc biệt
    for ch in "!()@—*“>+-/,'|£#%$&^_~":
        text = text.re
