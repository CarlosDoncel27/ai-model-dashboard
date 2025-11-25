# main.py
"""
FastAPI backend (single-file) para:
 - CNN (EuroSAT RGB: Forest / River / Residential)
 - LSTM (IMDB sentiment: POS/NEG)

Estructura esperada (junto a este main.py):
./models/
    best_cnn_model.h5
    cnn_labels.pkl
    sentiment_model.h5
    tokenizer.pkl  (opcional)
    cnn_history.json
    lstm_history.json
./static/
    cnn_training_plot.png
    cnn_confusion_matrix.png
    lstm_training_plot.png
    lstm_confusion_matrix.png

Arranque:
    uvicorn main:app --reload --port 8000
"""

import os
import json
import re
from io import BytesIO
from typing import Optional

import uvicorn
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# -----------------------
# CONFIG
# -----------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, "backend", "models")
STATIC_DIR = os.path.join(PROJECT_ROOT, "backend", "static")

UPLOADS_DIR = os.path.join(STATIC_DIR, "uploads")

# Ensure upload folder exists
os.makedirs(UPLOADS_DIR, exist_ok=True)

# Filenames (ajusta si los guardaste con otros nombres)
CNN_MODEL_FILE = os.path.join(MODELS_DIR, "best_cnn_model.h5")
CNN_LABELS_FILE = os.path.join(MODELS_DIR, "cnn_labels.pkl")
CNN_HISTORY_FILE = os.path.join(MODELS_DIR, "cnn_history.json")

LSTM_MODEL_FILE = os.path.join(MODELS_DIR, "sentiment_model.h5")
LSTM_TOKENIZER_FILE = os.path.join(MODELS_DIR, "tokenizer.pkl")  # optional (Keras tokenizer or custom dict)
LSTM_HISTORY_FILE = os.path.join(MODELS_DIR, "lstm_history.json")

# Static images paths
CNN_CONF_IMG = os.path.join(STATIC_DIR, "cnn_confusion_matrix.png")
CNN_TRAIN_PLOT = os.path.join(STATIC_DIR, "cnn_training_plot.png")
LSTM_CONF_IMG = os.path.join(STATIC_DIR, "lstm_confusion_matrix.png")
LSTM_TRAIN_PLOT = os.path.join(STATIC_DIR, "lstm_training_plot.png")

# Preprocessing constants (ajusta a lo que usaste en entrenamiento)
CNN_INPUT_SIZE = (64, 64)  # (width, height)
MAXLEN = 250

# -----------------------
# APP INIT
# -----------------------
app = FastAPI(title="API - EuroSAT (CNN) + IMDB (LSTM)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Cambia en producción
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static to serve plots/uploads
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# -----------------------
# SAFE LOAD HELPERS
# -----------------------
def load_h5_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return tf.keras.models.load_model(path)

def load_pickle(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

def load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# -----------------------
# LOAD MODELS / DATA
# -----------------------
cnn_model = None
cnn_labels = None
cnn_history = None

lstm_model = None
tokenizer_obj = None
imdb_word_index = None
lstm_history = None

# Load CNN
try:
    cnn_model = load_h5_model(CNN_MODEL_FILE)
    print("✔ CNN loaded:", CNN_MODEL_FILE)
except Exception as e:
    print("WARNING: CNN model not loaded:", e)

# Load CNN labels (pickle or json)
cnn_labels = load_pickle(CNN_LABELS_FILE)
if cnn_labels is None:
    # try json
    alt = os.path.join(MODELS_DIR, "cnn_labels.json")
    cnn_labels = load_json(alt)
if cnn_labels is None:
    print("WARNING: cnn labels not found.")

# Load CNN history
cnn_history = load_json(CNN_HISTORY_FILE)

# Load LSTM
try:
    lstm_model = load_h5_model(LSTM_MODEL_FILE)
    print("✔ LSTM loaded:", LSTM_MODEL_FILE)
except Exception as e:
    print("WARNING: LSTM model not loaded:", e)

# Load tokenizer (preferred). Could be a Keras Tokenizer object or a dict with 'word_index'
tokenizer_obj = load_pickle(LSTM_TOKENIZER_FILE)
if tokenizer_obj is None:
    # Fallback: try to load imdb word_index via keras
    try:
        imdb_word_index = tf.keras.datasets.imdb.get_word_index()
        print("✔ IMDB word_index loaded from keras.datasets.imdb")
    except Exception as e:
        imdb_word_index = None
        print("WARNING: imdb word_index not available:", e)
else:
    # If user saved a dict with 'word_index' inside pickle, handle generically
    if isinstance(tokenizer_obj, dict) and "word_index" in tokenizer_obj:
        imdb_word_index = tokenizer_obj["word_index"]
    else:
        imdb_word_index = None  # tokenizer_obj may be a full Keras Tokenizer (handled later)

# Load LSTM history
lstm_history = load_json(LSTM_HISTORY_FILE)

# -----------------------
# PREPROCESSING HELPERS
# -----------------------
def preprocess_image_bytes(image_bytes: bytes, target_size=tuple(CNN_INPUT_SIZE)):
    try:
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")
    # Resize expects (width, height)
    img = img.resize(target_size)
    arr = np.asarray(img).astype(np.float32) / 255.0
    # Ensure 3 channels
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] > 3:
        arr = arr[:, :, :3]
    arr = np.expand_dims(arr, axis=0)
    return arr

def encode_text_with_keras_tokenizer(text: str, tokenizer):
    # tokenizer is Keras Tokenizer
    seq = tokenizer.texts_to_sequences([text])
    return pad_sequences(seq, maxlen=MAXLEN, padding="post", truncating="post")

def encode_text_with_word_index(text: str, word_index_map: dict):
    text = re.sub(r"[^a-zA-Z0-9 ]", "", text.lower())
    words = text.split()
    encoded = [1]  # <START>
    for w in words:
        encoded.append(word_index_map.get(w, 2))  # 2 = <UNK>
    return pad_sequences([encoded], maxlen=MAXLEN, padding="post", truncating="post")

def try_encode_text(text: str):
    text_clean = re.sub(r"[^a-zA-Z0-9 ]", "", text.lower())
    # Prefer a full Keras tokenizer object if present
    if tokenizer_obj is not None and hasattr(tokenizer_obj, "texts_to_sequences"):
        return encode_text_with_keras_tokenizer(text_clean, tokenizer_obj)
    if imdb_word_index is not None:
        return encode_text_with_word_index(text_clean, imdb_word_index)
    # If tokenizer_obj is a dict with word_index:
    if isinstance(tokenizer_obj, dict) and "word_index" in tokenizer_obj:
        return encode_text_with_word_index(text_clean, tokenizer_obj["word_index"])
    raise HTTPException(status_code=500, detail="No tokenizer/word_index available on server for text preprocessing.")

# -----------------------
# ROUTES - PREDICTION
# -----------------------
@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    """
    Form-data upload in field 'file'. Returns top3 predictions.
    """
    if cnn_model is None:
        raise HTTPException(status_code=500, detail="CNN model not loaded on server.")
    content = await file.read()
    x = preprocess_image_bytes(content, target_size=CNN_INPUT_SIZE)
    preds = cnn_model.predict(x)[0]
    # If not normalized, apply softmax
    if not np.isclose(preds.sum(), 1.0):
        preds = tf.nn.softmax(preds).numpy()
    top_idx = np.argsort(preds)[::-1][:3]
    top3 = []
    for idx in top_idx:
        label = cnn_labels[idx] if (cnn_labels and idx < len(cnn_labels)) else str(idx)
        top3.append({"label": label, "prob": float(preds[idx])})
    top1_label = cnn_labels[int(np.argmax(preds))] if (cnn_labels and len(cnn_labels) > 0) else str(int(np.argmax(preds)))
    # Optionally save the uploaded image to static/uploads
    try:
        filename = f"uploads/{file.filename}"
        save_path = os.path.join(STATIC_DIR, filename)
        with open(save_path, "wb") as f:
            f.write(content)
        img_url = f"/static/{filename}"
    except Exception:
        img_url = None
    return {"top1": top1_label, "top3": top3, "image_url": img_url, "raw": preds.tolist()}

@app.post("/predict/text")
async def predict_text(text: str = Form(...)):
    """
    Form field 'text' (application/x-www-form-urlencoded). Returns prob & POS/NEG label.
    """
    if lstm_model is None:
        raise HTTPException(status_code=500, detail="LSTM model not loaded on server.")
    seq = try_encode_text(text)
    preds = lstm_model.predict(seq)
    # Expect binary sigmoid output shape (1,1)
    if isinstance(preds, np.ndarray) and preds.ndim == 2:
        prob = float(preds[0][0])
    else:
        prob = float(preds[0])
    label = "POSITIVO" if prob >= 0.5 else "NEGATIVO"
    return {"probabilidad": prob, "sentimiento": label}

# -----------------------
# ROUTES - METRICS / INFO
# -----------------------
@app.get("/metrics/cnn")
def get_cnn_metrics():
    if cnn_history is None:
        return JSONResponse({"warning": "cnn_history.json not found"}, status_code=200)
    result = {
        "history": cnn_history,
        "confusion_matrix_image": ("/static/" + os.path.basename(CNN_CONF_IMG)) if os.path.exists(CNN_CONF_IMG) else None,
        "training_plot_image": ("/static/" + os.path.basename(CNN_TRAIN_PLOT)) if os.path.exists(CNN_TRAIN_PLOT) else None,
        "classes": cnn_labels
    }
    return result

@app.get("/metrics/lstm")
def get_lstm_metrics():
    if lstm_history is None:
        return JSONResponse({"warning": "lstm_history.json not found"}, status_code=200)
    result = {
        "history": lstm_history,
        "confusion_matrix_image": ("/static/" + os.path.basename(LSTM_CONF_IMG)) if os.path.exists(LSTM_CONF_IMG) else None,
        "training_plot_image": ("/static/" + os.path.basename(LSTM_TRAIN_PLOT)) if os.path.exists(LSTM_TRAIN_PLOT) else None
    }
    return result

@app.get("/model-info")
def model_info():
    info = {
        "cnn": {
            "name": "EuroSAT RGB - CNN",
            "model_file": os.path.basename(CNN_MODEL_FILE) if os.path.exists(CNN_MODEL_FILE) else None,
            "classes": cnn_labels,
            "notes": [
                f"Input: RGB resized to {CNN_INPUT_SIZE}, normalized to [0,1].",
                "Output: softmax over 3 classes (Forest, River, Residential)."
            ]
        },
        "lstm": {
            "name": "IMDB Sentiment - LSTM",
            "model_file": os.path.basename(LSTM_MODEL_FILE) if os.path.exists(LSTM_MODEL_FILE) else None,
            "notes": [
                "Tokenization: IMDB word_index or saved tokenizer.",
                f"Sequences padded/truncated to maxlen={MAXLEN}.",
                "Output: sigmoid -> probability of positive sentiment."
            ]
        }
    }
    return info

# -----------------------
# ROUTE to download model files (optional)
# -----------------------
@app.get("/download/{model_name}")
def download_model(model_name: str):
    allowed = {
        "cnn": CNN_MODEL_FILE,
        "lstm": LSTM_MODEL_FILE,
        "cnn_history": CNN_HISTORY_FILE,
        "lstm_history": LSTM_HISTORY_FILE
    }
    path = allowed.get(model_name)
    if path is None or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(path, filename=os.path.basename(path))

# -----------------------
# RUN
# -----------------------
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
