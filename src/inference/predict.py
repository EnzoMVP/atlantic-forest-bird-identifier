import argparse
import json
import numpy as np
from tensorflow import keras
from src.features.spectrogram import HOP, SR, WIN, compute_windows

WINDOW_SECONDS = WIN * HOP / SR
DEFAULT_THRESHOLD = 0.3
WINDOW_THRESHOLD = 0.5

def load_model(model_path):
    return keras.models.load_model(model_path)

def load_classes(classes_path):
    with open(classes_path, encoding="utf-8") as f:
        return json.load(f)

def predict_windows(model, windows):
    x = windows[..., np.newaxis].astype(np.float32)
    return model.predict(x, verbose=0)

def build_timeline(labels, confidences, starts):
    timeline = []
    for label, conf, start in zip(labels, confidences, starts):
        end = start + WINDOW_SECONDS
        if timeline and timeline[-1]["label"] == label:
            segment = timeline[-1]
            segment["end"] = end
            segment["confidences"].append(conf)
        else:
            timeline.append({"start": start, "end": end, "label": label, "confidences": [conf]})
    for segment in timeline:
        segment["start"] = round(float(segment["start"]), 2)
        segment["end"] = round(float(segment["end"]), 2)
        segment["confidence"] = round(float(np.mean(segment.pop("confidences"))), 3)
    return timeline

def species_scores(probs, background):
    bird = probs.argmax(axis=1) != background
    if not bird.any():
        return None
    return probs[bird].mean(axis=0)[:background]

def aggregate(probs, starts, classes, threshold=DEFAULT_THRESHOLD, window_threshold=WINDOW_THRESHOLD):
    background = len(classes) - 1
    top = probs.argmax(axis=1)
    window_conf = probs.max(axis=1)
    labels = [classes[i]["scientific_name"] if conf >= window_threshold else "incerto"
              for i, conf in zip(top, window_conf)]
    timeline = build_timeline(labels, window_conf, starts)

    scores = species_scores(probs, background)
    if scores is None:
        return {"status": "nenhuma_ave", "species": None, "common_name": None,
                "confidence": None, "timeline": timeline}

    best = int(scores.argmax())
    confidence = float(scores[best])
    status = "ok" if confidence >= threshold else "incerto"
    return {
        "status": status,
        "species": classes[best]["scientific_name"] if status == "ok" else None,
        "common_name": classes[best]["common_name"] if status == "ok" else None,
        "confidence": round(confidence, 3),
        "timeline": timeline,
    }

def predict_audio(audio_path, model, classes, threshold=DEFAULT_THRESHOLD):
    result = compute_windows(audio_path)
    if result is None:
        return {"status": "audio_curto", "species": None, "common_name": None,
                "confidence": None, "timeline": []}
    windows, starts = result
    probs = predict_windows(model, windows)
    return aggregate(probs, starts, classes, threshold)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model", default="models/bird_cnn_v1.keras")
    parser.add_argument("--classes", default="models/classes.json")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    model = load_model(args.model)
    classes = load_classes(args.classes)
    output = predict_audio(args.audio, model, classes, args.threshold)
    print(json.dumps(output, ensure_ascii=False, indent=2))