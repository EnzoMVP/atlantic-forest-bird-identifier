import sqlite3
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
import logging
import json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

ROOT = Path(__file__).resolve().parents[2]
GOLD_DB = ROOT / "data" / "gold" / "gold.db"
SPECTROGRAM_DIR = ROOT / "data" / "gold" / "spectrograms"
SPECIES_YAML = ROOT / "configs" / "species.yaml"
MODEL_INPUTS_DIR = ROOT / "data" / "gold" / "model_inputs"

def save_classes():
    with open(SPECIES_YAML, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    classes = [
        {"scientific_name": s["scientific_name"], "common_name": s["common_name"]}
        for s in config["species"]
    ]
    classes.append({"scientific_name": "background", "common_name": "fundo"})
    with open(MODEL_INPUTS_DIR / "classes.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)
    logging.info(f"classes.json salvo com {len(classes)} classes")

def build_dataset():
    MODEL_INPUTS_DIR.mkdir(exist_ok=True, parents=True)
    map_ = {}
    with open(SPECIES_YAML, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    for i, item in enumerate(config["species"]):
        map_[item["scientific_name"]] = i
    map_["background"] = len(config["species"])
    con = sqlite3.connect(GOLD_DB)
    df = pd.read_sql("""SELECT
                        w.recording_id,
                        w.window_idx,
                        w.is_background,
                        sr.species,
                        spr.split
                        FROM windows w
                        LEFT JOIN selected_recordings sr
                        ON w.recording_id = sr.id
                        LEFT JOIN split_recordings spr
                        ON w.recording_id = spr.id""", con)
    con.close()
    df["label"] = np.where(df["is_background"], map_["background"], df["species"].map(map_))
    for split_part in ["train", "val", "test"]:
        X = []
        y = []
        split_df = df[df["split"] == split_part]
        for rec_id, group in split_df.groupby("recording_id"):
            with np.load(SPECTROGRAM_DIR / f"{rec_id}.npz") as dados:
                all_windows = dados["windows"]
                X.append(all_windows[np.array(group["window_idx"])])
                y.append(group["label"].to_numpy())
        X = np.concatenate(X)
        y = np.concatenate(y)
        X = X[..., np.newaxis]
        logging.info(f"split: {split_part}, X: {X.shape}, y: {y.shape}")
        np.savez_compressed(MODEL_INPUTS_DIR / f"{split_part}.npz", X=X, y=y, classes=list(map_.keys()))

if __name__ == "__main__":
    build_dataset()
    save_classes()