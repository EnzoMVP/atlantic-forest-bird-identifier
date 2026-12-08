import argparse
import logging
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from src.features.spectrogram import compute_windows
from src.inference.predict import load_model, predict_windows

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

ROOT = Path(__file__).resolve().parents[2]
GOLD_DB = ROOT / "data" / "gold" / "gold.db"
AUDIO_DIR = ROOT / "data" / "bronze" / "audio"
PREDICTIONS_DIR = ROOT / "data" / "gold" / "predictions"

def get_split_recordings(split):
    con = sqlite3.connect(GOLD_DB)
    df = pd.read_sql("""SELECT 
                        sr.id, 
                        sr.species
                        FROM selected_recordings sr
                        JOIN split_recordings spr 
                        ON sr.id = spr.id
                        WHERE spr.split = ?
                        ORDER BY sr.id""", con, params=(split,))
    con.close()
    return df

def get_audio_path(rec_id):
    mp3 = AUDIO_DIR / f"{rec_id}.mp3"
    if mp3.exists():
        return mp3
    return AUDIO_DIR / f"{rec_id}.wav"

def predict_split(split, model_path):
    recordings = get_split_recordings(split)
    model = load_model(model_path)

    all_probs, all_rec_ids, all_starts = [], [], []
    status = []
    for num, row in enumerate(recordings.itertuples(), start=1):
        try:
            result = compute_windows(get_audio_path(row.id))
        except Exception as e:
            logging.error(f"{row.id}: {type(e).__name__}: {e}")
            status.append("failed")
            continue
        if result is None:
            status.append("too_short")
            continue

        windows, starts = result
        probs = predict_windows(model, windows)
        all_probs.append(probs.astype(np.float32))
        all_rec_ids.append(np.full(len(probs), row.id))
        all_starts.append(starts)
        status.append("ok")

        if num % 50 == 0:
            logging.info(f"{num}/{len(recordings)}")

    recordings["status"] = status
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out = PREDICTIONS_DIR / f"{split}.npz"
    np.savez_compressed(
        out,
        probs=np.concatenate(all_probs),
        rec_ids=np.concatenate(all_rec_ids),
        starts=np.concatenate(all_starts),
        recording_ids=recordings["id"].to_numpy(),
        recording_species=recordings["species"].to_numpy(dtype=str),
        recording_status=recordings["status"].to_numpy(dtype=str),
    )
    logging.info(f"{split}: {recordings['status'].value_counts().to_dict()} : {out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--model", default="models/bird_cnn_v1.keras")
    args = parser.parse_args()
    predict_split(args.split, args.model)