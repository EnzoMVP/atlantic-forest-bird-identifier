import pandas as pd
import sqlite3
from pathlib import Path
import librosa
import numpy as np
import logging
from src.features.spectrogram import compute_windows

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

MAX_WIN = 20

ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = ROOT / "data" / "bronze" / "audio"
GOLD_DB = ROOT / "data" / "gold" / "gold.db"
SPECTROGRAMS_DIR = ROOT / "data" / "gold" / "spectrograms"

def select_windows(windows, start_seconds):
    energy = windows.mean(axis=(1, 2))
    order = np.argsort(energy)
    idx = list(order[-MAX_WIN:])
    is_background = [False] * len(idx)
    if len(windows) > MAX_WIN:
        idx.append(order[0])
        is_background.append(True)
    final_windows = windows[idx].astype(np.float16)
    final_starts = [start_seconds[i] for i in idx]
    return final_windows, final_starts, is_background


def get_audio_windows(audio_path):
    result = compute_windows(audio_path)
    if result is None:
        return None
    return select_windows(*result)

def get_rec(rec_id):
    mp3 = AUDIO_DIR / f"{rec_id}.mp3"
    if mp3.exists():
        return mp3
    return AUDIO_DIR / f"{rec_id}.wav"

def get_selected_ids():
    con = sqlite3.connect(GOLD_DB)
    ids_df = pd.read_sql('''SELECT
                            sr.id
                            FROM selected_recordings sr''', con)
    con.close()
    return ids_df["id"].tolist()

def get_windows_spectrograms(limit=None):
    ids = get_selected_ids()
    log_dict = {
        "n_processed": 0,
        "n_failed": 0,
        "n_exists": 0,
        "n_too_short": 0,
        "failed": []
    }
    for num, id_ in enumerate(ids[:limit], start=1):
        file = SPECTROGRAMS_DIR / f"{id_}.npz"
        if file.exists():
            log_dict["n_exists"] += 1
            continue
        rec_audio = get_rec(id_)
        try:
            result = get_audio_windows(rec_audio)
        except Exception as e:
            log_dict["n_failed"] += 1
            logging.error(f"id: {id_} erro: {type(e).__name__} msg: {e}")
            log_dict["failed"].append(id_)
            continue
        if result is None:
            log_dict["n_too_short"] += 1
            continue
        windows, starts, is_background = result
        temp = SPECTROGRAMS_DIR / f"{id_}.tmp.npz"
        np.savez(temp, windows=windows, starts=starts, is_background=is_background)
        temp.replace(file)
        log_dict["n_processed"] += 1
        if num % 100 == 0:
            logging.info(log_dict)
            logging.info(f"{num}/{len(ids)}")
    with open(SPECTROGRAMS_DIR / "failed.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(map(str, log_dict["failed"])))
    logging.info(f"Processamento concluído: {log_dict}")

def build_windows_table():
    df_rows = []
    for spec in SPECTROGRAMS_DIR.glob("*.npz"):
        if ".tmp" in spec.name:
            continue
        rec_id = int(spec.stem)
        with np.load(spec) as f:
            starts = f["starts"]
            is_background = f["is_background"]
        for i in range(len(starts)):
            df_rows.append([rec_id, i, starts[i], is_background[i]])
    df = pd.DataFrame(df_rows, columns=["recording_id", "window_idx", "start_s", "is_background"])
    con = sqlite3.connect(GOLD_DB)
    df.to_sql("windows", con, if_exists="replace", index=False)
    con.close()
    logging.info(f"Tabela windows criada em gold.db: Total: {len(df)}, bg: {df["is_background"].sum()}")

if __name__ == "__main__":
    SPECTROGRAMS_DIR.mkdir(parents=True, exist_ok=True)
    get_windows_spectrograms()
    build_windows_table()