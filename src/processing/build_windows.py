import pandas as pd
import sqlite3
from pathlib import Path
import librosa
import numpy as np
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = ROOT / "data" / "bronze" / "audio"
GOLD_DB = ROOT / "data" / "gold" / "gold.db"
SPECTROGRAMS_DIR = ROOT / "data" / "gold" / "spectrograms"

SR = 22050
N_FFT = 2048
HOP = 512
N_MELS = 128
FMIN = 500
FMAX = 11000
WIN = 130
STEP = 65
MAX_WIN = 20

def get_audio_windows(audio_path):
    y, sr = librosa.load(audio_path, sr=SR, mono=True)
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                        n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    S_db = librosa.power_to_db(S, ref=np.max)
    fundo_med = np.median(S_db, axis=1, keepdims=True)
    limpo_med = np.maximum(S_db - fundo_med, 0)
    rows, columns = S_db.shape
    windows = []
    start_seconds = []
    for start in range(0, columns-WIN+1, STEP):
        windows.append(limpo_med[:, start:start+WIN])
        start_seconds.append(start * HOP / SR)
    if not windows:
        return None
    energy = np.array([w.mean() for w in windows])
    ordered_energy = np.argsort(energy)
    selected_windows = ordered_energy[-MAX_WIN:]
    if len(windows) > MAX_WIN:
        other_window = ordered_energy[0]
    else:
        other_window = None
    if other_window is None:
        final_windows = np.stack([windows[i] for i in selected_windows]).astype(np.float16)
        final_starts = [start_seconds[i] for i in selected_windows]
        is_background = [False for n in range(len(selected_windows))]
        return final_windows, final_starts, is_background
    temp = [windows[i] for i in selected_windows] + [windows[other_window]]
    final_windows = np.stack(temp).astype(np.float16)
    final_starts = [start_seconds[i] for i in selected_windows] + [start_seconds[other_window]]
    is_background = [False for n in range(len(selected_windows))] + [True]
    return final_windows, final_starts, is_background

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