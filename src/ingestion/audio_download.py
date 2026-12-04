import time
from pathlib import Path
import pandas as pd
import sqlite3
import requests as rq
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

ROOT = Path(__file__).resolve().parents[2]
RECORDING_PATH = ROOT / "data" / "gold" / "gold.db"
AUDIO_DIR = ROOT/ "data" / "bronze" / "audio"

TENTATIVAS = 5
PAUSE = 0.2

def read_recordings():
    conn = sqlite3.connect(RECORDING_PATH)
    rec = pd.read_sql('''SELECT 
                            sr.id,
                            sr.file
                            FROM selected_recordings sr ''', conn)
    conn.close()
    return rec

def download_rec_audio(audio_id, audio_file):
    mp3 = AUDIO_DIR / f"{audio_id}.mp3"
    wav = AUDIO_DIR / f"{audio_id}.wav"
    if mp3.exists() or wav.exists():
        return "already_exists"
    wait = 1
    for tentativa in range(1, TENTATIVAS + 1):
        try:
            with rq.get(audio_file, stream=True, timeout=30) as response:
                scode = response.status_code
                ctype = response.headers.get("Content-Type")
                if 400 <= scode < 500:
                    logging.error(f"id: {audio_id}, erro status: {scode}")
                    return "failed"
                elif 500 <= scode:
                    logging.warning(f"{audio_id}: tentativa {tentativa}, status {scode}")
                    time.sleep(wait)
                    wait *= 2
                    continue
                if ctype == "audio/mpeg":
                    tipo = "mp3"
                elif ctype == "audio/wav" or ctype == "audio/x-wav":
                    tipo = "wav"
                else:
                    logging.error(f"id: {audio_id}, erro-tipo: {ctype}")
                    return "failed"
                temp = AUDIO_DIR / f"{audio_id}.{tipo}.part"
                with open(temp, "wb") as f:
                    for bloco in response.iter_content(chunk_size=1024 * 1024):
                        f.write(bloco)
            final = AUDIO_DIR / f"{audio_id}.{tipo}"
            temp.replace(final)
            return "downloaded"
        except (rq.Timeout, rq.ConnectionError, rq.exceptions.ChunkedEncodingError) as e:
            logging.warning(f"{audio_id}: tentativa {tentativa}, {type(e).__name__}")
            time.sleep(wait)
            wait *= 2
            continue
    logging.error(f"id: {audio_id}, erro: Tentativas esgotadas!")
    return "failed"

def download_all(df):
    log = {
        "downloaded": 0,
        "failed": 0,
        "already_exists": 0
    }
    failed_ids = []
    for cont, row in enumerate(df.itertuples(), start=1):
        result = download_rec_audio(row.id, row.file)
        log[result] += 1
        if result == "failed":
            failed_ids.append(row.id)
        if result != "already_exists":
            time.sleep(PAUSE)
        if cont % 100 == 0:
            logging.info(log)
            logging.info(f"{cont}/{len(df)}")

    with open(AUDIO_DIR / "failed.txt", "w", encoding='utf-8') as f:
        ids = "\n".join(map(str, failed_ids))
        f.write(ids)
    logging.info(log)
    logging.info("Download encerrado!")

if __name__ == "__main__":
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    df = read_recordings()
    download_all(df)