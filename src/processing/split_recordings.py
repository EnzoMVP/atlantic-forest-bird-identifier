import pandas as pd
import sqlite3
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

ROOT = Path(__file__).resolve().parents[2]
GOLD_DB = ROOT / "data" / "gold" / "gold.db"

def get_selected_df():
    con = sqlite3.connect(GOLD_DB)
    df = pd.read_sql('''
                SELECT
                sr.id,
                sr.species,
                sr.rec
                FROM selected_recordings sr''', con)
    con.close()
    return df

def sgkf_split(df):
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    X = df["id"]
    y = df["species"]
    groups = df["rec"]
    df["split"] = "train"
    for parte, (idx_resto, idx_parte) in enumerate(sgkf.split(X, y, groups)):
        if parte == 0:
            df.loc[idx_parte, "split"] = "test"
        if parte == 1:
            df.loc[idx_parte, "split"] = "val"
            break
    logging.info(f"Proporções do split: {df["split"].value_counts(normalize=True)}")
    return df[["id", "split"]]

def load_split(df):
    con = sqlite3.connect(GOLD_DB)
    df.to_sql("split_recordings", con, if_exists="replace", index=False)
    con.close()

if __name__ == "__main__":
    df = get_selected_df()
    split_df = sgkf_split(df)
    load_split(split_df)