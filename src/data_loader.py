"""Load and clean a dataset (missing values, duplicates, whitespace)."""
import pandas as pd


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    print(f"[data_loader] Rows: {len(df)}")
    print(f"[data_loader] Missing values per column:\n{df.isna().sum()}")
    print(f"[data_loader] Duplicate rows: {df.duplicated(subset=['Question', 'Answer']).sum()}")

    df = df.dropna(subset=["Question", "Answer"]).copy()
    df["Question"] = df["Question"].astype(str).str.strip()
    df["Answer"] = df["Answer"].astype(str).str.strip()
    df = df[(df["Question"] != "") & (df["Answer"] != "")]
    df = df.drop_duplicates(subset=["Question", "Answer"]).reset_index(drop=True)
    print(f"[data_loader] After cleaning: {len(df)} rows")
    return df


def load_dataset(path: str) -> pd.DataFrame:
    return clean_dataframe(pd.read_csv(path))