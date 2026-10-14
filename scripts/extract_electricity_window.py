"""Extract the thesis period while preserving all original client columns/tokens."""
from pathlib import Path
import argparse
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def extract(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows, columns = 0, None
    with destination.open("w", encoding="utf-8", newline="") as stream:
        for chunk in pd.read_csv(source, sep=";", dtype=str, na_filter=False, chunksize=20_000):
            timestamps = pd.to_datetime(chunk.iloc[:, 0])
            keep = (timestamps >= "2013-01-01") & (timestamps < "2013-01-29")
            if keep.any():
                part = chunk.loc[keep]
                part.to_csv(stream, sep=";", index=False, header=rows == 0)
                rows += len(part)
                columns = list(part.columns)
    if rows != 28*96:
        raise ValueError(f"Unexpected extracted count: {rows}")
    details = {"source_filename": source.name, "rows": rows,
               "client_columns": len(columns)-1,
               "window_start": "2013-01-01", "window_end_exclusive": "2013-01-29",
               "original_tokens_preserved": True,
               "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}
    destination.with_suffix(".json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(json.dumps(details, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original LD2011_2014.txt")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/processed/electricity_jan2013.txt")
    args = parser.parse_args()
    extract(args.source, args.output)
