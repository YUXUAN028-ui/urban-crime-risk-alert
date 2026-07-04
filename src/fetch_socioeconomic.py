import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from config import CHICAGO_SOCIOECONOMIC_API, RAW_SOCIOECONOMIC_CSV, ensure_dirs


def fetch_socioeconomic(output: Path) -> pd.DataFrame:
    params = {"$limit": 200}
    url = f"{CHICAGO_SOCIOECONOMIC_API}?{urlencode(params)}"
    with urlopen(url, timeout=60) as response:
        records = json.loads(response.read().decode("utf-8"))
    df = pd.DataFrame(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Chicago community-area socioeconomic indicators.")
    parser.add_argument("--output", type=Path, default=RAW_SOCIOECONOMIC_CSV)
    args = parser.parse_args()

    ensure_dirs()
    df = fetch_socioeconomic(args.output)
    print(f"Saved {len(df):,} rows to {args.output}")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
