import pandas as pd
import requests
from datetime import datetime, timedelta
from pathlib import Path


def fetch_smard_data(filter_id: int, region: str = "DE", resolution: str = "quarterhour") -> pd.DataFrame:
    """
    Fetches data from the SMARD chart_data JSON endpoints.

    Example filter IDs (not exhaustive):
    - 4169: Market price Germany/Luxembourg (day-ahead)
    - 410:  Total consumption / grid load (Netzlast)
    - 1223: Generation (e.g., lignite in SMARD taxonomy)
    """
    # API uses unix timestamps in milliseconds (kept for future use)
    end_date = int(datetime.now().timestamp() * 1000)
    start_date = int((datetime.now() - timedelta(days=7)).timestamp() * 1000)
    _ = (start_date, end_date)

    # 1) Fetch available timestamps (index)
    url = f"https://www.smard.de/app/chart_data/{filter_id}/{region}/index_{resolution}.json"
    response = requests.get(url, timeout=30).json()
    latest_timestamp = response["timestamps"][-1]

    # 2) Fetch the latest data block
    data_url = (
        f"https://www.smard.de/app/chart_data/{filter_id}/{region}/"
        f"{filter_id}_{region}_{resolution}_{latest_timestamp}.json"
    )
    data_res = requests.get(data_url, timeout=30).json()

    df = pd.DataFrame(data_res["series"], columns=["timestamp", "value"])
    # SMARD timestamps are epoch milliseconds; interpret as UTC then convert to Germany time
    df["timestamp"] = (
        pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        .dt.tz_convert("Europe/Berlin")
        .dt.tz_localize(None)
    )
    return df.set_index("timestamp")


def fetch_smard_data_range(
    filter_id: int,
    *,
    region: str = "DE",
    resolution: str = "month",
    start: str = "2016-01-01",
    end: str = "2025-12-31",
    drop_nulls: bool = True,
) -> pd.DataFrame:
    """
    Fetches ALL SMARD blocks for (filter_id, region, resolution), then filters to [start, end].

    Notes:
    - SMARD serves data in blocks. The index endpoint returns a list of block timestamps.
    - We download each block and concatenate, then de-duplicate by timestamp.
    """
    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)

    index_url = f"https://www.smard.de/app/chart_data/{filter_id}/{region}/index_{resolution}.json"
    with requests.Session() as s:
        index = s.get(index_url, timeout=30).json()
        timestamps = index.get("timestamps", [])
        if not timestamps:
            raise RuntimeError(f"No timestamps returned for {filter_id=} {region=} {resolution=}")

        frames: list[pd.DataFrame] = []
        for ts in timestamps:
            data_url = (
                f"https://www.smard.de/app/chart_data/{filter_id}/{region}/"
                f"{filter_id}_{region}_{resolution}_{ts}.json"
            )
            data = s.get(data_url, timeout=30).json()
            series = data.get("series", [])
            if not series:
                continue

            df = pd.DataFrame(series, columns=["timestamp", "value"])
            df["timestamp"] = (
                pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                .dt.tz_convert("Europe/Berlin")
                .dt.tz_localize(None)
            )
            frames.append(df.set_index("timestamp"))

    if not frames:
        raise RuntimeError(f"No series data returned for {filter_id=} {region=} {resolution=}")

    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out.loc[(out.index >= start_ts) & (out.index <= end_ts)]
    # SMARD sometimes returns nulls for early periods at a given resolution.
    if drop_nulls:
        out = out.dropna(subset=["value"])
    return out


def extract_de_at_lu_monthly_prices_from_xlsx(xlsx_path: str | Path) -> pd.DataFrame:
    """
    Extracts DE/AT/LU monthly day-ahead prices from a SMARD-exported .xlsx file.

    The SMARD export contains some metadata rows; the actual header row starts at row 10
    in the provided files (0-based header=9).

    Output index: datetime (month start), column: price (float)
    """
    xlsx_path = Path(xlsx_path)
    df = pd.read_excel(xlsx_path, header=9)

    start_col_candidates = [c for c in df.columns if isinstance(c, str) and c.strip() == "Start date"]
    if not start_col_candidates:
        raise RuntimeError(f'Could not find "Start date" column in {xlsx_path.name}')
    start_col = start_col_candidates[0]

    de_at_lu_candidates = [
        c for c in df.columns if isinstance(c, str) and c.strip().startswith("DE/AT/LU")
    ]
    if not de_at_lu_candidates:
        raise RuntimeError(f'Could not find "DE/AT/LU" column in {xlsx_path.name}')
    price_col = de_at_lu_candidates[0]

    out = df[[start_col, price_col]].rename(columns={start_col: "month", price_col: "price"})
    out["month"] = pd.to_datetime(out["month"], errors="coerce")
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out = out.dropna(subset=["month"])

    # Normalize to month-start timestamps
    out["month"] = out["month"].dt.to_period("M").dt.to_timestamp(how="start")
    out = out.set_index("month").sort_index()
    return out


if __name__ == "__main__":
    # Build a continuous monthly price series for 2016-01 through 2025-12.
    #
    # - 2016-01 .. 2018-09: from your SMARD-exported Excel files (Region: DE-AT-LU)
    # - 2018-10 .. 2025-12: from SMARD API monthly series (Filter: 4169, Region: DE-LU / DE)
    start = "2016-01-01"
    end = "2025-12-31"

    # 1) Load DE-AT-LU prices from Excel exports
    xlsx_a = Path("Day-ahead_prices_201601010000_201801011930_Month.xlsx")
    xlsx_b = Path("Day-ahead_prices_201801010000_201809302030_Month.xlsx")

    excel_parts: list[pd.DataFrame] = []
    if xlsx_a.exists():
        excel_parts.append(extract_de_at_lu_monthly_prices_from_xlsx(xlsx_a))
    if xlsx_b.exists():
        excel_parts.append(extract_de_at_lu_monthly_prices_from_xlsx(xlsx_b))
    if not excel_parts:
        raise RuntimeError("No Excel inputs found. Put the two day-ahead .xlsx files next to this script.")

    excel_price = pd.concat(excel_parts).sort_index()
    excel_price = excel_price[~excel_price.index.duplicated(keep="last")]
    excel_price = excel_price.loc["2016-01-01":"2018-09-30"]

    # 2) Fetch monthly prices from SMARD for later period
    # 4169 = Market price Germany/Luxembourg (day-ahead)
    smard_price = fetch_smard_data_range(
        4169,
        region="DE",
        resolution="month",
        start="2018-10-01",
        end=end,
        drop_nulls=True,
    ).rename(columns={"value": "price"})

    # 3) Combine (prefer SMARD when available), then format index as YYYY-MM
    combined = excel_price.copy()
    combined["price"] = combined["price"].astype(float)
    smard_price["price"] = smard_price["price"].astype(float)

    combined = combined.reindex(combined.index.union(smard_price.index)).sort_index()
    combined["price"] = combined["price"].combine_first(smard_price["price"])

    combined = combined.loc[pd.to_datetime(start) : pd.to_datetime(end)]
    combined.index = combined.index.to_period("M").astype(str)

    output_path = "price_monthly_2016_2025_combined.csv"
    combined.to_csv(output_path, index=True)
    print(f"Saved CSV: {output_path}")
    print(combined.head())
