import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import pandas as pd

DERIBIT_API_BASE = "https://www.deribit.com/api/v2/public"
QUARTER_END_MONTH = {1: 3, 2: 6, 3: 9, 4: 12}


class QuarterError(Exception):
    """Raised when the requested quarter is invalid, missing, or unavailable."""


def parse_quarter(quarter_str: str | None) -> Tuple[int, int]:
    """Validates and parses a YYYY-Q string (e.g., '2027-1') into (year, quarter)."""
    if not quarter_str:
        raise QuarterError(
            "No quarter was specified. Please pass the --quarter parameter "
            "using the format YYYY-Q (for example: --quarter 2027-1)."
        )

    match = re.fullmatch(r"(\d{4})-([1-4])", quarter_str.strip())
    if not match:
        raise QuarterError(
            f"Could not parse '--quarter {quarter_str}'. "
            "Expected format is YYYY-Q where YYYY is a 4-digit year and Q is 1, 2, 3, or 4 "
            "(for example: --quarter 2027-1)."
        )

    return int(match.group(1)), int(match.group(2))


def fetch_json(url: str) -> list[dict]:
    """Performs a GET request against Deribit's public REST API."""
    req = urllib.request.Request(url, headers={"User-Agent": "btc-sim-witchinghour/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach Deribit API ({url}): {exc}") from exc

    if "result" not in payload:
        raise RuntimeError(f"Unexpected Deribit API response format: {payload}")

    return payload["result"]


def fetch_quarterly_btc_options(year: int, quarter: int, output_dir: Path) -> Path:
    """
    Fetches live BTC options from Deribit for the quarterly expiry matching (year, quarter)
    and saves the cleaned chain to output/btc_options_{year}_Q{quarter}.csv.
    """
    now_utc = datetime.now(timezone.utc)
    target_month = QUARTER_END_MONTH[quarter]

    # Quick check for quarters clearly in the past
    if (year < now_utc.year) or (year == now_utc.year and target_month < now_utc.month):
        raise QuarterError(
            f"Quarter {year}-Q{quarter} is in the past. "
            "Deribit's live endpoint only provides active, unexpired option contracts."
        )

    print(f"Fetching active BTC option instruments from Deribit for {year}-Q{quarter}...")
    instruments_url = f"{DERIBIT_API_BASE}/get_instruments?currency=BTC&kind=option&expired=false"
    instruments = fetch_json(instruments_url)

    # Identify all active expiry dates and filter for the target quarter's final month
    available_expiries = set()
    quarter_instruments = []

    for inst in instruments:
        exp_dt = datetime.fromtimestamp(inst["expiration_timestamp"] / 1000.0, tz=timezone.utc)
        available_expiries.add(exp_dt.date())
        if exp_dt.year == year and exp_dt.month == target_month:
            quarter_instruments.append((inst, exp_dt))

    if not quarter_instruments:
        if available_expiries:
            min_exp = min(available_expiries)
            max_exp = max(available_expiries)
            if datetime(year, target_month, 1, tzinfo=timezone.utc).date() > max_exp:
                raise QuarterError(
                    f"No Deribit options found for {year}-Q{quarter}. "
                    f"That date is too far in the future — the furthest listed expiry is currently {max_exp}."
                )
            if datetime(year, target_month, 28, tzinfo=timezone.utc).date() < min_exp:
                raise QuarterError(
                    f"No Deribit options found for {year}-Q{quarter}. "
                    f"That quarterly expiry has already passed (earliest active expiry is {min_exp})."
                )
        raise QuarterError(
            f"No active Deribit BTC option contracts were found for {year}-Q{quarter}."
        )

    # Deribit quarterly options expire on the last Friday of the quarter's final month.
    # Picking the latest expiry date in that month isolates the quarterly ("witching hour") contract.
    target_expiry_dt = max(exp_dt for _, exp_dt in quarter_instruments)
    target_instruments = [
        inst for inst, exp_dt in quarter_instruments if exp_dt.date() == target_expiry_dt.date()
    ]

    print(
        f"Found {len(target_instruments)} contracts for quarterly expiry "
        f"{target_expiry_dt.strftime('%Y-%m-%d %H:%M UTC')}."
    )
    print("Fetching bulk market snapshot (IV, mark prices, open interest)...")

    summary_url = f"{DERIBIT_API_BASE}/get_book_summary_by_currency?currency=BTC&kind=option"
    summaries = fetch_json(summary_url)
    summary_by_name = {item["instrument_name"]: item for item in summaries}

    days_to_exp = (target_expiry_dt - now_utc).total_seconds() / 86400.0
    snapshot_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    records = []
    for inst in target_instruments:
        name = inst["instrument_name"]
        book = summary_by_name.get(name)
        if not book:
            continue

        underlying_price = book.get("underlying_price")
        mark_price_btc = book.get("mark_price")
        oi_btc = book.get("open_interest") or 0.0

        records.append(
            {
                "instrument": name,
                "expiration_date": target_expiry_dt.strftime("%Y-%m-%d"),
                "days_to_expiration": round(days_to_exp, 4),
                "strike": inst["strike"],
                "option_type": inst["option_type"],
                "underlying_price": underlying_price,
                "mark_price_btc": mark_price_btc,
                "mark_price_usd": (
                    mark_price_btc * underlying_price
                    if mark_price_btc is not None and underlying_price is not None
                    else None
                ),
                "bid_price_btc": book.get("bid_price"),
                "ask_price_btc": book.get("ask_price"),
                "mark_iv": book.get("mark_iv"),
                "open_interest_btc": oi_btc,
                "open_interest_usd": (
                    oi_btc * underlying_price if underlying_price is not None else None
                ),
                "volume_24h_btc": book.get("volume") or 0.0,
                "snapshot_utc": snapshot_iso,
            }
        )

    df = pd.DataFrame(records)
    df = df.dropna(subset=["mark_iv"])
    df = df[df["mark_iv"] > 0].sort_values(["strike", "option_type"]).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"btc_options_{year}_Q{quarter}.csv"
    df.to_csv(output_path, index=False)

    print(f"Saved {len(df)} active contracts to {output_path}")
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch Deribit BTC quarterly options chain data for btc-sim-witchinghour."
    )
    parser.add_argument(
        "--quarter",
        type=str,
        default=None,
        help="Target quarter in YYYY-Q format (e.g., 2027-1).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory where the CSV snapshot will be saved (default: output/).",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        year, quarter = parse_quarter(args.quarter)
        fetch_quarterly_btc_options(year, quarter, args.output_dir)
        return 0
    except QuarterError as exc:
        print(f"\n[Notice] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[Error] An unexpected error occurred: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
    