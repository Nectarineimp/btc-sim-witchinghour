import argparse
import re
import sys
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")  # Headless backend for WSL/Linux
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm
from scipy.optimize import least_squares

QUARTER_END_MONTH = {1: 3, 2: 6, 3: 9, 4: 12}
QUANTILE_PROBS = np.array([0.05, 0.16, 0.50, 0.84, 0.95])
QUANTILE_TAGS = ["p05", "p16", "p50", "p84", "p95"]


class QuarterError(Exception):
    """Raised when the requested quarter is invalid or its data file is missing."""


def parse_quarter(quarter_str: str | None) -> Tuple[int, int]:
    if not quarter_str:
        raise QuarterError(
            "No quarter specified. Pass --quarter YYYY-Q (for example: --quarter 2027-1)."
        )
    match = re.fullmatch(r"(\d{4})-([1-4])", quarter_str.strip())
    if not match:
        raise QuarterError(
            f"Could not parse '--quarter {quarter_str}'. Expected YYYY-Q (e.g., 2027-1)."
        )
    return int(match.group(1)), int(match.group(2))


def black76_call(F: float, K: np.ndarray, T: float, r: float, sigma: np.ndarray) -> np.ndarray:
    """Vectorized Black-76 call price for options on futures/forwards (Deribit standard)."""
    sigma = np.clip(sigma, 1e-4, 5.0)
    sqrt_T = np.sqrt(max(T, 1e-6))
    d1 = (np.log(F / K) + 0.5 * (sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return np.exp(-r * T) * (F * norm.cdf(d1) - K * norm.cdf(d2))


def compute_breeden_litzenberger(
    df: pd.DataFrame, r: float, grid_points: int = 2000
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts the risk-neutral PDF (Q) and CDF from the Deribit option chain
    using Black-76 and an OI-weighted Gatheral SVI fit over total implied variance.
    """
    liquid = df[df["open_interest_btc"] > 0].copy()
    if liquid["strike"].nunique() < 5:
        liquid = df.copy()

    F = float(liquid["underlying_price"].iloc[0])
    T = float(liquid["days_to_expiration"].iloc[0]) / 365.25

    grouped = (
        liquid.groupby("strike")
        .agg(mark_iv=("mark_iv", "mean"), oi=("open_interest_btc", "sum"))
        .sort_index()
    )
    strikes = grouped.index.to_numpy(dtype=float)
    ivs = grouped["mark_iv"].to_numpy(dtype=float) / 100.0
    weights = np.sqrt(np.clip(grouped["oi"].to_numpy(dtype=float), 1.0, None))

    k_obs = np.log(strikes / F)
    w_obs = (ivs**2) * T

    def svi_w(params: np.ndarray, k_arr: np.ndarray) -> np.ndarray:
        a, b, rho, m, sigma = params
        return a + b * (rho * (k_arr - m) + np.sqrt((k_arr - m) ** 2 + sigma**2))

    w_atm = float(np.interp(0.0, k_obs, w_obs))
    p0 = np.array([w_atm * 0.5, 0.1, -0.2, 0.0, 0.2])
    bounds = ([-np.inf, 1e-6, -0.999, -2.0, 1e-4], [np.inf, 5.0, 0.999, 2.0, 5.0])

    res = least_squares(
        lambda p: weights * (svi_w(p, k_obs) - w_obs),
        p0,
        bounds=bounds,
    )

    strike_grid = np.linspace(strikes.min(), strikes.max(), grid_points)
    dK = strike_grid[1] - strike_grid[0]
    k_grid = np.log(strike_grid / F)

    w_grid = np.clip(svi_w(res.x, k_grid), 1e-6, None)
    smooth_ivs = np.clip(np.sqrt(w_grid / T), 0.05, 3.0)
    call_prices = black76_call(F, strike_grid, T, r, smooth_ivs)

    # Breeden-Litzenberger: f(K) = exp(r*T) * d^2C / dK^2
    q_pdf = np.exp(r * T) * np.gradient(np.gradient(call_prices, dK), dK)
    q_pdf = np.clip(q_pdf, 0.0, None)

    area = np.trapezoid(q_pdf, strike_grid)
    if area <= 0:
        raise RuntimeError("Derived Q-distribution has zero area; check input IV data.")

    q_pdf /= area
    q_cdf = np.cumsum(q_pdf) * dK
    q_cdf = np.clip(q_cdf / q_cdf[-1], 0.0, 1.0)

    return strike_grid, q_pdf, q_cdf


def load_whitelightning_pdf(
    wl_csv: Path,
    year: int,
    quarter: int,
    strike_grid: np.ndarray,
    band: str = "mid",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reconstructs a smooth physical PDF/CDF (P) from WhiteLightning's monthly_forecast.csv
    for the target quarter's final month using PCHIP interpolation in log-price/probit space.
    """
    if not wl_csv.exists():
        raise FileNotFoundError(f"WhiteLightning CSV not found: {wl_csv}")

    wl_df = pd.read_csv(wl_csv)
    target_month_str = f"{year}-{QUARTER_END_MONTH[quarter]:02d}"

    if "Month" not in wl_df.columns:
        raise ValueError(f"Expected 'Month' column in {wl_csv}. Found: {list(wl_df.columns)}")

    matched = wl_df[wl_df["Month"].astype(str).str.strip() == target_month_str]
    if matched.empty:
        available = list(wl_df["Month"].astype(str))
        raise QuarterError(
            f"Month '{target_month_str}' not found in {wl_csv}. "
            f"Available months: {available[0]} to {available[-1]}."
        )

    row = matched.iloc[0]
    low_q = np.array([float(row[f"Low_{tag}"]) for tag in QUANTILE_TAGS])
    high_q = np.array([float(row[f"High_{tag}"]) for tag in QUANTILE_TAGS])

    if band == "low":
        q_prices = low_q
    elif band == "high":
        q_prices = high_q
    else:
        q_prices = 0.5 * (low_q + high_q)

    z_vals = norm.ppf(QUANTILE_PROBS)
    pchip = PchipInterpolator(np.log(q_prices), z_vals, extrapolate=True)

    z_grid = pchip(np.log(strike_grid))
    p_cdf = norm.cdf(z_grid)
    p_pdf = np.gradient(p_cdf, strike_grid)
    p_pdf = np.clip(p_pdf, 0.0, None)

    area = np.trapezoid(p_pdf, strike_grid)
    if area <= 0:
        raise RuntimeError("Reconstructed WhiteLightning P-distribution has zero area.")

    p_pdf /= area
    p_cdf = np.cumsum(p_pdf) * (strike_grid[1] - strike_grid[0])
    p_cdf = np.clip(p_cdf / p_cdf[-1], 0.0, 1.0)

    return p_pdf, p_cdf


def dist_quantiles(grid: np.ndarray, pdf: np.ndarray, cdf: np.ndarray) -> dict[str, float]:
    """Computes mean and key percentiles from a numerical PDF/CDF."""
    mean_val = float(np.trapezoid(grid * pdf, grid))
    return {
        "mean": mean_val,
        "p05": float(np.interp(0.05, cdf, grid)),
        "p10": float(np.interp(0.10, cdf, grid)),
        "p25": float(np.interp(0.25, cdf, grid)),
        "p50": float(np.interp(0.50, cdf, grid)),
        "p75": float(np.interp(0.75, cdf, grid)),
        "p90": float(np.interp(0.90, cdf, grid)),
        "p95": float(np.interp(0.95, cdf, grid)),
    }


def calculate_max_pain(df: pd.DataFrame) -> float:
    """Finds the strike price that minimizes total option buyer payout at expiration."""
    strikes = np.sort(df["strike"].unique())
    calls = df[df["option_type"] == "call"]
    puts = df[df["option_type"] == "put"]

    best_strike = float(strikes[0])
    min_payout = float("inf")

    for test_price in strikes:
        call_payout = np.sum(np.maximum(test_price - calls["strike"], 0.0) * calls["open_interest_btc"])
        put_payout = np.sum(np.maximum(puts["strike"] - test_price, 0.0) * puts["open_interest_btc"])
        total_payout = call_payout + put_payout
        if total_payout < min_payout:
            min_payout = total_payout
            best_strike = float(test_price)

    return best_strike


def evaluate_oi_and_ev(
    df: pd.DataFrame,
    strike_grid: np.ndarray,
    eval_pdf: np.ndarray,
    eval_cdf: np.ndarray,
    r: float,
) -> pd.DataFrame:
    """
    Evaluates ITM probability, expected ITM Open Interest, and model Fair Value
    for every contract in the quarterly chain.
    """
    T = float(df["days_to_expiration"].iloc[0]) / 365.25
    discount = np.exp(-r * T)
    results = []

    for _, row in df.iterrows():
        K = float(row["strike"])
        opt_type = row["option_type"]
        mark_usd = float(row["mark_price_usd"]) if pd.notna(row["mark_price_usd"]) else 0.0
        oi_usd = float(row["open_interest_usd"]) if pd.notna(row["open_interest_usd"]) else 0.0

        cdf_at_k = float(np.interp(K, strike_grid, eval_cdf))
        if opt_type == "call":
            prob_itm = 1.0 - cdf_at_k
            payoff = np.maximum(strike_grid - K, 0.0)
        else:
            prob_itm = cdf_at_k
            payoff = np.maximum(K - strike_grid, 0.0)

        fair_value_usd = float(discount * np.trapezoid(payoff * eval_pdf, strike_grid))
        ev_edge_usd = fair_value_usd - mark_usd

        results.append(
            {
                "instrument": row["instrument"],
                "strike": K,
                "option_type": opt_type,
                "open_interest_btc": row["open_interest_btc"],
                "open_interest_usd": oi_usd,
                "mark_iv": row["mark_iv"],
                "mark_price_usd": round(mark_usd, 2),
                "model_fair_value_usd": round(fair_value_usd, 2),
                "ev_edge_usd": round(ev_edge_usd, 2),
                "prob_itm_pct": round(prob_itm * 100.0, 2),
                "expected_itm_oi_usd": round(oi_usd * prob_itm, 2),
            }
        )

    return pd.DataFrame(results)


def generate_witching_hour_chart(
    output_path: Path,
    year: int,
    quarter: int,
    exp_date: str,
    dte: float,
    forward: float,
    max_pain: float,
    strike_grid: np.ndarray,
    q_pdf: np.ndarray,
    q_stats: dict[str, float],
    strikes_df: pd.DataFrame,
    p_pdf: np.ndarray | None = None,
    p_stats: dict[str, float] | None = None,
    wl_band: str = "mid",
) -> None:
    """
    Generates a two-panel newsletter-ready PNG:
      Top: Deribit Risk-Neutral (Q) vs. WhiteLightning Physical (P) probability density
      Bottom: Call & Put Open Interest walls ($M) aligned by strike
    """
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
        }
    )

    fig, (ax_pdf, ax_oi) = plt.subplots(
        2, 1, figsize=(11, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.08}
    )
    fig.patch.set_facecolor("white")

    # Smart X-axis bounds focused on active probability mass
    x_min = min(q_stats["p05"], p_stats["p05"] if p_stats else q_stats["p05"]) * 0.78
    x_max = max(q_stats["p95"], p_stats["p95"] if p_stats else q_stats["p95"]) * 1.18
    x_min = max(x_min, strike_grid.min())
    x_max = min(x_max, strike_grid.max())

    # --- Top Panel: Probability Densities ---
    # Scale PDF to probability per $1,000 strike interval for intuitive reading
    q_scaled = q_pdf * 1000.0
    ax_pdf.plot(strike_grid, q_scaled, color="#1D4E89", lw=2.2, label=f"Deribit Implied (Q) — Median: \${q_stats['p50']:,.0f}")
    ax_pdf.fill_between(strike_grid, q_scaled, color="#1D4E89", alpha=0.14)

    if p_pdf is not None and p_stats is not None:
        p_scaled = p_pdf * 1000.0
        ax_pdf.plot(
            strike_grid,
            p_scaled,
            color="#D95F02",
            lw=2.2,
            label=f"WhiteLightning (P, {wl_band}) — Median: \${p_stats['p50']:,.0f}",
        )
        ax_pdf.fill_between(strike_grid, p_scaled, color="#D95F02", alpha=0.14)

    ax_pdf.axvline(forward, color="#333333", ls="--", lw=1.3, label=f"Forward Reference: ${forward:,.0f}")
    ax_pdf.axvline(max_pain, color="#7B2CBF", ls=":", lw=1.6, label=f"Max Pain: ${max_pain:,.0f}")

    ax_pdf.set_ylabel("Probability per $1k Bin", fontsize=10, fontweight="bold", color="#222222")
    ax_pdf.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=1))
    ax_pdf.grid(True, linestyle="--", alpha=0.35)
    ax_pdf.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)

    title_str = f"BTC Witching Hour: {year}-Q{quarter} Quarterly Expiry ({exp_date}, {dte:.1f} DTE)"
    if p_stats is not None:
        div = p_stats["p50"] - q_stats["p50"]
        subtitle_str = f"P vs. Q Median Divergence: {div:+,.0f} USD  |  Deribit P10–P90: \${q_stats['p10']/1e3:.1f}k–\${q_stats['p90']/1e3:.1f}k  |  WL P10–P90: \${p_stats['p10']/1e3:.1f}k–\${p_stats['p90']/1e3:.1f}k"
    else:
        subtitle_str = f"Deribit Implied P10–P90: \${q_stats['p10']/1e3:.1f}k–\${q_stats['p90']/1e3:.1f}k"

    ax_pdf.set_title(f"{title_str}\n{subtitle_str}", fontsize=11.5, fontweight="bold", pad=12, color="#111111")

    # --- Bottom Panel: Open Interest Walls ---
    visible_oi = strikes_df[(strikes_df["strike"] >= x_min) & (strikes_df["strike"] <= x_max)]
    calls_oi = visible_oi[visible_oi["option_type"] == "call"].groupby("strike")["open_interest_usd"].sum() / 1e6
    puts_oi = visible_oi[visible_oi["option_type"] == "put"].groupby("strike")["open_interest_usd"].sum() / 1e6

    all_strikes = np.sort(visible_oi["strike"].unique())
    bar_width = (np.median(np.diff(all_strikes)) * 0.38) if len(all_strikes) > 1 else 500.0

    ax_oi.bar(calls_oi.index + bar_width / 2, calls_oi.values, width=bar_width, color="#2A9D8F", alpha=0.85, label="Call OI ($M)")
    ax_oi.bar(puts_oi.index - bar_width / 2, puts_oi.values, width=bar_width, color="#E76F51", alpha=0.85, label="Put OI ($M)")
    ax_oi.axvline(forward, color="#333333", ls="--", lw=1.3)
    ax_oi.axvline(max_pain, color="#7B2CBF", ls=":", lw=1.6)

    ax_oi.set_ylabel("Open Interest ($M)", fontsize=10, fontweight="bold", color="#222222")
    ax_oi.set_xlabel("BTC Strike / Terminal Price (USD)", fontsize=10, fontweight="bold", color="#222222")
    ax_oi.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1e3:,.0f}k"))
    ax_oi.set_xlim(x_min, x_max)
    ax_oi.grid(True, linestyle="--", alpha=0.35)
    ax_oi.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze Deribit quarterly options (Q) vs. WhiteLightning (P) for btc-sim-witchinghour."
    )
    parser.add_argument("--quarter", type=str, default=None, help="Target quarter in YYYY-Q format (e.g., 2027-1).")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing Deribit CSVs.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Directory for analysis outputs.")
    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.0,
        help="Annualized risk-free rate (default: 0.0 for Deribit inverse options).",
    )
    parser.add_argument("--wl-csv", type=Path, default=None, help="Optional path to WhiteLightning monthly_forecast.csv.")
    parser.add_argument(
        "--wl-band",
        type=str,
        choices=["mid", "low", "high"],
        default="mid",
        help="Which WhiteLightning monthly band to use: mid (default), low, or high.",
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip generating the PNG chart.")
    args = parser.parse_args()

    try:
        year, quarter = parse_quarter(args.quarter)
        input_csv = args.data_dir / f"btc_options_{year}_Q{quarter}.csv"
        if not input_csv.exists():
            raise QuarterError(
                f"Options data file not found at '{input_csv}'. "
                f"Run fetch_deribit_btc_options.py --quarter {year}-{quarter} --output-dir {args.data_dir} first."
            )

        df = pd.read_csv(input_csv)
        forward = float(df["underlying_price"].iloc[0])
        exp_date = df["expiration_date"].iloc[0]
        dte = float(df["days_to_expiration"].iloc[0])

        strike_grid, q_pdf, q_cdf = compute_breeden_litzenberger(df, args.risk_free_rate)
        q_stats = dist_quantiles(strike_grid, q_pdf, q_cdf)
        max_pain = calculate_max_pain(df)

        dist_df = pd.DataFrame({"strike": strike_grid, "q_pdf": q_pdf, "q_cdf": q_cdf})

        if args.wl_csv:
            p_pdf, p_cdf = load_whitelightning_pdf(args.wl_csv, year, quarter, strike_grid, args.wl_band)
            p_stats = dist_quantiles(strike_grid, p_pdf, p_cdf)
            dist_df["p_pdf"] = p_pdf
            dist_df["p_cdf"] = p_cdf
            eval_pdf, eval_cdf, eval_label = p_pdf, p_cdf, f"WhiteLightning (P, {args.wl_band})"
        else:
            p_pdf, p_stats = None, None
            eval_pdf, eval_cdf, eval_label = q_pdf, q_cdf, "Deribit Implied (Q)"

        strikes_df = evaluate_oi_and_ev(df, strike_grid, eval_pdf, eval_cdf, args.risk_free_rate)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        strikes_out = args.output_dir / f"witching_hour_{year}_Q{quarter}_strikes.csv"
        dist_out = args.output_dir / f"witching_hour_{year}_Q{quarter}_dist.csv"
        strikes_df.to_csv(strikes_out, index=False)
        dist_df.to_csv(dist_out, index=False)

        chart_out = args.output_dir / f"witching_hour_{year}_Q{quarter}.png"
        if not args.no_plot:
            generate_witching_hour_chart(
                output_path=chart_out,
                year=year,
                quarter=quarter,
                exp_date=exp_date,
                dte=dte,
                forward=forward,
                max_pain=max_pain,
                strike_grid=strike_grid,
                q_pdf=q_pdf,
                q_stats=q_stats,
                strikes_df=strikes_df,
                p_pdf=p_pdf,
                p_stats=p_stats,
                wl_band=args.wl_band,
            )

        calls = strikes_df[strikes_df["option_type"] == "call"]
        puts = strikes_df[strikes_df["option_type"] == "put"]
        total_call_oi = calls["open_interest_usd"].sum()
        total_put_oi = puts["open_interest_usd"].sum()
        call_itm_oi = calls["expected_itm_oi_usd"].sum()
        put_itm_oi = puts["expected_itm_oi_usd"].sum()
        pcr = total_put_oi / total_call_oi if total_call_oi > 0 else 0.0

        print(f"\n=== WITCHING HOUR ANALYSIS: {year}-Q{quarter} (Expiry: {exp_date}, {dte:.1f} DTE) ===")
        print(f"Forward Reference: ${forward:,.2f} | Max Pain: ${max_pain:,.0f}")
        print(
            f"Deribit Q-Dist   -> Median: \${q_stats['p50']:,.0f} | Mean: \${q_stats['mean']:,.0f} "
            f"| P10–P90: \${q_stats['p10']:,.0f} – \${q_stats['p90']:,.0f}"
        )
        if p_stats:
            median_diff = p_stats["p50"] - q_stats["p50"]
            print(
                f"WhiteLightning P -> Median: \${p_stats['p50']:,.0f} | Mean: \${p_stats['mean']:,.0f} "
                f"| P10–P90: \${p_stats['p10']:,.0f} – \${p_stats['p90']:,.0f} ({args.wl_band} band)"
            )
            print(f"P vs Q Median Divergence: {median_diff:+,.0f} USD")

        print(f"\n--- OPEN INTEREST IMPACT (Evaluated under {eval_label}) ---")
        print(f"Total Call OI: ${total_call_oi/1e6:,.2f}M | Expected ITM: ${call_itm_oi/1e6:,.2f}M ({(call_itm_oi/total_call_oi*100) if total_call_oi else 0:.1f}%)")
        print(f"Total Put OI:  ${total_put_oi/1e6:,.2f}M | Expected ITM: ${put_itm_oi/1e6:,.2f}M ({(put_itm_oi/total_put_oi*100) if total_put_oi else 0:.1f}%)")
        print(f"Put/Call Notional Ratio: {pcr:.2f}")

        top_strikes = strikes_df.sort_values("open_interest_usd", ascending=False).head(5)
        print("\n--- TOP 5 STRIKES BY OPEN INTEREST ---")
        for _, r_row in top_strikes.iterrows():
            print(
                f"  {r_row['instrument']:<18} | OI: ${r_row['open_interest_usd']/1e6:6.2f}M "
                f"| ITM Prob: {r_row['prob_itm_pct']:5.1f}% | Mark: ${r_row['mark_price_usd']:,.0f} "
                f"| Fair: ${r_row['model_fair_value_usd']:,.0f} (Edge: {r_row['ev_edge_usd']:+,.0f})"
            )

        print(f"\nSaved strike breakdown to {strikes_out}")
        print(f"Saved distribution grid to {dist_out}")
        if not args.no_plot:
            print(f"Saved chart to {chart_out}")
        return 0

    except QuarterError as exc:
        print(f"\n[Notice] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[Error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
