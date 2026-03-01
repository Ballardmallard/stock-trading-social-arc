from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from pytrends.request import TrendReq
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


APP_TITLE = "Early Trend Arc Screener (CEAS)"
DISCLAIMER = (
    "For research only. Not investment advice. No guaranteed returns. "
    "You are solely responsible for trade decisions and risk management."
)

SOURCE_WEIGHTS = {
    "google_trends": 1.0,
    "reddit": 0.85,
    "google_news": 0.9,
    "hacker_news": 0.75,
    "wikimedia": 0.7,
}
REDDIT_SUBS = ["wallstreetbets", "stocks", "investing", "technology", "futurology", "popculturechat"]
COMPANY_STOPWORDS = {
    "inc",
    "corp",
    "corporation",
    "company",
    "co",
    "class",
    "holdings",
    "group",
    "plc",
    "ltd",
    "trust",
    "etf",
    "fund",
    "and",
}


@dataclass
class TrendItem:
    phrase: str
    source: str
    engagement: float


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9\\s]", " ", value.lower()).strip()


def _safe_scale(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    min_v, max_v = float(series.min()), float(series.max())
    if math.isclose(min_v, max_v):
        return pd.Series([50.0] * len(series), index=series.index)
    return ((series - min_v) / (max_v - min_v)) * 100.0


def _company_terms(name: str) -> List[str]:
    return [
        token
        for token in _normalize_text(name).split()
        if len(token) > 2 and token not in COMPANY_STOPWORDS
    ]


@st.cache_data(ttl=60 * 30)
def load_universe(include_etfs: bool) -> pd.DataFrame:
    df = pd.read_csv("data/universe.csv")
    if not include_etfs:
        df = df[df["asset_type"] == "equity"]
    return df.reset_index(drop=True)


@st.cache_data(ttl=60 * 20)
def fetch_google_trends(limit: int = 50) -> List[TrendItem]:
    items: List[TrendItem] = []
    try:
        pytrends = TrendReq(hl="en-US", tz=300)
        data = pytrends.trending_searches(pn="united_states")
        phrases = data[0].dropna().astype(str).head(limit).tolist()
        for rank, phrase in enumerate(phrases, start=1):
            engagement = max(1.0, (limit + 1 - rank) / limit)
            items.append(TrendItem(phrase=phrase, source="google_trends", engagement=engagement))
    except Exception:
        return []
    return items


@st.cache_data(ttl=60 * 10)
def fetch_reddit_trends(limit_per_sub: int = 30) -> List[TrendItem]:
    headers = {"User-Agent": "trend-arc-screener/0.1"}
    items: List[TrendItem] = []
    for sub in REDDIT_SUBS:
        url = f"https://www.reddit.com/r/{sub}/hot.json?limit={limit_per_sub}"
        try:
            response = requests.get(url, headers=headers, timeout=12)
            response.raise_for_status()
            payload = response.json()
            posts = payload.get("data", {}).get("children", [])
            for post in posts:
                node = post.get("data", {})
                title = str(node.get("title", "")).strip()
                if not title:
                    continue
                score = float(node.get("score", 0)) + float(node.get("num_comments", 0)) * 0.75
                engagement = max(1.0, score / 100.0)
                items.append(TrendItem(phrase=title, source="reddit", engagement=engagement))
        except Exception:
            continue
    return items


@st.cache_data(ttl=60 * 15)
def fetch_google_news_trends(limit: int = 80) -> List[TrendItem]:
    url = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"
    items: List[TrendItem] = []
    try:
        response = requests.get(url, timeout=12)
        response.raise_for_status()
        root = ET.fromstring(response.text)
        titles = []
        for item in root.findall(".//item/title"):
            if item.text:
                title = item.text.strip()
                title = re.sub(r"\s*-\s*[^-]+$", "", title)
                titles.append(title)
        for rank, phrase in enumerate(titles[:limit], start=1):
            engagement = max(1.0, (limit + 1 - rank) / limit)
            items.append(TrendItem(phrase=phrase, source="google_news", engagement=engagement))
    except Exception:
        return []
    return items


@st.cache_data(ttl=60 * 10)
def fetch_hacker_news_trends(limit: int = 60) -> List[TrendItem]:
    items: List[TrendItem] = []
    try:
        top_ids = requests.get("https://hacker-news.firebaseio.com/v0/topstories.json", timeout=10).json()
        for rank, story_id in enumerate(top_ids[:limit], start=1):
            story = requests.get(
                f"https://hacker-news.firebaseio.com/v0/item/{story_id}.json",
                timeout=10,
            ).json()
            title = str(story.get("title", "")).strip()
            if not title:
                continue
            hn_score = float(story.get("score", 0))
            descendants = float(story.get("descendants", 0))
            engagement = max(1.0, (hn_score + descendants * 1.2) / 50.0)
            engagement *= max(0.5, (limit + 1 - rank) / limit)
            items.append(TrendItem(phrase=title, source="hacker_news", engagement=engagement))
    except Exception:
        return []
    return items


@st.cache_data(ttl=60 * 60)
def fetch_wikimedia_trends(limit: int = 100) -> List[TrendItem]:
    items: List[TrendItem] = []
    day = datetime.utcnow().date() - timedelta(days=1)
    url = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/"
        f"en.wikipedia.org/all-access/{day.year}/{day.month:02d}/{day.day:02d}"
    )
    try:
        response = requests.get(url, timeout=12)
        response.raise_for_status()
        payload = response.json()
        articles = payload.get("items", [{}])[0].get("articles", [])
        for rank, article in enumerate(articles[:limit], start=1):
            title = str(article.get("article", "")).replace("_", " ").strip()
            if not title or title.lower() == "main page":
                continue
            views = float(article.get("views", 0))
            engagement = max(1.0, views / 250000.0) * max(0.5, (limit + 1 - rank) / limit)
            items.append(TrendItem(phrase=title, source="wikimedia", engagement=engagement))
    except Exception:
        return []
    return items


@st.cache_data(ttl=60 * 20)
def fetch_market_features(tickers: Iterable[str], period: str = "6mo") -> pd.DataFrame:
    tickers = list(tickers)
    if not tickers:
        return pd.DataFrame()

    raw = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    rows = []
    for ticker in tickers:
        try:
            frame = raw[ticker].copy()
        except Exception:
            continue
        if frame.empty or "Close" not in frame.columns or "Volume" not in frame.columns:
            continue
        close = frame["Close"].dropna()
        volume = frame["Volume"].dropna()
        if len(close) < 70 or len(volume) < 30:
            continue

        ret_20 = (close.iloc[-1] / close.iloc[-21]) - 1.0 if len(close) > 21 else 0.0
        ret_60 = (close.iloc[-1] / close.iloc[-61]) - 1.0 if len(close) > 61 else 0.0
        vol_ratio = volume.iloc[-1] / max(1.0, float(volume.tail(20).mean()))
        adv_20 = float((close * volume).tail(20).mean())
        price = float(close.iloc[-1])
        rows.append(
            {
                "ticker": ticker,
                "price": price,
                "ret_20d": ret_20,
                "ret_60d": ret_60,
                "volume_breakout": vol_ratio,
                "adv_20": adv_20,
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["momentum_raw"] = (result["ret_20d"] * 0.65) + (result["ret_60d"] * 0.35)
    result["momentum_score"] = _safe_scale(result["momentum_raw"])
    result["volume_score"] = _safe_scale(result["volume_breakout"])
    result["liquidity_score"] = _safe_scale(np.log1p(result["adv_20"]))
    return result


@st.cache_data(ttl=60 * 30)
def fetch_return_parameters(tickers: Iterable[str], period: str = "2y") -> pd.DataFrame:
    tickers = list(tickers)
    if not tickers:
        return pd.DataFrame()

    raw = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    rows = []
    for ticker in tickers:
        try:
            frame = raw[ticker].copy()
        except Exception:
            continue
        if frame.empty or "Close" not in frame.columns:
            continue
        close = frame["Close"].dropna()
        if len(close) < 120:
            continue
        log_ret = np.log(close / close.shift(1)).dropna()
        if len(log_ret) < 100:
            continue
        rows.append(
            {
                "ticker": ticker,
                "mu_annual": float(log_ret.mean() * 252.0),
                "sigma_annual": float(log_ret.std() * np.sqrt(252.0)),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(ttl=60 * 60)
def fetch_fundamental_features(tickers: Iterable[str]) -> pd.DataFrame:
    rows = []
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info
        except Exception:
            continue
        forward_pe = info.get("forwardPE")
        trailing_pe = info.get("trailingPE")
        pe = forward_pe if isinstance(forward_pe, (int, float)) and forward_pe > 0 else trailing_pe
        ps = info.get("priceToSalesTrailing12Months")
        ev_ebitda = info.get("enterpriseToEbitda")
        revenue_growth = info.get("revenueGrowth")
        earnings_growth = info.get("earningsGrowth")
        gross_margins = info.get("grossMargins")
        market_cap = info.get("marketCap")
        free_cashflow = info.get("freeCashflow")
        fcf_yield = np.nan
        if isinstance(free_cashflow, (int, float)) and isinstance(market_cap, (int, float)) and market_cap > 0:
            fcf_yield = float(free_cashflow) / float(market_cap)
        rows.append(
            {
                "ticker": ticker,
                "pe_ratio": float(pe) if isinstance(pe, (int, float)) and pe > 0 else np.nan,
                "ps_ratio": float(ps) if isinstance(ps, (int, float)) and ps > 0 else np.nan,
                "ev_ebitda": float(ev_ebitda) if isinstance(ev_ebitda, (int, float)) and ev_ebitda > 0 else np.nan,
                "revenue_growth": float(revenue_growth) if isinstance(revenue_growth, (int, float)) else np.nan,
                "earnings_growth": float(earnings_growth) if isinstance(earnings_growth, (int, float)) else np.nan,
                "gross_margins": float(gross_margins) if isinstance(gross_margins, (int, float)) else np.nan,
                "fcf_yield": float(fcf_yield) if not pd.isna(fcf_yield) else np.nan,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Lower valuation multiples are better; higher growth/quality metrics are better.
    for col in ["pe_ratio", "ps_ratio", "ev_ebitda"]:
        fill = df[col].median()
        df[col] = df[col].fillna(fill if not pd.isna(fill) else df[col].max())
    for col in ["revenue_growth", "earnings_growth", "gross_margins", "fcf_yield"]:
        fill = df[col].median()
        df[col] = df[col].fillna(fill if not pd.isna(fill) else 0.0)

    df["pe_value_score"] = 100.0 - _safe_scale(np.log1p(df["pe_ratio"]).astype(float))
    df["ps_value_score"] = 100.0 - _safe_scale(np.log1p(df["ps_ratio"]).astype(float))
    df["ev_ebitda_value_score"] = 100.0 - _safe_scale(np.log1p(df["ev_ebitda"]).astype(float))
    df["growth_score"] = _safe_scale(df["revenue_growth"] * 0.55 + df["earnings_growth"] * 0.45)
    df["quality_score"] = _safe_scale(df["gross_margins"] * 0.5 + df["fcf_yield"] * 0.5)
    df["undervaluation_score"] = (
        df["pe_value_score"] * 0.30
        + df["ps_value_score"] * 0.25
        + df["ev_ebitda_value_score"] * 0.15
        + df["growth_score"] * 0.20
        + df["quality_score"] * 0.10
    )
    return df


def _norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def compute_probabilities_and_ev(
    ranked: pd.DataFrame,
    return_params: pd.DataFrame,
    horizon_years: float,
    social_alpha_max: float,
) -> pd.DataFrame:
    if ranked.empty:
        return ranked
    params_map = return_params.set_index("ticker").to_dict(orient="index") if not return_params.empty else {}
    out = ranked.copy()
    out["mu_base"] = out["ticker"].map(lambda t: float(params_map.get(t, {}).get("mu_annual", 0.08)))
    out["sigma_annual"] = out["ticker"].map(lambda t: max(0.15, float(params_map.get(t, {}).get("sigma_annual", 0.35))))
    signal_z = (out["ceas_score"] - 50.0) / 50.0
    out["social_alpha"] = signal_z * social_alpha_max
    out["mu_adjusted"] = out["mu_base"] + out["social_alpha"]

    out["ev_multiple"] = np.exp(out["mu_adjusted"] * horizon_years)
    out["ev_return"] = out["ev_multiple"] - 1.0

    var = (out["sigma_annual"] ** 2) * horizon_years
    std = np.sqrt(np.maximum(var, 1e-9))
    mean_ln = (out["mu_adjusted"] - 0.5 * (out["sigma_annual"] ** 2)) * horizon_years

    def tail_prob(target_return: float, mu_ln: pd.Series, sigma_ln: pd.Series) -> pd.Series:
        z = (np.log(1.0 + target_return) - mu_ln) / sigma_ln
        return pd.Series([1.0 - _norm_cdf(float(v)) for v in z], index=mu_ln.index)

    out["prob_pos"] = tail_prob(0.0, mean_ln, std)
    out["prob_50"] = tail_prob(0.5, mean_ln, std)
    out["prob_100"] = tail_prob(1.0, mean_ln, std)
    out["prob_200"] = tail_prob(2.0, mean_ln, std)

    out["ev_score"] = (
        out["ev_multiple"] * 0.45
        + out["prob_pos"] * 0.20
        + out["prob_100"] * 0.20
        + out["prob_200"] * 0.15
    ) * 100.0
    out["positive_ev_flag"] = out["ev_multiple"] > 1.0
    return out


def simulate_terminal_returns(
    mu_adjusted: float,
    sigma_annual: float,
    horizon_years: float,
    simulations: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(simulations)
    ln_terminal = (mu_adjusted - 0.5 * sigma_annual**2) * horizon_years + sigma_annual * math.sqrt(
        horizon_years
    ) * z
    return np.exp(ln_terminal) - 1.0


@st.cache_data(ttl=60 * 10)
def fetch_option_expirations(ticker: str) -> List[str]:
    try:
        return list(yf.Ticker(ticker).options)
    except Exception:
        return []


@st.cache_data(ttl=60 * 10)
def fetch_option_calls(ticker: str, expiration: str) -> pd.DataFrame:
    try:
        chain = yf.Ticker(ticker).option_chain(expiration)
        calls = chain.calls.copy()
    except Exception:
        return pd.DataFrame()
    if calls.empty:
        return calls
    keep = ["contractSymbol", "strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility"]
    existing = [c for c in keep if c in calls.columns]
    out = calls[existing].copy()
    for col in ["bid", "ask", "lastPrice", "strike"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["mid"] = np.where(
        (out.get("bid", 0.0) > 0) & (out.get("ask", 0.0) > 0),
        (out["bid"] + out["ask"]) / 2.0,
        out.get("lastPrice", np.nan),
    )
    out = out.dropna(subset=["strike", "mid"]).sort_values("strike").reset_index(drop=True)
    return out


def _lognormal_price_params(s0: float, mu_annual: float, sigma_annual: float, horizon_years: float) -> tuple[float, float]:
    sigma = max(1e-9, float(sigma_annual))
    t = max(1e-9, float(horizon_years))
    m = math.log(max(1e-9, float(s0))) + (float(mu_annual) - 0.5 * sigma**2) * t
    v = sigma * math.sqrt(t)
    return m, v


def _expected_call_payoff_lognormal(s0: float, strike: float, mu_annual: float, sigma_annual: float, horizon_years: float) -> float:
    m, v = _lognormal_price_params(s0, mu_annual, sigma_annual, horizon_years)
    if strike <= 0:
        return max(0.0, s0)
    ln_k = math.log(strike)
    d1 = (m + v**2 - ln_k) / max(1e-9, v)
    d2 = (m - ln_k) / max(1e-9, v)
    return math.exp(m + 0.5 * v**2) * _norm_cdf(d1) - strike * _norm_cdf(d2)


def _prob_price_ge_strike(s0: float, strike: float, mu_annual: float, sigma_annual: float, horizon_years: float) -> float:
    m, v = _lognormal_price_params(s0, mu_annual, sigma_annual, horizon_years)
    z = (math.log(max(1e-9, strike)) - m) / max(1e-9, v)
    return 1.0 - _norm_cdf(z)


def evaluate_call_debit_spread(
    s0: float,
    long_strike: float,
    short_strike: float,
    net_debit: float,
    mu_annual: float,
    sigma_annual: float,
    horizon_years: float,
) -> Dict[str, float]:
    width = max(0.0, short_strike - long_strike)
    max_loss = max(0.0, net_debit)
    max_profit = max(0.0, width - net_debit)
    breakeven = long_strike + net_debit

    long_call_ev = _expected_call_payoff_lognormal(s0, long_strike, mu_annual, sigma_annual, horizon_years)
    short_call_ev = _expected_call_payoff_lognormal(s0, short_strike, mu_annual, sigma_annual, horizon_years)
    spread_ev_per_share = (long_call_ev - short_call_ev) - net_debit
    spread_ev_per_contract = spread_ev_per_share * 100.0

    prob_above_breakeven = _prob_price_ge_strike(s0, breakeven, mu_annual, sigma_annual, horizon_years)
    prob_max_profit = _prob_price_ge_strike(s0, short_strike, mu_annual, sigma_annual, horizon_years)

    return {
        "width": width,
        "max_loss": max_loss,
        "max_profit": max_profit,
        "breakeven": breakeven,
        "ev_per_share": spread_ev_per_share,
        "ev_per_contract": spread_ev_per_contract,
        "prob_above_breakeven": prob_above_breakeven,
        "prob_max_profit": prob_max_profit,
    }


@st.cache_data(ttl=60 * 30)
def fetch_spy_regime_context() -> Dict[str, float]:
    try:
        hist = yf.download(
            tickers=["SPY"],
            period="1y",
            interval="1d",
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=True,
        )["SPY"]
        close = hist["Close"].dropna()
        log_ret = np.log(close / close.shift(1)).dropna()
        ret_60 = float(close.iloc[-1] / close.iloc[-61] - 1.0) if len(close) > 61 else 0.0
        vol_20 = float(log_ret.tail(20).std() * np.sqrt(252.0)) if len(log_ret) > 20 else 0.2
        return {"ret_60": ret_60, "vol_20": vol_20}
    except Exception:
        return {"ret_60": 0.02, "vol_20": 0.20}


def infer_regime_probs(ret_60: float, vol_20: float) -> Dict[str, float]:
    # Simple transparent regime blend; can be replaced with HMM later.
    if ret_60 > 0.08 and vol_20 < 0.22:
        probs = {"bull": 0.55, "base": 0.35, "bear": 0.10}
    elif ret_60 < -0.06 or vol_20 > 0.32:
        probs = {"bull": 0.15, "base": 0.40, "bear": 0.45}
    else:
        probs = {"bull": 0.30, "base": 0.50, "bear": 0.20}
    total = sum(probs.values())
    return {k: v / total for k, v in probs.items()}


def blend_sigma(hist_sigma: float, atm_iv: float, iv_weight: float) -> float:
    if pd.isna(atm_iv) or atm_iv <= 0:
        return max(0.10, hist_sigma)
    iv_w = min(1.0, max(0.0, iv_weight))
    return max(0.10, hist_sigma * (1.0 - iv_w) + atm_iv * iv_w)


def build_spread_candidates(
    ranked: pd.DataFrame,
    target_days: int,
    move_min: float,
    move_max: float,
    debit_min_contract: float,
    debit_max_contract: float,
    risk_budget: float,
    tx_cost_per_contract: float,
    iv_weight: float,
    regime_probs: Dict[str, float],
    use_regime_scenarios: bool,
    uncertainty_lambda: float,
    max_tickers: int = 20,
) -> pd.DataFrame:
    if ranked.empty:
        return pd.DataFrame()
    rows = []
    for _, row in ranked.head(max_tickers).iterrows():
        ticker = str(row["ticker"])
        spot = float(row["price"]) if not pd.isna(row["price"]) else np.nan
        if pd.isna(spot) or spot <= 0:
            continue
        expiries = fetch_option_expirations(ticker)
        if not expiries:
            continue

        expiry_meta: List[Tuple[str, int]] = []
        for e in expiries:
            try:
                dte = (datetime.strptime(e, "%Y-%m-%d").date() - datetime.utcnow().date()).days
            except Exception:
                continue
            if dte > 45:
                expiry_meta.append((e, dte))
        if not expiry_meta:
            continue
        expiry_meta.sort(key=lambda x: abs(x[1] - target_days))
        selected_expiries = expiry_meta[:2]

        for expiry, dte in selected_expiries:
            calls = fetch_option_calls(ticker, expiry)
            if calls.empty:
                continue
            strikes = calls["strike"].astype(float).tolist()
            if not strikes:
                continue
            long_strike = min(strikes, key=lambda k: abs(k - spot))
            long_row = calls[calls["strike"] == long_strike]
            if long_row.empty:
                continue
            long_mid = float(long_row["mid"].iloc[0])
            iv_col = "impliedVolatility" if "impliedVolatility" in calls.columns else None
            atm_iv = float(long_row[iv_col].iloc[0]) if iv_col and not pd.isna(long_row[iv_col].iloc[0]) else np.nan

            short_rows = calls[(calls["strike"] >= long_strike + move_min) & (calls["strike"] <= long_strike + move_max)]
            if short_rows.empty:
                continue

            t_exp = max(1.0, float(dte)) / 365.0
            mu_base = float(row["mu_base"])
            mu_social = float(row["mu_adjusted"])
            sigma_blended = blend_sigma(float(row["sigma_annual"]), atm_iv, iv_weight)

            for _, srow in short_rows.iterrows():
                short_strike = float(srow["strike"])
                short_mid = float(srow["mid"])
                debit_per_share = max(0.01, long_mid - short_mid)
                debit_contract = debit_per_share * 100.0
                if debit_contract < debit_min_contract or debit_contract > debit_max_contract:
                    continue
                base_eval = evaluate_call_debit_spread(
                    s0=spot,
                    long_strike=long_strike,
                    short_strike=short_strike,
                    net_debit=debit_per_share,
                    mu_annual=mu_base,
                    sigma_annual=sigma_blended,
                    horizon_years=t_exp,
                )
                social_eval = evaluate_call_debit_spread(
                    s0=spot,
                    long_strike=long_strike,
                    short_strike=short_strike,
                    net_debit=debit_per_share,
                    mu_annual=mu_social,
                    sigma_annual=sigma_blended,
                    horizon_years=t_exp,
                )
                scenario_evs = []
                if use_regime_scenarios:
                    regime_shift = {"bull": 0.05, "base": 0.00, "bear": -0.08}
                    for name, p in regime_probs.items():
                        scen_eval = evaluate_call_debit_spread(
                            s0=spot,
                            long_strike=long_strike,
                            short_strike=short_strike,
                            net_debit=debit_per_share,
                            mu_annual=mu_social + regime_shift.get(name, 0.0),
                            sigma_annual=sigma_blended,
                            horizon_years=t_exp,
                        )
                        scenario_evs.append((name, p, scen_eval["ev_per_contract"] - tx_cost_per_contract))
                else:
                    scenario_evs.append(("base", 1.0, social_eval["ev_per_contract"] - tx_cost_per_contract))

                ev_after_cost = social_eval["ev_per_contract"] - tx_cost_per_contract
                weighted_ev = float(sum(p * ev for _, p, ev in scenario_evs))
                ev_var = float(sum(p * (ev - weighted_ev) ** 2 for _, p, ev in scenario_evs))
                ev_std = math.sqrt(max(0.0, ev_var))
                robust_ev = weighted_ev - uncertainty_lambda * ev_std
                max_loss_contract = social_eval["max_loss"] * 100.0 + tx_cost_per_contract
                n_spreads = int(risk_budget // max(1.0, max_loss_contract))
                rows.append(
                    {
                        "ticker": ticker,
                        "name": row["name"],
                        "spot": spot,
                        "expiry": expiry,
                        "dte": dte,
                        "long_strike": long_strike,
                        "short_strike": short_strike,
                        "width": short_strike - long_strike,
                        "debit_contract": debit_contract,
                        "max_loss_contract": max_loss_contract,
                        "max_profit_contract": social_eval["max_profit"] * 100.0 - tx_cost_per_contract,
                        "ev_no_social_contract": base_eval["ev_per_contract"] - tx_cost_per_contract,
                        "ev_social_contract": ev_after_cost,
                        "social_arc_ev_impact": (social_eval["ev_per_contract"] - base_eval["ev_per_contract"]),
                        "weighted_ev_contract": weighted_ev,
                        "ev_std_contract": ev_std,
                        "robust_ev_contract": robust_ev,
                        "ev_to_risk": robust_ev / max(1.0, max_loss_contract),
                        "prob_be": social_eval["prob_above_breakeven"],
                        "prob_max": social_eval["prob_max_profit"],
                        "contracts": n_spreads,
                        "position_robust_ev": n_spreads * robust_ev,
                        "sigma_used": sigma_blended,
                    }
                )

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out = out.sort_values(["robust_ev_contract", "ev_to_risk", "prob_be"], ascending=False).reset_index(drop=True)
    return out


def aggregate_trends(items: List[TrendItem]) -> pd.DataFrame:
    if not items:
        return pd.DataFrame(columns=["phrase", "source", "engagement", "norm_phrase"])
    rows = []
    for item in items:
        rows.append(
            {
                "phrase": item.phrase.strip(),
                "source": item.source,
                "engagement": float(item.engagement),
                "norm_phrase": _normalize_text(item.phrase),
            }
        )
    df = pd.DataFrame(rows)
    df = df[df["norm_phrase"].str.len() > 2].copy()
    return df.reset_index(drop=True)


def score_universe(
    universe: pd.DataFrame,
    trends: pd.DataFrame,
    market: pd.DataFrame,
    fundamentals: pd.DataFrame,
    analyzer: SentimentIntensityAnalyzer,
    min_adv_usd: float,
    weights: Dict[str, float],
) -> pd.DataFrame:
    records = []
    market_map = market.set_index("ticker").to_dict(orient="index") if not market.empty else {}
    fundamentals_map = fundamentals.set_index("ticker").to_dict(orient="index") if not fundamentals.empty else {}
    for _, row in universe.iterrows():
        ticker = row["ticker"]
        ticker_lower = str(ticker).lower()
        company_terms = _company_terms(str(row["name"]))
        keywords = [k.strip().lower() for k in str(row["keywords"]).split(",") if k.strip()]
        if not keywords:
            continue

        matched = []
        for _, t in trends.iterrows():
            phrase = str(t["norm_phrase"])
            phrase_tokens = set(phrase.split())
            hits = [kw for kw in keywords if kw in phrase]
            if ticker_lower in phrase_tokens:
                hits.append(f"ticker:{ticker_lower}")
            name_hits = [f"name:{term}" for term in company_terms if term in phrase_tokens]
            hits.extend(name_hits[:2])
            if not hits:
                continue
            source_weight = SOURCE_WEIGHTS.get(str(t["source"]), 0.6)
            hit_strength = len(set(hits)) / max(1.0, len(keywords))
            score = float(t["engagement"]) * source_weight * (0.5 + hit_strength)
            sentiment = analyzer.polarity_scores(str(t["phrase"]))["compound"]
            matched.append(
                {
                    "phrase": str(t["phrase"]),
                    "source": str(t["source"]),
                    "score": score,
                    "hits": ",".join(hits[:4]),
                    "sentiment": sentiment,
                }
            )

        trend_raw = sum(m["score"] for m in matched)
        sentiment_avg = np.mean([m["sentiment"] for m in matched]) if matched else 0.0
        source_count = len(set(m["source"] for m in matched)) if matched else 0
        breadth_raw = float(source_count)

        m = market_map.get(ticker, {})
        f = fundamentals_map.get(ticker, {})
        adv = float(m.get("adv_20", 0.0))
        momentum = float(m.get("momentum_score", 50.0))
        volume = float(m.get("volume_score", 50.0))
        liquidity = float(m.get("liquidity_score", 0.0))
        undervaluation = float(f.get("undervaluation_score", 50.0))
        liquidity_gate = 1.0 if adv >= min_adv_usd else 0.65

        records.append(
            {
                "ticker": ticker,
                "name": row["name"],
                "asset_type": row["asset_type"],
                "matched_count": len(matched),
                "matched_examples": " | ".join(f"{m['phrase']} ({m['source']})" for m in matched[:3]),
                "match_keywords": " | ".join(f"{m['hits']}" for m in matched[:3]),
                "trend_raw": trend_raw,
                "sentiment_raw": sentiment_avg,
                "breadth_raw": breadth_raw,
                "momentum_score": momentum,
                "volume_score": volume,
                "liquidity_score": liquidity,
                "undervaluation_score": undervaluation,
                "adv_20": adv,
                "price": float(m.get("price", np.nan)),
                "ret_20d": float(m.get("ret_20d", np.nan)),
                "ret_60d": float(m.get("ret_60d", np.nan)),
                "liquidity_gate": liquidity_gate,
                "pe_ratio": float(f.get("pe_ratio", np.nan)),
                "ps_ratio": float(f.get("ps_ratio", np.nan)),
                "ev_ebitda": float(f.get("ev_ebitda", np.nan)),
                "revenue_growth": float(f.get("revenue_growth", np.nan)),
                "earnings_growth": float(f.get("earnings_growth", np.nan)),
            }
        )

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["trend_score"] = _safe_scale(df["trend_raw"])
    df["sentiment_score"] = _safe_scale(df["sentiment_raw"])
    df["breadth_score"] = _safe_scale(df["breadth_raw"])
    df["ceas_score"] = (
        df["trend_score"] * weights["trend"]
        + df["sentiment_score"] * weights["sentiment"]
        + df["breadth_score"] * weights["breadth"]
        + df["momentum_score"] * weights["momentum"]
        + df["liquidity_score"] * weights["liquidity"]
        + df["undervaluation_score"] * weights["undervaluation"]
    ) * df["liquidity_gate"]
    return df.sort_values("ceas_score", ascending=False).reset_index(drop=True)


def format_pct(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value * 100:.2f}%"


def run_app() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.2rem; padding-bottom: 1.2rem;}
        .hero {background: linear-gradient(120deg, #0b1f3a 0%, #153e75 45%, #1d6fa5 100%);
               border-radius: 14px; padding: 18px 22px; color: white; margin-bottom: 12px;}
        .hero h1 {margin: 0; font-size: 1.8rem;}
        .hero p {margin: 4px 0 0 0; opacity: 0.95;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="hero">
            <h1>Early Trend Arc Options Lab</h1>
            <p>Social-arc signal discovery, probability densities, and robust EV call-debit spread screening.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(DISCLAIMER)

    with st.sidebar:
        st.header("Model Controls")
        include_etfs = st.checkbox("Include ETFs", value=True)
        top_n = st.slider("Top ideas", min_value=5, max_value=25, value=12)
        min_adv_millions = st.slider("Min average dollar volume (USD, millions)", 1, 100, 10)
        min_adv_usd = float(min_adv_millions) * 1_000_000.0
        use_liquidity_gate = st.checkbox("Apply liquidity penalty gate", value=False)

        st.subheader("CEAS Weights")
        w_trend = st.slider("Trend match", 0.0, 1.0, 0.55, 0.05)
        w_sent = st.slider("Sentiment shift", 0.0, 1.0, 0.20, 0.05)
        w_breadth = st.slider("Cross-source breadth", 0.0, 1.0, 0.20, 0.05)
        w_momentum = st.slider("Price momentum", 0.0, 1.0, 0.05, 0.05)
        w_liq = st.slider("Liquidity quality", 0.0, 1.0, 0.00, 0.05)
        w_undervalue = st.slider("Undervaluation (2Y setup)", 0.0, 1.0, 0.30, 0.05)
        st.subheader("Probability / EV")
        horizon_years = st.slider("Forecast horizon (years)", 1.0, 3.0, 2.0, 0.25)
        social_alpha_max = st.slider("Max social alpha adjustment", 0.00, 0.40, 0.12, 0.01)
        simulations = st.slider("Density simulations", 1000, 20000, 6000, 500)
        only_positive_ev = st.checkbox("Show only positive EV ideas", value=True)
        st.subheader("Spread Screener")
        target_days = st.slider("Target DTE (days)", 180, 730, 500, 10)
        move_min = st.slider("Short leg min move ($ above ATM)", 5, 30, 10, 1)
        move_max = st.slider("Short leg max move ($ above ATM)", 10, 60, 40, 1)
        debit_min_contract = st.slider("Debit min ($ per spread)", 5, 100, 10, 1)
        debit_max_contract = st.slider("Debit max ($ per spread)", 10, 200, 50, 1)
        risk_budget = st.number_input("Risk budget for sizing ($)", min_value=100.0, value=2000.0, step=100.0)
        tx_cost_per_contract = st.number_input("Round-trip transaction cost / spread ($)", min_value=0.0, value=4.0, step=0.5)
        scan_tickers = st.slider("Spread scan depth (top tickers)", 5, 35, 20, 1)
        st.subheader("Rigor Controls")
        iv_weight = st.slider("Implied vol blend weight", 0.0, 1.0, 0.50, 0.05)
        use_regime_scenarios = st.checkbox("Use regime scenarios", value=True)
        uncertainty_lambda = st.slider("Uncertainty penalty (robust EV)", 0.0, 2.0, 0.75, 0.05)

        total = w_trend + w_sent + w_breadth + w_momentum + w_liq + w_undervalue
        if total <= 0:
            st.error("At least one weight must be greater than 0.")
            st.stop()
        weights = {
            "trend": w_trend / total,
            "sentiment": w_sent / total,
            "breadth": w_breadth / total,
            "momentum": w_momentum / total,
            "liquidity": w_liq / total,
            "undervaluation": w_undervalue / total,
        }
        st.caption("Weights are auto-normalized.")

    universe = load_universe(include_etfs=include_etfs)
    analyzer = SentimentIntensityAnalyzer()

    google_items = fetch_google_trends()
    reddit_items = fetch_reddit_trends()
    news_items = fetch_google_news_trends()
    hn_items = fetch_hacker_news_trends()
    wiki_items = fetch_wikimedia_trends()
    trends_df = aggregate_trends(google_items + reddit_items + news_items + hn_items + wiki_items)
    market_df = fetch_market_features(universe["ticker"].tolist())
    return_params_df = fetch_return_parameters(universe["ticker"].tolist())
    fundamentals_df = fetch_fundamental_features(universe["ticker"].tolist())

    if trends_df.empty:
        st.error("No trend data fetched. Check your internet connection and try rerun.")
        st.stop()

    ranked = score_universe(
        universe=universe,
        trends=trends_df,
        market=market_df,
        fundamentals=fundamentals_df,
        analyzer=analyzer,
        min_adv_usd=(min_adv_usd if use_liquidity_gate else 0.0),
        weights=weights,
    )
    if ranked.empty:
        st.error("No ranked ideas produced. Try lowering liquidity floor or include ETFs.")
        st.stop()
    ranked = compute_probabilities_and_ev(
        ranked=ranked,
        return_params=return_params_df,
        horizon_years=horizon_years,
        social_alpha_max=social_alpha_max,
    )
    if only_positive_ev:
        ranked = ranked[ranked["positive_ev_flag"]].copy()
    if ranked.empty:
        st.error("No positive-EV ideas with current assumptions. Lower filters or adjust EV controls.")
        st.stop()
    ranked = ranked.sort_values(["ev_score", "ceas_score"], ascending=False).reset_index(drop=True)
    regime_ctx = fetch_spy_regime_context()
    regime_probs = infer_regime_probs(regime_ctx["ret_60"], regime_ctx["vol_20"])
    spread_candidates = build_spread_candidates(
        ranked=ranked,
        target_days=target_days,
        move_min=float(move_min),
        move_max=float(move_max),
        debit_min_contract=float(debit_min_contract),
        debit_max_contract=float(debit_max_contract),
        risk_budget=float(risk_budget),
        tx_cost_per_contract=float(tx_cost_per_contract),
        iv_weight=float(iv_weight),
        regime_probs=regime_probs,
        use_regime_scenarios=use_regime_scenarios,
        uncertainty_lambda=float(uncertainty_lambda),
        max_tickers=int(scan_tickers),
    )

    top = ranked.head(top_n).copy()
    top_10_social_value = ranked.head(10).copy()
    view_cols = [
        "ticker",
        "name",
        "asset_type",
        "ceas_score",
        "trend_score",
        "sentiment_score",
        "breadth_score",
        "momentum_score",
        "volume_score",
        "liquidity_score",
        "undervaluation_score",
        "ev_multiple",
        "ev_return",
        "prob_pos",
        "prob_100",
        "prob_200",
        "price",
        "ret_20d",
        "ret_60d",
        "matched_count",
    ]
    top_spread = spread_candidates.head(1)
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Ideas Scored", f"{len(ranked)}")
    h2.metric("Spread Candidates", f"{len(spread_candidates)}")
    h3.metric("Bull/Base/Bear", f"{regime_probs['bull']:.0%}/{regime_probs['base']:.0%}/{regime_probs['bear']:.0%}")
    h4.metric("Best Robust EV", f"${float(top_spread['robust_ev_contract'].iloc[0]):.2f}" if not top_spread.empty else "n/a")

    tab_overview, tab_spreads, tab_detail, tab_research = st.tabs(
        ["Signal Overview", "Spread Screener", "Ticker Drilldown", "Research Feed"]
    )

    with tab_overview:
        st.subheader("Top 10 Social Arc + Undervaluation Ideas")
        st.caption("Probability-ranked candidates; model outputs are not guarantees.")
        st.dataframe(
            top_10_social_value[
                [
                    "ticker",
                    "name",
                    "asset_type",
                    "ceas_score",
                    "trend_score",
                    "sentiment_score",
                    "breadth_score",
                    "undervaluation_score",
                    "ev_multiple",
                    "prob_pos",
                    "prob_100",
                    "prob_200",
                    "price",
                ]
            ].rename(
                columns={
                    "ceas_score": "Composite",
                    "trend_score": "Trend",
                    "sentiment_score": "Sentiment",
                    "breadth_score": "Breadth",
                    "undervaluation_score": "Undervaluation",
                    "ev_multiple": "EV Multiple",
                    "prob_pos": "P(>0%)",
                    "prob_100": "P(2x)",
                    "prob_200": "P(3x)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.subheader("Ranked Ideas")
        st.dataframe(
            top[view_cols].rename(
                columns={
                    "ceas_score": "CEAS",
                    "trend_score": "Trend",
                    "sentiment_score": "Sentiment",
                    "breadth_score": "Breadth",
                    "momentum_score": "Momentum",
                    "volume_score": "Volume",
                    "liquidity_score": "Liquidity",
                    "undervaluation_score": "Undervaluation",
                    "ev_multiple": "EV Multiple",
                    "ev_return": "EV Return",
                    "prob_pos": "P(>0%)",
                    "prob_100": "P(2x)",
                    "prob_200": "P(3x)",
                    "ret_20d": "20D Return",
                    "ret_60d": "60D Return",
                    "matched_count": "Signal Hits",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab_spreads:
        st.subheader("Best Call Debit Spread Candidates")
        st.caption(
            "Rules: ATM long leg, short leg +$10..+$40, debit $10..$50 per spread, target near 500 DTE by default."
        )
        if spread_candidates.empty:
            st.warning("No spreads matched current constraints. Loosen debit or move filters.")
        else:
            show_cols = [
                "ticker",
                "name",
                "expiry",
                "dte",
                "long_strike",
                "short_strike",
                "debit_contract",
                "max_loss_contract",
                "max_profit_contract",
                "ev_no_social_contract",
                "ev_social_contract",
                "social_arc_ev_impact",
                "weighted_ev_contract",
                "ev_std_contract",
                "robust_ev_contract",
                "ev_to_risk",
                "prob_be",
                "prob_max",
                "contracts",
                "position_robust_ev",
            ]
            st.dataframe(
                spread_candidates[show_cols].head(50).rename(
                    columns={
                        "debit_contract": "Debit ($)",
                        "max_loss_contract": "Max Loss ($)",
                        "max_profit_contract": "Max Profit ($)",
                        "ev_no_social_contract": "EV No Social ($)",
                        "ev_social_contract": "EV Social ($)",
                        "social_arc_ev_impact": "Social EV Impact ($)",
                        "weighted_ev_contract": "Scenario EV ($)",
                        "ev_std_contract": "EV Std ($)",
                        "robust_ev_contract": "Robust EV ($)",
                        "ev_to_risk": "EV/Risk",
                        "prob_be": "P(Breakeven)",
                        "prob_max": "P(Max Profit)",
                        "contracts": "# Spreads",
                        "position_robust_ev": "Position Robust EV ($)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
            spread_pick = st.selectbox(
                "Inspect spread density",
                spread_candidates.head(20).index.tolist(),
                format_func=lambda i: (
                    f"{spread_candidates.loc[i, 'ticker']} "
                    f"{spread_candidates.loc[i, 'expiry']} "
                    f"{spread_candidates.loc[i, 'long_strike']:.0f}/{spread_candidates.loc[i, 'short_strike']:.0f}"
                ),
            )
            row = spread_candidates.loc[spread_pick]
            t = float(row["dte"]) / 365.0
            ticker_row = ranked[ranked["ticker"] == row["ticker"]].iloc[0]
            st_returns = simulate_terminal_returns(
                mu_adjusted=float(ticker_row["mu_adjusted"]),
                sigma_annual=float(row["sigma_used"]),
                horizon_years=t,
                simulations=int(simulations),
                seed=abs(hash(f"{row['ticker']}-{row['expiry']}-{simulations}")) % (2**32),
            )
            s0 = float(row["spot"])
            terminal_spot = s0 * (1.0 + st_returns)
            per_share_payoff = (
                np.maximum(terminal_spot - float(row["long_strike"]), 0.0)
                - np.maximum(terminal_spot - float(row["short_strike"]), 0.0)
                - float(row["debit_contract"]) / 100.0
            )
            payoff_contract = per_share_payoff * 100.0 - float(tx_cost_per_contract)
            bins = np.linspace(np.percentile(payoff_contract, 1), np.percentile(payoff_contract, 99), 70)
            hist, edges = np.histogram(payoff_contract, bins=bins, density=True)
            payoff_density = pd.DataFrame({"payoff_mid": (edges[:-1] + edges[1:]) / 2.0, "density": hist})
            st.write("Spread payoff probability density (after transaction cost):")
            st.line_chart(payoff_density.set_index("payoff_mid"))

    with tab_detail:
        st.subheader("Ticker Drilldown")
        selected = st.selectbox("Select ticker for explanation", top["ticker"].tolist(), index=0)
        detail = ranked[ranked["ticker"] == selected].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("CEAS", f"{detail['ceas_score']:.1f}")
        c2.metric("EV Multiple", f"{detail['ev_multiple']:.2f}x")
        c3.metric("P(2x)", f"{detail['prob_100']*100:.1f}%")
        c4.metric("P(3x)", f"{detail['prob_200']*100:.1f}%")
        st.write(f"**Name:** {detail['name']} | **Type:** {detail['asset_type'].upper()} | **Price:** ${detail['price']:.2f}")
        st.write(
            f"**Valuation:** PE {detail['pe_ratio']:.2f} | P/S {detail['ps_ratio']:.2f} | EV/EBITDA {detail['ev_ebitda']:.2f}"
        )
        st.write(
            f"**Growth:** Revenue {format_pct(detail['revenue_growth'])} | Earnings {format_pct(detail['earnings_growth'])}"
        )
        returns = simulate_terminal_returns(
            mu_adjusted=float(detail["mu_adjusted"]),
            sigma_annual=float(detail["sigma_annual"]),
            horizon_years=float(horizon_years),
            simulations=int(simulations),
            seed=abs(hash(f"{detail['ticker']}-{horizon_years}-{simulations}")) % (2**32),
        )
        bins = np.linspace(np.percentile(returns, 1), np.percentile(returns, 99), 50)
        hist, edges = np.histogram(returns, bins=bins, density=True)
        density_df = pd.DataFrame({"return_mid": (edges[:-1] + edges[1:]) / 2.0, "density": hist})
        st.write("Terminal return probability density:")
        st.line_chart(density_df.set_index("return_mid"))

    with tab_research:
        source_breakdown = (
            trends_df.groupby("source", as_index=False)
            .agg(signals=("phrase", "count"), total_engagement=("engagement", "sum"))
            .sort_values("total_engagement", ascending=False)
        )
        st.write("Source coverage in this run:")
        st.dataframe(source_breakdown, use_container_width=True, hide_index=True)
        st.write("Raw trend phrases driving the model right now:")
        st.dataframe(
            trends_df.sort_values(["source", "engagement"], ascending=[True, False]).head(120),
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("Execution Notes"):
            st.write("- Trend-to-ticker mapping is a proxy model, not full proprietary social API coverage yet.")
            st.write("- Robust EV applies scenario weighting, transaction costs, and uncertainty penalty.")
            st.write("- Spread screener honors ATM long leg, short leg distance, debit window, and DTE target.")


if __name__ == "__main__":
    run_app()
