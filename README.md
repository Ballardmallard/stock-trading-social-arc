# Early Trend Arc Screener (CEAS)

Local Streamlit app that ranks US equities and ETFs using free, public trend proxies and market confirmation.

## What It Does

- Pulls free/public trend phrases from:
  - Google Trends (`pytrends`)
  - Reddit hot posts (selected subreddits, no API key)
  - Google News RSS headlines
  - Hacker News top stories
  - Wikimedia top viewed pages
- Maps trend phrases to a curated universe of publicly traded US equities + ETFs.
- Computes a proprietary composite score:
  - `CEAS = Trend + Sentiment + Cross-Source Breadth + Undervaluation + (optional Momentum/Liquidity)`
- Computes probability/EV layer:
  - expected value multiple over chosen horizon
  - `P(>0%)`, `P(2x)`, `P(3x)` from modeled return distribution
  - terminal return density chart for selected ticker
- Includes call debit spread EV lab:
  - pulls option chains from Yahoo Finance
  - estimates spread EV with and without social-arc alpha
  - computes position sizing (`# spreads`) from your risk budget
- Adds robust spread screener:
  - ATM long-leg, short leg distance filter (`+$10..+$40`)
  - debit window filter (`$10..$50` per spread)
  - target DTE near 500 days
  - transaction-cost adjusted EV
  - regime-weighted scenario EV and uncertainty-penalized robust EV
- Surfaces top ranked ideas with explainability:
  - matched trend snippets
  - matched keywords
  - score components and recent returns
  - valuation/growth snapshot

## Important Notes

- Research tool only, not investment advice.
- No guaranteed returns.
- Uses proxy trend signals (not official paid APIs from TikTok/X/Meta yet).
- You execute trades manually.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

## Files

- `app.py`: full web app and scoring engine.
- `data/universe.csv`: starter equity/ETF universe and theme keywords.
- `requirements.txt`: dependencies.

## How To Tune

- In sidebar:
  - turn ETFs on/off
  - set top idea count
  - set minimum average dollar volume
  - tune CEAS weights
- Practical workflow:
  - start with default weights
  - validate top names in the research feed
  - adapt weights to your style (short-term momentum vs longer trend capture)
  - use Spread Screener tab to sort by robust EV and EV/risk, not raw signal score alone
