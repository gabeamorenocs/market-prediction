# Market Prediction

Enter a stock ticker (e.g. `AAPL`) and get a forecast of its daily closing price for the next N trading days. The forecast comes with a confidence band, a chart against historical prices, and accuracy metrics measured on held-out data.

> ## ⚠️ Disclaimer
> **This project is for educational purposes only. Its predictions are not financial advice.**
> Stock prices are noisy and driven by information no price-history model can see. Do not make investment decisions based on this tool's output.

---

## Features

- **Data:** everything comes from [yfinance](https://github.com/ranaroussi/yfinance). Free, no API key. Defaults to 5 years of history; you can choose 1–20.
  - Daily prices and volume
  - S&P 500 and VIX
  - 10-year and 3-month Treasury yields
  - Earnings history
  - A fundamentals snapshot and recent news
- **Four models to compare:**
  - **Multi-factor LSTM** (default): uses price, volume, market-wide data, interest rates, the earnings cycle and fundamentals. See [Multi-factor model](#multi-factor-lstm).
  - **LSTM**: a recurrent neural network built with PyTorch, using price history only.
  - **ARIMA**: a statistical model built with `statsmodels`.
  - **Random walk**: the baseline every model should beat. Its forecast is simply "the price stays where it is".
- **Company context panel:** today's fundamentals (P/E, margins, beta, etc.), the next earnings date and EPS estimate, and recent headlines with a sentiment label. This panel is for display only and is not fed into the models.
- **Forecasts:** a point prediction plus a 95% confidence interval for the next 1–365 trading days (default 30).
- **Accuracy:** RMSE, MAPE and 95%-band coverage, all scored on a holdout window the model never saw during training. A rolling multi-stock backtest is also included (`make backtest`); see [Does it improve accuracy?](#does-the-extra-data-improve-accuracy).
- **Disk cache:** trained models are saved per ticker, model and history window. Repeat requests return in about 10 ms, and a model is retrained once its cache entry is more than 24 hours old.
- **API:** FastAPI with request validation and per-IP rate limiting.
- **UI:** a React + Vite single-page app with a Recharts chart, a history range selector, a forecast table, and light, dark or system theme. Works down to phone width.

## Project layout

```
market-prediction/
  backend/
    app/
      main.py              FastAPI app: /predict, /search, /watchlist, /track, /context, /improvement, /health
      data/
        fetcher.py         price + volume ingestion, ticker validation, cleaning
        market.py          S&P 500, VIX, yields, earnings, fundamentals snapshot, news
        features.py        point-in-time feature engineering (no look-ahead)
        sentiment.py       keyword-based headline sentiment
      models/
        base.py            Forecaster interface, RMSE/MAPE/coverage/interval score
        naive.py           NaiveForecaster (random-walk baseline)
        arima.py           ArimaForecaster
        lstm.py            LstmForecaster (price only)
        factor_lstm.py     FactorLstmForecaster (multi-factor, direct multi-horizon)
      services/
        predictor.py       fetch → cached train → holdout eval → forecast
        context.py         fundamentals + news for display (1h cache)
        search.py          company-name / ticker lookup (Yahoo search + offline fallback)
        watchlist.py       saved watchlist + quick quotes and sparklines
        track.py           past forecasts vs. actual prices (backtest + live ledger)
        backtest.py        rolling-origin backtest CLI
        cache.py           on-disk model cache (24h TTL)
        rate_limit.py      in-memory sliding-window limiter
      improve/             self-improvement loop (state in backend/.improve/)
        loop.py            champion vs. challengers CLI: diagnose → propose → test → promote
        ledger.py          SQLite log of served forecasts, scored against actual prices
        diagnose.py        error analysis by horizon / market condition / stock + data checks
        corrector.py       error corrector learned from past mistakes; CorrectedForecaster
        walkforward.py     walk-forward evaluation (parallel, cached)
        champion.py        champion configuration served by the API
        records.py         forecast-vs-actual records, condition flags
    tests/                 pytest suite + fixtures/sample_prices.csv
    requirements.txt
  frontend/
    src/                   App, components (SearchBox, Summary, Settings, Watchlist, PriceChart, TrackChart, Metrics, FactorsPanel, ContextPanel, ForecastTable, ImprovementPanel)
    package.json
  Makefile
```

## Setup

Requirements: **Python 3.10+**, **Node.js 18+** and `make`.

```bash
make install        # creates backend/.venv, installs Python deps, runs npm install
```

Then run each server in its own terminal:

```bash
make run-backend    # http://localhost:8000  (API docs at /docs)
```

```bash
make run-frontend   # http://localhost:5173
```

Open http://localhost:5173, type a ticker, pick a model and press **Predict**. The first request for a ticker trains the model, which takes about 1–5 s. After that, results come from the cache.

Run the tests:

```bash
make test
```

The tests use small synthetic fixture datasets (prices, volume, market series and earnings) and never touch the network.

Re-run the multi-stock accuracy comparison (downloads live data, takes about 3 minutes):

```bash
make backtest
```

> **Note:** the Makefile also looks for Node in `~/.local/node/bin`. The npm scripts call `node node_modules/vite/bin/vite.js` directly instead of `vite`, so the app still works when the project path contains a `:` character (npm's `PATH` lookup breaks on such paths).

### Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_CACHE_DIR` | `backend/.model_cache` | Where trained models are stored |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW` | `20` / `60` | Max `/predict` + `/context` calls per client IP per window (seconds) |
| `CORS_ORIGINS` | `http://localhost:5173,…` | Allowed browser origins when the API is called directly |
| `VITE_API_URL` (frontend) | `/api` (Vite dev proxy) | Base URL of the backend |

## API

### `GET /health`
```json
{"status": "ok", "version": "1.0.0"}
```

### `GET /predict?ticker=AAPL&days=30&model=lstm&years=5`

| Param | Type | Default | Rules |
|---|---|---|---|
| `ticker` | string | required | 1–15 chars: letters, digits, `.`, `-`, `^`, `=` |
| `days` | int | 30 | 1–365 trading days |
| `model` | `factor_lstm` \| `lstm` \| `arima` \| `naive` | `lstm` | |
| `years` | float | 5 | 0 < years ≤ 20 |

Response, abridged (values are illustrative):
```json
{
  "ticker": "AAPL",
  "model": "lstm",
  "horizon_days": 30,
  "historical": [{"date": "2021-11-29", "close": 157.2}, "..."],
  "predicted":  [{"date": "2026-11-30", "predicted": 358.9, "lower": 347.1, "upper": 370.9}, "..."],
  "metadata": {
    "model_label": "LSTM (PyTorch)", "model_spec": "LSTM(window=30, hidden=32, epochs=40)",
    "training_date": "2026-11-29T23:37:37+00:00", "cache_hit": false,
    "rmse": 6.65, "mape": 1.58, "band_coverage": 100.0, "holdout_days": 30,
    "confidence_level": 0.95, "training_points": 1255,
    "signal_weight": null,
    "factors": {
      "used": [{"group": "price", "label": "...", "features": ["close"], "importance": null}],
      "unavailable": []
    },
    "disclaimer": "Educational use only. Predictions are not financial advice."
  }
}
```

For `model=factor_lstm`, `metadata.factors.used` lists each factor group with its features and its importance score. `metadata.factors.unavailable` lists the groups that were skipped and why (e.g. no earnings data for an ETF). `metadata.signal_weight` is explained below.

### `GET /search?q=tesla`
Finds stocks, ETFs and indices by company name or ticker, using Yahoo Finance's free search. Futures and duplicate listings are left out. Results are cached for a day. If Yahoo can't be reached, a built-in list of about 30 well-known companies is searched instead (`"source": "offline"`). This endpoint has its own, looser rate limit (`SEARCH_RATE_LIMIT_REQUESTS`, default 120 per minute), because the search box queries it as you type.

### `GET /track/TSLA?model=factor_lstm`
Past forecasts compared with the prices that actually followed. This drives the **Forecasts vs. actual** tab.
- `backtest`: 12 past 30-day forecasts. The windows are back to back and don't overlap, so together they cover about the last 14 months. Each forecast was made by retraining the model on data up to its start date only, using the champion's settings but not its error corrector, since the corrector learned from later errors. Every day of each forecast has its predicted price, 95% range and actual close.
- `summary`: the average % error, how often the actual price stayed inside the range, and how often the direction after 30 days was right. The random walk is scored on the same dates for comparison.
- `live`: forecasts this app actually served for the stock, with the actual prices known so far.
- `actual`: the closing-price line underneath.

The first request for a stock and model retrains the model 12 times, which takes about 10 seconds for the multi-factor model. After that the result is cached in `backend/.improve/track/` until new price data arrives.

### Watchlist
Follow several stocks at once. The list is saved in `backend/.improve/watchlist.json`, and holds up to 30 stocks.
- `GET /watchlist`: each watched stock with its last close, 1-day and 1-month change, and a 3-month sparkline (quotes cached for 10 minutes).
- `POST /watchlist` with `{"symbol": "TSLA", "name": "Tesla, Inc."}`: add a stock. Returns `201`, or `200` if it's already on the list, `404` for an unknown ticker, and `409` when the list is full.
- `DELETE /watchlist/TSLA`: remove a stock (`204`, or `404` if it isn't on the list).
- `GET /watchlist/TSLA/forecast?days=30&model=factor_lstm`: a compact forecast (price, % change and 95% range at the horizon), plus this stock's live track record. That is how many of its logged forecasts were scored, how often the real price was inside the range, and the average error.

The watchlist endpoints share their own rate limit (`WATCHLIST_RATE_LIMIT_REQUESTS`, default 90 per minute). Each round of `make improve-daily` also logs a fresh multi-factor forecast and a random-walk forecast for every watched stock. That way the track record keeps growing even when nobody opens the app. Pass `--no-watchlist` to the loop to skip this.

### `GET /context?ticker=AAPL`
Display-only company context, cached for an hour:
- `fundamentals`: today's P/E, forward P/E, market cap, beta, margins, growth, dividend yield, 52-week range, and the next earnings date with its EPS estimate
- `news`: up to 10 recent headlines, each with a `sentiment` of positive, neutral or negative
- `news_sentiment`: the overall sentiment across those headlines

None of this is fed into the models. The news sentiment is saved with each logged forecast, though, so the self-improvement loop can later test whether it explains forecast errors.

### `GET /improvement`
State of the self-improvement loop:
- `champion`: its version, settings, factor groups and learned error corrections
- `history`: recent iterations, with their findings, the challengers tried and whether each was promoted
- `live`: the track record of logged forecasts, scored against actual prices

Each `/predict` response includes `metadata.improvement`: the champion version and any corrections that were applied.

Errors: `422` for invalid parameters or a horizon too long for the available history, `404` for an unknown ticker or one with too little data, `429` when the rate limit is hit (with a `Retry-After` header), and `502` when the data provider fails.

## How predictions work

1. **Fetch.** Download daily adjusted closes for the requested window. Then clean the data: drop NaNs and duplicate dates, and strip timezones. At least 60 trading days are needed.
2. **Evaluate on a holdout.** Set aside the last 30 trading days (10% of the history for short series). Train a fresh model on everything before that window, forecast the whole window in one multi-step run, and compare the forecast with what actually happened. This produces **RMSE** (error in dollars) and **MAPE** (error in percent). Because the test uses a full multi-step forecast, the numbers reflect how the model is really used.
3. **Refit and forecast.** Retrain the model on the full history, then forecast the next N weekdays. Exchange holidays are not modelled, so dates are approximate.
4. **Cache.** Pickle the fitted model, its training data and its metrics to disk. Keys look like `AAPL_lstm_5y`. Changing the horizon (`days`) does not trigger retraining.

### ARIMA (baseline)
- Fits a few small ARIMA(p, 1, q) models with drift to **log prices** and keeps the one with the lowest AIC.
- The confidence interval is ARIMA's own analytic forecast interval, converted back from log space so it stays positive and becomes asymmetric.
- On most liquid stocks ARIMA usually ends up close to a random walk with drift. That is an honest baseline: it is hard to beat.

### LSTM
- **Input:** the last 30 standardized daily **log returns**. Returns are used instead of raw prices because they are far more stationary.
- **Architecture:** one LSTM layer with 32 hidden units, followed by a linear head that predicts the next day's return. Trained with Adam for 40 epochs on MSE loss, with a fixed seed so results are reproducible.
- **Multi-step forecasts:** each predicted return is fed back in as input for the next step, and the returns are compounded into a price path.
- **Confidence interval:** take the standard deviation of one-step residuals on a validation tail, scale it by √h for horizon h (random-walk error growth), and apply it in log space.

### Multi-factor LSTM

**Inputs.** Each trading day gets 23 features, built so that row *t* uses only information available at that day's close:

| Group | Features | Source |
|---|---|---|
| Price | 1-, 5- and 20-day returns, 20-day volatility, gap to 50-day average | stock closes |
| Volume | volume vs. its 20-day average, 5-day average of that, 5-day vs. 60-day volume trend | stock volume |
| Market-wide | S&P 500 1- and 20-day returns, relative strength vs. the S&P 500, 60-day beta, VIX level and 5-day change | `^GSPC`, `^VIX` |
| Interest rates | 10-year yield and its 20-day change, 3-month yield, term spread | `^TNX`, `^IRX` |
| Earnings | where we are in the quarterly cycle, "report due within ~10 days" flag, last EPS surprise | Yahoo earnings history |
| Fundamentals | earnings yield (trailing-12-month reported EPS ÷ price), year-over-year EPS growth | Yahoo earnings history |

**News is not a model input.** Yahoo exposes only the ~10 latest headlines, and there is no free historical news archive to train or backtest on. Headlines are shown in the context panel with a keyword sentiment label instead. Likewise, today's P/E and margins are not point-in-time, so they are display-only. The model's fundamentals come from EPS as it was reported at the time.

**No look-ahead.**
- Rolling windows only look backwards.
- Market and rate series are forward-filled, never back-filled.
- An earnings report counts only from the *next* trading day, because reports come out around the close.
- The next report date is *estimated* as about 91 days after the last one. The real date is never used, because it isn't known far in advance.
- A unit test checks all of this: it changes every future value and asserts that no past feature moves.

**Why a direct multi-horizon model?** Future values of the S&P 500, VIX or volume are unknown, so the model can't be rolled forward one day at a time. Instead it looks at the last 30 days of all factors at the forecast date and predicts the cumulative return for every day ahead in one shot. One model is cached per horizon bucket: 30, 60, 120, 250 or 365 days.

**Training.**
- **Output:** a mean *and* a standard deviation for each horizon, trained with Gaussian negative log-likelihood. The factors can therefore change how uncertain the model is, not just where the forecast line sits.
- **Validation split:** a purged time split, i.e. a gap equal to the horizon between training and validation. This feeds early stopping, and afterwards the model is refit on all data for the selected number of epochs.

**Safeguards, added because of the backtest results below.**
1. **Signal weight.** The predicted move is shrunk toward "no change". The weight is the regression slope of actual vs. predicted moves on validation data, minus two standard errors (inflated for overlapping samples), clipped to the 0–1 range. If the factors don't predict direction significantly better than chance, the weight is 0 and the forecast line is the random walk.
2. **Band floor.** The learned uncertainty is blended with last year's volatility and calibrated on validation data. It is never allowed to go below the random-walk band. Factors can widen the band (high VIX, earnings due) but never make the model more confident than a random walk.

**Factor importance** (shown in the UI) is how much the held-out 95% interval score worsens when a factor group's inputs are scrambled. "No measurable help" means scrambling that group changed nothing.

### Where the forecast price comes from (expected-return drift)

The multi-factor forecast is the sum of two parts:

1. **Expected return for the stock's market risk (CAPM).** This is the 3-month T-bill yield plus beta × a 5% equity risk premium. Beta is the stock's 60-day beta, adjusted toward 1 because short-window betas are noisy, and limited to 0–2.5. With a 4.15% T-bill rate, a beta-1 stock expects about 9% a year, which is about +1.0% over 30 trading days. A high-beta stock like NVDA expects more, and a low-beta one like KO less. This is a long-run expectation, not a prediction of direction.
2. **The factors' directional signal,** weighted by how well it predicted direction on unseen data. That weight is currently 0 for every demo stock. The app still shows the factors' raw view under **Why this forecast**, labelled as not used.

Before this drift was added, the forecast equalled the last close whenever the signal weight was 0. A walk-forward backtest compared the two versions: 8 stocks × 16 dates (every 10 trading days), with a 30-day horizon and data through November 30, 2026 (`make backtest` with `--models naive factor_lstm factor_lstm_flat --origins 16 --step 10`).

| Model | Avg. % error | 95% coverage | Interval score | Stocks beating random walk |
|---|---|---|---|---|
| **Multi-factor with drift** | **5.33%** | 94.1% | **39.25** | 4 of 8 |
| Multi-factor, flat (no drift) | 5.40% | 93.7% | 39.77 | 2 of 8 |
| Random walk | 5.41% | 93.4% | 40.21 | — |

The drift is a small improvement and it is consistent: forecasts that ignored it had been running too low, and the self-improvement loop flagged exactly that (a "too low by 0.19 band-sd" bias, t = 2.04). It would hurt in a falling market, though, so the loop can switch it off (`drift` is one of the settings it tests) if a no-drift challenger starts winning.

### Does the extra data improve accuracy?

**Short answer: no, not measurably for 30-day forecasts of large-cap stocks.** This was tested with a rolling-origin backtest (`make backtest`):
- **Stocks:** AAPL, TSLA, MSFT, AMZN, NVDA, JPM, XOM and KO.
- **Forecast dates:** 8 per stock, one month apart, spanning March 17 to October 15, 2026.
- **Method:** at each date, every model is trained only on data up to that day and forecasts the next 30 trading days.

**Interval score** is the 95%-band width plus a penalty for each miss, as % of price. Lower is better.

| Model | MAPE | 95% band coverage | Avg band width | Interval score | Stocks beating random walk |
|---|---|---|---|---|---|
| Random walk (baseline) | 5.13% | 96.0% | 27.1% | 34.64 | — |
| **Multi-factor LSTM** (with safeguards) | **5.13%** | **96.2%** | 28.5% | **34.63** | 1 of 8 |
| LSTM (price only) | 5.27% | 96.4% | 28.5% | 35.02 | 2 of 8 |
| ARIMA | 5.15% | 96.8% | 31.9% | 37.74 | 2 of 8 |
| Multi-factor LSTM, before safeguards | 5.27% | 91.6% | 24.2% | 39.70 | 3 of 8 |

What this shows:
- **The factors don't predict direction.** The first multi-factor version beat the random walk on JPM, MSFT and TSLA by 12–16%. But it was overconfident elsewhere: on NVDA its 95% band contained the real price only 72% of the time.
- **With the safeguards, the model learns that.** The directional signal failed the significance test for almost every stock, so the multi-factor model now *ties* the random walk overall instead of losing to it. Every other model, including ARIMA and the price-only LSTM, still did worse than the random walk on average.
- **Where the factors help is risk.** On MSFT, with large post-earnings moves, the factor-widened band beat the random walk by 7.7%. On XOM it was 12.6% worse, because the band was wider than it needed to be.
- **The result matches the research consensus.** Daily public data like this is already priced into large, liquid stocks. Treat any app, this one included, that claims much better 30-day accuracy from such data with suspicion, unless it shows an out-of-sample backtest like this one.

### Reading the results
- Wide bands are expected. They show how uncertain short-term price movement really is.
- Always compare against **Random walk** on the same ticker. A model that can't beat "the price stays the same" isn't adding information.
- The holdout metrics shown in the app come from a single 30-day window, which is noisy. The backtest above is a far better guide.

## Self-improvement loop

The app checks its own forecasts against the prices that actually followed, works out where it goes wrong, tries fixes, and keeps a fix only if it holds up on data it wasn't chosen on. Code: `backend/app/improve/`.

```bash
make improve          # 3 iterations (~2–4 min each, uses live Yahoo data)
make improve-daily    # 2 iterations now, then again every 24 h (Ctrl+C to stop)
make reconcile        # just score logged live forecasts against actual prices
make reset-improvement  # forget the champion, history and ledger
```

**Each iteration:**
1. **Score live forecasts.** Every forecast the API serves is saved in a ledger (`backend/.improve/ledger.sqlite`), together with the market conditions and the news sentiment at that moment. Once its dates have passed, the real closing prices are fetched and the forecast is scored.
2. **Re-test the current champion.** For 8 stocks and 40 past dates each (every 10 trading days), the model is trained only on data up to that date, forecasts 30 days, and is compared with what happened.
3. **Analyse the errors.** The loop looks for systematic errors:
   - Overall bias (forecasts too high or too low), and whether the 95% band is too narrow or too wide.
   - The same by forecast distance, and by the conditions at forecast time: high or rising VIX, high volatility, volume spikes, earnings due inside the window, an earnings beat, rising rates, an inverted yield curve, a falling market, the stock beating the market, and, on live forecasts only, positive or negative news.
   - Per-stock bias, and which factor groups actually help (permutation importance across all 320 fits).
   - Data inconsistencies: >40% daily jumps (unadjusted splits or bad ticks), gaps of more than a week, duplicate dates, zero-volume days, and stale feeds (a market or rate series that stops changing). A stock with a severe data error is left out of that iteration.
4. **Propose challengers.** The findings come first. A too-narrow band suggests the error corrector, a useless factor group suggests dropping it, and so on. One slot is always kept for exploration: model settings such as window, size, dropout, learning rate and the signal threshold, adding or removing factor groups, or corrector settings. Exploration picks the kind of change by how often that kind has been promoted before (Thompson sampling), so the loop also learns *what is worth trying*.
5. **Test each challenger on the same dates.** The **error corrector** learns from past errors only. It can shift the forecast if it has been consistently biased, and widen or narrow the band if coverage has been off, overall or in specific conditions. At each date it may use only errors whose outcome was already known on that day.
6. **Promote only real winners.** The dates are split into older *search* dates and the newest *holdout* dates. A challenger replaces the champion only if all of these hold:
   - It is significantly better on the search dates: t ≥ 2 on interval score, with the sample size deflated for overlapping 30-day windows.
   - It is still better on the holdout dates.
   - Its band still contains ≥ 90% of outcomes.
7. **Refit and serve.** The champion's error corrector is refit on every error known so far. The API picks up the new champion on the next request, and the app shows its version (`v<promotions>.<corrector refits>`).

Everything the loop did is in `backend/.improve/history.jsonl` and in the **Self-improvement loop** panel at the bottom of the app.

### First run (data through November 27, 2026)

Six iterations: 8 stocks × 40 forecast dates, 18 challengers. **None was promoted, so the champion is still the original model (v0.0).**

- **The champion ties the random walk.** On the newest dates its interval score was 36.09% against 36.18% for the random walk, its band contained the price 95.3% of the time, and its average error was 5.12% against 5.13%.
- **One significant systematic error.** When an earnings report fell inside the forecast window, the band was about 45% too narrow compared with other times, and coverage dropped to 92.6% (t = 2.26). The loop tried the condition-aware error corrector as a fix. It helped on the newest dates (+0.46%) but not on the older ones (−1.22%), so it was rejected. The effect is real but too small and noisy to correct reliably with this much data.
- **Volume, earnings and fundamentals gave no reliable help.** Removing each of them was tested, and none of the removals passed either.
- **The safeguard did its job.** "Drop rates factors" looked significantly better on the older dates (+0.96%, t = 2.15) but was worse on the newest dates (−0.56%). It is exactly the kind of lucky result that a less careful loop would have promoted.
- **Other changes made no difference.** The rest (window, hidden size, dropout, learning rate, patience, weight decay, validation size, signal threshold) moved the score by less than ±1.2%, with t below 1.

As more forecast dates and live forecasts build up, the same loop can promote a change if one starts to hold up. Re-run it with `make improve` or keep it going with `make improve-daily`.

**Limits:**
- **The holdout dates are reused** across iterations. Each promotion has to pass a fresh test, but repeated testing on the same dates can still overfit slowly. The live ledger is the only fully clean test, so make forecasts in the app and let the loop score them as their dates pass.
- **News can only be evaluated going forward.** There is no free news archive, so news is captured at forecast time, and the loop can analyse it once enough live forecasts have been scored.
- **This is not a model rewriting its own code.** It is an automated, statistically guarded search over settings, data inputs and error corrections. It cannot make prices more predictable than they are. If nothing beats the champion, the loop correctly changes nothing.

## Demo walkthrough

These results are from a live run on 2026-11-29 with 5 years of history and a 30-day horizon:

| Ticker | Model | Last close | Predicted in 30 days (95% range) | Holdout RMSE | Holdout MAPE |
|---|---|---|---|---|---|
| AAPL | LSTM | $358.54 | $361.82 ($299.67–$436.86) | $6.65 | 1.58% |
| AAPL | ARIMA(0,1,0) | $358.54 | $365.67 ($302.60–$441.89) | $5.63 | 1.31% |
| TSLA | ARIMA(0,1,0) | $400.00 | $400.46 ($267.57–$599.35) | $26.14 | 6.02% |
| TSLA | LSTM | $400.00 | $378.98 ($258.13–$556.42) | $36.26 | 8.34% |

To reproduce:
1. Run `make run-backend` and `make run-frontend`, then open http://localhost:5173.
2. Type **apple** (or **AAPL**) into the search box and pick **Apple Inc.** from the suggestions. The header shows the last close, the forecast for 30 trading days ahead and its 95% range. Below it, the **Forecast** tab shows the chart: the last year of closes in blue, the dashed orange forecast and its shaded band.
3. Search **Tesla**. Under the settings, switch the model to **ARIMA** and press **Update forecast**. TSLA's band is much wider than AAPL's because the stock is far more volatile.
4. Open **Forecasts vs. actual**. It draws the last 12 months of 30-day forecasts (dashed orange, each with its 95% range) over the real price (blue). It also shows the forecasts' average error next to the "price stays the same" guess, how often the price stayed inside the range, and how often the direction was right. For TSLA and NVDA the direction was right 50% of the time, no better than a coin flip. Hover over the chart to see each day's forecast, its range and its error. Open the table for one row per forecast.
5. Open the **Company & news**, **Why this forecast** and **Track record** tabs to see fundamentals and headlines, which factors the model used, and how past forecasts compared with real prices.
6. Search for something that doesn't exist, such as `ZZZQX`. You get a clear "not found" message.
7. Press **☆ Watch** on a forecast, or use the **Add** box on the start page, to put stocks on your watchlist. The start page then shows them side by side: price, today's and the month's change, a 3-month sparkline, the 30-day forecast with its range, and how past forecasts for that stock turned out. **vs. actual ▾** opens that stock's forecasts-vs.-actual chart right inside the watchlist, and fills its *Past forecasts vs. actual* column with the backtest error next to the simple guess's. **Open** shows the full forecast, and **×** removes the stock.
8. Use the Light, System and Dark switch to change the theme, and the 6M, 1Y, 2Y and All buttons to change how much history the chart shows.

Your numbers will differ because they depend on the latest market data.

---

**Again: this is an educational project. Predictions are not financial advice.**
