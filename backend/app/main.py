"""FastAPI entry point.

Run:  uvicorn app.main:app --reload   (from the backend/ directory)
"""

from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .data.fetcher import TICKER_PATTERN, DataFetchError, InvalidTickerError, normalize_ticker
from .improve.champion import load_champion
from .improve.corrector import ErrorCorrector
from .improve.ledger import Ledger
from .improve.loop import load_history
from .services.context import ContextService
from .services.predictor import Predictor
from .services.rate_limit import RateLimiter
from .services.search import SearchService
from .services.track import TrackService
from .services.watchlist import MAX_ITEMS, QuoteService, Watchlist, WatchlistFull

log = logging.getLogger("market-prediction")

app = FastAPI(
    title="Market Prediction API",
    version=__version__,
    description="Educational stock price forecasting (ARIMA + LSTM). Not financial advice.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

ledger = Ledger()
predictor = Predictor(ledger=ledger)
context_service = ContextService()
search_service = SearchService()
watchlist = Watchlist()
track_service = TrackService(fetch_fn=predictor.fetch_fn, factor_data_fn=predictor.factor_data_fn, ledger=ledger)
quote_service = QuoteService()
RATE_LIMITED_PATHS = {"/predict", "/context"}
rate_limiter = RateLimiter(
    max_requests=int(os.environ.get("RATE_LIMIT_REQUESTS", 20)),
    window_seconds=float(os.environ.get("RATE_LIMIT_WINDOW", 60)),
)


# Search-as-you-type sends many small requests, so it gets its own, looser limit.
search_limiter = RateLimiter(max_requests=int(os.environ.get("SEARCH_RATE_LIMIT_REQUESTS", 120)), window_seconds=60)
# A watchlist refresh asks for one forecast per stock, so it gets its own budget too.
watchlist_limiter = RateLimiter(max_requests=int(os.environ.get("WATCHLIST_RATE_LIMIT_REQUESTS", 90)), window_seconds=60)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    limiter = (
        search_limiter if request.url.path == "/search"
        else watchlist_limiter if request.url.path.startswith(("/watchlist", "/track"))
        else None
    )
    if limiter is not None:
        client = request.client.host if request.client else "unknown"
        allowed, retry = limiter.check(client)
        if not allowed:
            wait = math.ceil(retry)
            return JSONResponse(status_code=429, content={"detail": f"Too many requests. Try again in {wait} seconds."}, headers={"Retry-After": str(wait)})
    if request.url.path in RATE_LIMITED_PATHS:
        client = request.client.host if request.client else "unknown"
        allowed, retry = rate_limiter.check(client)
        if not allowed:
            wait = math.ceil(retry)
            return JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit exceeded. Try again in {wait} seconds."},
                headers={"Retry-After": str(wait)},
            )
    return await call_next(request)


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/predict")
def predict(
    ticker: str = Query(..., min_length=1, max_length=15, description="Ticker symbol, e.g. AAPL"),
    days: int = Query(30, ge=1, le=365, description="Trading days to forecast"),
    model: Literal["naive", "arima", "lstm", "factor_lstm"] = Query(
        "lstm",
        description="Forecasting model: naive (random-walk baseline), arima, lstm (price only) or factor_lstm (multi-factor)",
    ),
    years: float = Query(5, gt=0, le=20, description="Years of history to train on"),
    background: BackgroundTasks = None,
):
    # Sync endpoint: FastAPI runs it in a worker thread so training never blocks the event loop.
    if not TICKER_PATTERN.match(ticker.strip().upper()):
        raise HTTPException(status_code=422, detail=f"'{ticker}' is not a valid ticker symbol.")
    try:
        result = predictor.predict(ticker, days=days, model_name=model, years=years)
    except InvalidTickerError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except DataFetchError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except ValueError as exc:  # e.g. not enough history for the requested horizon
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:  # pragma: no cover - unexpected failure
        log.exception("prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
    ledger_id = result["metadata"].get("ledger_id")
    if ledger_id is not None and background is not None:
        # capture news sentiment at forecast time, so the loop can later test whether it explains errors
        background.add_task(_record_news, result["ticker"], ledger_id)
    return result


def _record_news(ticker: str, ledger_id: int) -> None:
    try:
        predictor.ledger.set_news(ledger_id, context_service.get(ticker)["news_sentiment"]["average"])
    except Exception:  # pragma: no cover - best effort
        log.exception("could not record news sentiment")


@app.get("/search")
def search(q: str = Query(..., min_length=1, max_length=60, description="Company name or ticker, e.g. 'tesla' or 'KO'")):
    """Look up stocks, ETFs and indices by company name or ticker."""
    q = q.strip()
    if not q:
        raise HTTPException(status_code=422, detail="Type a company name or ticker.")
    return search_service.search(q)


@app.get("/context")
def context(ticker: str = Query(..., min_length=1, max_length=15, description="Ticker symbol, e.g. AAPL")):
    """Current fundamentals, next earnings date and recent headlines with sentiment.
    Display-only context: none of it is fed to the models."""
    try:
        symbol = normalize_ticker(ticker)
    except InvalidTickerError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return context_service.get(symbol)


@app.get("/improvement")
def improvement(history: int = Query(10, ge=1, le=100)):
    """State of the self-improvement loop: the current champion, recent
    iterations (findings, challengers, promotions) and the live track record of
    served forecasts scored against actual prices."""
    champ = load_champion()
    slim = []
    for h in load_history(history):
        h = dict(h)
        for c in h.get("challengers", []):
            c.pop("config", None)
        slim.append(h)
    return {
        "champion": {**champ.to_dict(), "tag": champ.tag, "corrector_rules": ErrorCorrector.from_dict(champ.corrector).describe()},
        "history": slim,
        "live": predictor.ledger.summary() if predictor.ledger else {"forecasts": 0},
    }


# ------------------------------------------------------------------ watchlist
class WatchItem(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=15)
    name: str = Field("", max_length=120)


def _quote_or_error(symbol: str) -> dict:
    try:
        return {"quote": quote_service.quote(symbol)}
    except Exception as exc:  # one bad symbol must not break the whole list
        return {"quote": None, "error": str(exc)}


@app.get("/watchlist")
def get_watchlist():
    """Watched stocks with last close, 1-day / 1-month change and a 3-month sparkline."""
    items = watchlist.items()
    with ThreadPoolExecutor(max_workers=8) as pool:
        quotes = list(pool.map(_quote_or_error, [i["symbol"] for i in items]))
    return {"items": [{**i, **q} for i, q in zip(items, quotes)], "max_items": MAX_ITEMS}


@app.post("/watchlist", status_code=201)
def add_to_watchlist(item: WatchItem, response: Response):
    try:
        symbol = normalize_ticker(item.symbol)
        quote = quote_service.quote(symbol)  # also proves the symbol exists
    except InvalidTickerError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except DataFetchError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    try:
        saved, created = watchlist.add(symbol, item.name)
    except WatchlistFull as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    if not created:
        response.status_code = 200
    return {**saved, "quote": quote}


@app.delete("/watchlist/{symbol}", status_code=204)
def remove_from_watchlist(symbol: str):
    if not watchlist.remove(symbol):
        raise HTTPException(status_code=404, detail=f"{symbol.upper()} is not on the watchlist.")
    return Response(status_code=204)


@app.get("/watchlist/{symbol}/forecast")
def watchlist_forecast(
    symbol: str,
    days: int = Query(30, ge=1, le=365),
    model: Literal["naive", "arima", "lstm", "factor_lstm"] = Query("factor_lstm"),
):
    """Compact forecast for one watched stock (the full payload is at /predict),
    plus how this stock's past logged forecasts compared with real prices."""
    try:
        r = predictor.predict(symbol, days=days, model_name=model)
    except InvalidTickerError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except DataFetchError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    end, m = r["predicted"][-1], r["metadata"]
    track = predictor.ledger.summary(ticker=r["ticker"]) if predictor.ledger else {"forecasts": 0}
    mine = next((x for x in track.get("by_model", []) if x["model"] == model), None)
    return {
        "ticker": r["ticker"],
        "model": model,
        "model_label": m["model_label"],
        "horizon_days": days,
        "last_close": m["last_close"],
        "date": end["date"],
        "predicted": end["predicted"],
        "lower": end["lower"],
        "upper": end["upper"],
        "change_pct": m["predicted_change_pct"],
        "signal_weight": m.get("signal_weight"),
        "forecast_parts": m.get("forecast_parts"),
        "champion": (m.get("improvement") or {}).get("champion"),
        "track_record": mine or {"forecasts": 0, "scored_units": 0},
    }


@app.get("/track/{symbol}")
def track(
    symbol: str,
    model: Literal["naive", "arima", "lstm", "factor_lstm"] = Query("factor_lstm"),
    years: float = Query(5, gt=0, le=20),
):
    """Past 30-day forecasts for this stock compared with the prices that followed:
    a walk-forward backtest over the last ~12 months (non-overlapping windows,
    each forecast trained only on data before its date) plus the live forecasts
    this app served. The first request for a stock takes a few seconds per model."""
    try:
        return track_service.track(symbol, model=model, years=years)
    except InvalidTickerError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except DataFetchError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
