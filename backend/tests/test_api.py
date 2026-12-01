import time

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.data.fetcher import fetch_history
from app.models import MODEL_REGISTRY, FactorLstmForecaster, LstmForecaster
from app.improve.champion import Champion, Config, save_champion
from app.improve.ledger import Ledger
from app.services.context import ContextService
from app.services.search import SearchService, popular_matches
from app.services.watchlist import QuoteService, Watchlist
from app.services.cache import CacheEntry, ModelCache
from app.services.predictor import Predictor


class TinyLstm(LstmForecaster):
    """Small, fast LSTM for API tests (module-level so the cache can pickle it)."""

    def __init__(self):
        super().__init__(window=20, hidden=8, epochs=3)


class TinyFactor(FactorLstmForecaster):
    def __init__(self, horizon=30, **_champion_settings):
        super().__init__(horizon=horizon, window=10, hidden=8, max_epochs=3, patience=2, min_samples=60)


@pytest.fixture
def client(tmp_path, fake_history, feature_set, ohlcv, monkeypatch):
    calls = {"n": 0, "factor": 0}

    def factor_data(ticker, years):
        calls["factor"] += 1
        if ticker != "TEST":
            raise main.InvalidTickerError(f"No price data found for ticker '{ticker}'.")
        return ohlcv["close"].rename("close"), feature_set

    def fetch(ticker, years):
        calls["n"] += 1
        return fetch_history(ticker, years=years, history_fn=fake_history)

    # Keep the LSTM tiny so API tests stay fast.
    monkeypatch.setitem(MODEL_REGISTRY, "lstm", TinyLstm)
    monkeypatch.setitem(MODEL_REGISTRY, "factor_lstm", TinyFactor)
    monkeypatch.setattr(
        main,
        "predictor",
        Predictor(cache=ModelCache(tmp_path / "models"), fetch_fn=fetch, factor_data_fn=factor_data, ledger=Ledger()),
    )
    monkeypatch.setattr(
        main,
        "context_service",
        ContextService(
            snapshot_fn=lambda t: {"name": "Test Corp", "trailing_pe": 20.5, "next_earnings": "2027-01-28"},
            news_fn=lambda t: [
                {"title": "Test Corp beats estimates, shares surge", "summary": ""},
                {"title": "Regulators open probe into Test Corp", "summary": ""},
            ],
        ),
    )
    monkeypatch.setattr(main, "watchlist", Watchlist())
    monkeypatch.setattr(
        main, "quote_service", QuoteService(close_fn=lambda s: fetch_history(s, years=1, history_fn=fake_history))
    )
    monkeypatch.setattr(
        main, "track_service", main.TrackService(fetch_fn=fetch, factor_data_fn=factor_data, ledger=main.predictor.ledger, n_origins=4, step=15, horizon=10)
    )
    main.rate_limiter.reset()
    main.watchlist_limiter.reset()
    c = TestClient(main.app)
    c.fetch_calls = calls
    return c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@pytest.mark.parametrize("model", ["naive", "arima", "lstm", "factor_lstm"])
def test_predict_payload(client, model):
    r = client.get("/predict", params={"ticker": "test", "days": 15, "model": model})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ticker"] == "TEST" and body["model"] == model
    assert len(body["historical"]) == 300
    assert len(body["predicted"]) == 15
    p = body["predicted"][0]
    assert p["lower"] <= p["predicted"] <= p["upper"]
    assert p["date"] > body["historical"][-1]["date"]
    meta = body["metadata"]
    for k in ("rmse", "mape", "training_date", "model_label", "holdout_days", "disclaimer"):
        assert k in meta
    assert meta["rmse"] >= 0 and meta["mape"] >= 0


def test_second_request_uses_cache(client):
    first = client.get("/predict", params={"ticker": "TEST", "model": "arima"}).json()
    second = client.get("/predict", params={"ticker": "TEST", "model": "arima", "days": 5}).json()
    assert first["metadata"]["cache_hit"] is False
    assert second["metadata"]["cache_hit"] is True
    assert client.fetch_calls["n"] == 1
    assert len(second["predicted"]) == 5


def test_invalid_ticker_404(client):
    r = client.get("/predict", params={"ticker": "NOPE"})
    assert r.status_code == 404
    assert "No price data" in r.json()["detail"]


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"ticker": "AAPL", "days": 0},
        {"ticker": "AAPL", "days": 1000},
        {"ticker": "AAPL", "model": "gpt"},
        {"ticker": "AA PL"},
        {"ticker": "AAPL", "years": 0},
    ],
)
def test_validation_422(client, params):
    assert client.get("/predict", params=params).status_code == 422


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(main.rate_limiter, "max_requests", 3)
    codes = [client.get("/predict", params={"ticker": "AA PL"}).status_code for _ in range(5)]
    assert codes[:3] == [422, 422, 422]
    assert codes[3:] == [429, 429]
    assert client.get("/health").status_code == 200  # health is not limited


def test_cache_expires_after_24h(tmp_path, prices):
    cache = ModelCache(tmp_path)
    cache.put("k", CacheEntry(model=None, history=prices, metrics={}, trained_at=time.time()))
    assert cache.get("k") is not None
    assert cache.get("k", now=time.time() + 25 * 3600) is None


def test_factor_model_reports_factors(client):
    meta = client.get("/predict", params={"ticker": "TEST", "model": "factor_lstm", "days": 10}).json()["metadata"]
    used = {f["group"]: f for f in meta["factors"]["used"]}
    assert set(used) == {"price", "volume", "market", "rates", "earnings", "fundamentals"}
    assert all(isinstance(f["importance"], float) for f in used.values())
    assert [u["group"] for u in meta["factors"]["unavailable"]] == ["news"]
    assert 0 <= meta["band_coverage"] <= 100
    assert 0 <= meta["signal_weight"] <= 1
    assert len(meta["holdout"]) == meta["holdout_days"]


def test_factor_model_cached_per_horizon_bucket(client):
    get = lambda d: client.get("/predict", params={"ticker": "TEST", "model": "factor_lstm", "days": d}).json()
    assert get(10)["metadata"]["cache_hit"] is False
    assert get(30)["metadata"]["cache_hit"] is True  # same 30-day bucket
    assert client.fetch_calls["factor"] == 1


def test_factor_model_unknown_ticker(client):
    assert client.get("/predict", params={"ticker": "NOPE", "model": "factor_lstm"}).status_code == 404


def test_factor_model_horizon_too_long_for_history(client):
    r = client.get("/predict", params={"ticker": "TEST", "model": "factor_lstm", "days": 200})
    assert r.status_code == 422
    assert "Not enough history" in r.json()["detail"]


def test_price_models_report_price_only(client):
    meta = client.get("/predict", params={"ticker": "TEST", "model": "arima"}).json()["metadata"]
    assert [f["group"] for f in meta["factors"]["used"]] == ["price"]


def test_context(client):
    body = client.get("/context", params={"ticker": "test"}).json()
    assert body["ticker"] == "TEST"
    assert body["fundamentals"]["trailing_pe"] == 20.5
    assert [n["sentiment"] for n in body["news"]] == ["positive", "negative"]
    assert body["news_sentiment"]["count"] == 2
    assert "not used by the models" in body["note"]


def test_context_validation(client):
    assert client.get("/context", params={"ticker": "AA PL"}).status_code == 422
    assert client.get("/context").status_code == 422


def test_forecasts_are_logged_to_ledger_with_news(client):
    body = client.get("/predict", params={"ticker": "TEST", "days": 10, "model": "factor_lstm"}).json()
    assert body["metadata"]["ledger_id"] is not None
    assert body["metadata"]["improvement"]["champion"] == "v0.0"
    client.get("/predict", params={"ticker": "TEST", "days": 10, "model": "factor_lstm"})  # same forecast: logged once
    rec = main.predictor.ledger.records()
    assert len(rec) == 1
    assert "r_news_positive" in rec.meta  # news sentiment captured in the background
    assert "r_high_vix" in rec.meta


def test_new_champion_is_served(client):
    save_champion(Champion(version=1, config=Config(groups=["price", "market"]), change="drop factors"))
    body = client.get("/predict", params={"ticker": "TEST", "days": 10, "model": "factor_lstm"}).json()
    meta = body["metadata"]
    assert meta["improvement"]["champion"] == "v1.0"
    assert {f["group"] for f in meta["factors"]["used"]} == {"price", "market"}
    dropped = {u["group"]: u["reason"] for u in meta["factors"]["unavailable"]}
    assert "self-improvement" in dropped["rates"]


def test_improvement_endpoint(client):
    client.get("/predict", params={"ticker": "TEST", "days": 5, "model": "naive"})
    r = client.get("/improvement")
    assert r.status_code == 200
    body = r.json()
    assert body["champion"]["tag"] == "v0.0"
    assert body["history"] == []
    assert body["live"]["forecasts"] == 1


def test_search_by_company_name(client, monkeypatch):
    calls = []

    def fake(q):
        calls.append(q)
        return [
            {"symbol": "TSLA", "quoteType": "EQUITY", "longname": "Tesla, Inc.", "exchDisp": "NASDAQ", "sectorDisp": "Consumer Cyclical"},
            {"symbol": "STSLA=F", "quoteType": "FUTURE", "shortname": "Tesla futures"},
            {"symbol": "TSLA", "quoteType": "EQUITY", "shortname": "dup"},
        ]

    monkeypatch.setattr(main, "search_service", SearchService(search_fn=fake))
    body = client.get("/search", params={"q": "  Tesla "}).json()
    assert [r["symbol"] for r in body["results"]] == ["TSLA"]  # futures and duplicates removed
    assert body["results"][0] == {"symbol": "TSLA", "name": "Tesla, Inc.", "exchange": "NASDAQ", "type": "Stock", "sector": "Consumer Cyclical"}
    client.get("/search", params={"q": "tesla"})
    assert calls == ["tesla"]  # cached, case-insensitive


def test_search_falls_back_offline(client, monkeypatch):
    def broken(q):
        raise ConnectionError("offline")

    monkeypatch.setattr(main, "search_service", SearchService(search_fn=broken))
    body = client.get("/search", params={"q": "coca"}).json()
    assert body["source"] == "offline" and body["results"][0]["symbol"] == "KO"
    assert client.get("/search", params={"q": ""}).status_code == 422


def test_popular_matches_ranks_exact_ticker_first():
    assert popular_matches("ma")[0]["symbol"] == "MA"
    assert popular_matches("apple")[0]["symbol"] == "AAPL"


def test_watchlist_add_list_remove(client):
    assert client.get("/watchlist").json()["items"] == []
    r = client.post("/watchlist", json={"symbol": "test", "name": "Test Corp"})
    assert r.status_code == 201
    assert r.json()["symbol"] == "TEST" and r.json()["quote"]["last"] > 0
    assert client.post("/watchlist", json={"symbol": "TEST"}).status_code == 200  # already there: no duplicate
    items = client.get("/watchlist").json()["items"]
    assert len(items) == 1
    q = items[0]["quote"]
    assert items[0]["name"] == "Test Corp"
    assert len(q["spark"]) == 65 and q["change_1d_pct"] is not None and q["change_1m_pct"] is not None
    assert client.delete("/watchlist/test").status_code == 204
    assert client.delete("/watchlist/TEST").status_code == 404
    assert client.get("/watchlist").json()["items"] == []


def test_watchlist_rejects_unknown_and_invalid(client):
    assert client.post("/watchlist", json={"symbol": "NOPE"}).status_code == 404
    assert client.post("/watchlist", json={"symbol": "AA PL"}).status_code == 404
    assert client.post("/watchlist", json={}).status_code == 422


def test_watchlist_full(client, monkeypatch):
    import app.services.watchlist as wl

    monkeypatch.setattr(wl, "MAX_ITEMS", 1)
    assert client.post("/watchlist", json={"symbol": "TEST"}).status_code == 201
    with pytest.raises(wl.WatchlistFull):
        main.watchlist.add("ABC")
    assert main.watchlist.add("TEST")[1] is False  # re-adding an existing stock is still fine when full


def test_loop_logs_watchlist_forecasts(monkeypatch):
    from app.improve import loop as loop_mod
    from app.services import predictor as pred_mod

    Watchlist().add("AAA")
    Watchlist().add("BBB")
    calls = []
    monkeypatch.setattr(pred_mod.Predictor, "predict", lambda self, t, days, model_name: calls.append((t, model_name)))
    assert loop_mod.forecast_watchlist(log=lambda *a: None) == 4
    assert calls == [("AAA", "factor_lstm"), ("AAA", "naive"), ("BBB", "factor_lstm"), ("BBB", "naive")]


def test_watchlist_forecast_and_track_record(client):
    r = client.get("/watchlist/TEST/forecast", params={"days": 10, "model": "naive"})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["ticker"] == "TEST" and b["lower"] <= b["predicted"] <= b["upper"]
    assert b["track_record"]["forecasts"] == 1  # this forecast was logged
    assert client.get("/watchlist/NOPE/forecast").status_code == 404


@pytest.mark.parametrize("model", ["naive", "arima", "factor_lstm"])
def test_track_compares_forecasts_with_actuals(client, model):
    client.get("/predict", params={"ticker": "TEST", "days": 10, "model": model})  # a live forecast too
    r = client.get(f"/track/test", params={"model": model})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["ticker"] == "TEST" and b["horizon_days"] == 10
    assert 1 <= len(b["backtest"]) <= 4
    for seg in b["backtest"]:
        assert len(seg["path"]) == 10
        assert all(p["actual"] is not None and p["lower"] <= p["predicted"] <= p["upper"] for p in seg["path"])
        assert seg["path"][0]["date"] > seg["origin"]
    origins = [s["origin"] for s in b["backtest"]]
    assert origins == sorted(origins)
    # windows don't overlap
    for a, c in zip(b["backtest"], b["backtest"][1:]):
        assert a["path"][-1]["date"] <= c["origin"]
    s = b["summary"]
    assert s["forecasts"] == len(b["backtest"]) and s["model"]["mape"] >= 0 and s["random_walk"]["mape"] >= 0
    assert b["actual"][0]["date"] < origins[0] and b["actual"][-1]["date"] >= b["backtest"][-1]["path"][-1]["date"]
    assert len(b["live"]) == 1 and len(b["live"][0]["path"]) == 10
    # cached: second call identical
    assert client.get("/track/TEST", params={"model": model}).json()["backtest"] == b["backtest"]


def test_track_unknown_ticker(client):
    assert client.get("/track/NOPE").status_code == 404
