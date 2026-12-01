"""Self-improvement loop: records, error analysis, corrector, ledger, champion, loop."""

import json
import random
from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.data.features import build_features
from app.improve import loop as loop_mod
from app.improve.champion import Champion, Config, load_champion, save_champion
from app.improve.corrector import CorrectedForecaster, CorrectorSettings, ErrorCorrector, walkforward_correct
from app.improve.diagnose import analyze_errors, data_quality, factor_findings
from app.improve.ledger import Ledger
from app.improve.loop import ImprovementLoop, apply_op, paired, propose
from app.improve.records import Records, regime_flags
from app.improve.walkforward import Dataset, naive_records, origin_rows, walkforward
from app.models.base import Forecast

TINY = {"window": 10, "hidden": 8, "max_epochs": 3, "patience": 2, "min_samples": 60}


def synthetic(n=400, H=10, true_sd=0.05, band_sd=0.05, bias=0.0, vix_extra=1.0, seed=0):
    """Units whose actual log error ~ N(bias, true_sd), with a band built for ``band_sd``.
    Units flagged r_high_vix have ``vix_extra`` times the error."""
    rng = np.random.default_rng(seed)
    origins = pd.bdate_range("2024-01-01", periods=n // 4, freq="5B").repeat(4)[:n]
    vix = rng.random(n) < 0.4
    scale = np.where(vix, vix_extra, 1.0)[:, None]
    mean = np.full((n, H), 100.0)
    band = 1.96 * band_sd * np.ones((n, H))
    err = bias + true_sd * scale * rng.standard_normal((n, H))
    meta = pd.DataFrame(
        {
            "ticker": np.tile(list("ABCD"), n // 4)[:n],
            "origin": origins,
            "p0": 100.0,
            "end": origins + pd.offsets.BDay(H),
            "r_high_vix": pd.array(vix, dtype="boolean"),
        }
    )
    return Records(meta, mean, mean * np.exp(-band), mean * np.exp(band), mean * np.exp(err))


# ------------------------------------------------------------------ records
def test_z_is_standard_normal_when_calibrated():
    z = synthetic().z()
    assert abs(np.nanmean(z)) < 0.1
    assert 0.9 < np.nanstd(z) < 1.1


def test_unit_scores_ignore_unknown_steps():
    rec = synthetic(n=8)
    rec.actual[0, :] = np.nan
    rec.actual[1, 5:] = np.nan
    s = rec.unit_scores()
    assert np.isnan(s.loc[0, "interval_score_pct"]) and s.loc[0, "steps_known"] == 0
    assert s.loc[1, "steps_known"] == 5 and not np.isnan(s.loc[1, "coverage"])
    assert rec.summary()["scored_units"] == 7


def test_regime_flags_point_in_time(feature_set):
    f = feature_set.frame
    flags = regime_flags(f.iloc[:150])
    assert {"r_high_vix", "r_market_down", "r_rates_rising", "r_earnings_in_window"} <= set(flags)
    # changing the future never changes flags computed at an earlier origin
    later = f.copy()
    later.iloc[150:] = later.iloc[150:] * 3
    assert regime_flags(later.iloc[:150]) == flags


# ---------------------------------------------------------------- corrector
def test_corrector_learns_too_narrow_band_and_bias():
    rec = synthetic(true_sd=0.08, band_sd=0.05, bias=0.02)
    c = ErrorCorrector.fit(rec, CorrectorSettings(enabled=True))
    b, m = c.adjustment({})
    assert m > 1.3  # truth is 1.6x wider
    assert b > 0.1  # actuals above forecasts
    fixed = c.apply(rec)
    assert fixed.summary()["interval_score_pct"] < rec.summary()["interval_score_pct"]
    assert abs(fixed.summary()["coverage"] - 95) < abs(rec.summary()["coverage"] - 95)


def test_corrector_regime_specific_scale():
    rec = synthetic(vix_extra=2.0)
    c = ErrorCorrector.fit(rec, CorrectorSettings(enabled=True, regimes=True))
    assert "r_high_vix" in c.regime_scale
    assert c.adjustment({"r_high_vix": True})[1] > c.adjustment({"r_high_vix": False})[1]
    assert any("vix" in line.lower() for line in c.describe())


def test_corrector_does_nothing_when_calibrated_or_disabled():
    rec = synthetic(seed=5)
    assert not ErrorCorrector.fit(rec, CorrectorSettings(enabled=True)).active
    assert not ErrorCorrector.fit(synthetic(true_sd=0.1), CorrectorSettings(enabled=False)).active
    assert not ErrorCorrector.fit(synthetic(n=20, true_sd=0.1), CorrectorSettings(enabled=True)).active


def test_corrector_roundtrip_and_forecast():
    c = ErrorCorrector.fit(synthetic(true_sd=0.08), CorrectorSettings(enabled=True))
    c2 = ErrorCorrector.from_dict(json.loads(json.dumps(c.to_dict())))
    fc = Forecast(mean=np.full(10, 100.0), lower=np.full(10, 90.0), upper=np.full(10, 111.0))
    out = c2.apply_forecast(fc, {})
    assert (out.upper - out.lower > fc.upper - fc.lower).all()


def test_walkforward_correct_uses_only_past_errors():
    rec = synthetic(true_sd=0.1)
    s = CorrectorSettings(enabled=True, min_train=60)
    out = walkforward_correct(rec, s)
    first = rec.meta["origin"] == rec.meta["origin"].min()
    np.testing.assert_allclose(out.upper[first.to_numpy()], rec.upper[first.to_numpy()])  # nothing known yet
    last = (rec.meta["origin"] == rec.meta["origin"].max()).to_numpy()
    assert (out.upper[last] > rec.upper[last]).all()
    # tampering with the *future* must not change an earlier correction
    tampered = Records(rec.meta, rec.mean, rec.lower, rec.upper, rec.actual.copy())
    tampered.actual[last] *= 5
    mid = (rec.meta["origin"] == sorted(rec.meta["origin"].unique())[len(rec.meta["origin"].unique()) // 2]).to_numpy()
    np.testing.assert_allclose(walkforward_correct(tampered, s).upper[mid], out.upper[mid])


# ------------------------------------------------------------------ diagnose
def test_analyze_errors_flags_miscalibration_and_regime():
    found = analyze_errors(synthetic(true_sd=0.08, vix_extra=1.8))
    by = {(f["kind"], f["key"]): f for f in found}
    assert by[("calibration", "overall")]["significant"]
    assert by[("calibration", "overall")]["suggest"] == "corrector_scale"
    assert by[("regime_calibration", "r_high_vix")]["significant"]
    assert not by[("bias", "overall")]["significant"]


def test_factor_findings_suggest_dropping_unhelpful_groups():
    imp = pd.DataFrame({"market": [0.5, 0.6, 0.4, 0.7, 0.55, 0.5], "rates": [0.1, -0.2, 0.0, 0.1, -0.1, 0.05]})
    out = {f["key"]: f for f in factor_findings(imp, ["price", "market", "rates"])}
    assert out["market"]["helps"] and out["market"]["suggest"] is None
    assert out["rates"]["suggest"] == "drop_group:rates"


def test_data_quality_checks(ohlcv, feature_set):
    assert data_quality("TEST", ohlcv, feature_set.frame) == []
    bad = ohlcv.copy()
    bad.iloc[100, 0] *= 3  # unadjusted split / bad tick
    bad = bad.drop(bad.index[200:210])  # two-week hole
    frame = feature_set.frame.copy()
    frame.iloc[50:80, frame.columns.get_loc("vix_level")] = 3.0  # stale feed
    keys = {i["key"].split(":", 1)[1] for i in data_quality("TEST", bad, frame)}
    assert {"jumps", "gaps", "stale:vix_level"} <= keys


# -------------------------------------------------------------------- ledger
def test_ledger_record_reconcile_and_score(tmp_path):
    led = Ledger(tmp_path / "l.sqlite")
    mean = np.full(5, 100.0)
    fid = led.record("AAA", "factor_lstm", "2026-01-02", 100.0, mean, mean * 0.9, mean * 1.1, regimes={"r_high_vix": True})
    assert led.record("AAA", "factor_lstm", "2026-01-02", 100.0, mean, mean * 0.9, mean * 1.1, regimes={"r_high_vix": True}) == fid  # one row
    assert led.record("AAA", "factor_lstm", "2026-01-02", 100.0, mean * 1.01, mean * 0.9, mean * 1.1, regimes={"r_high_vix": True}) == fid
    assert led.records().mean[0, 0] == pytest.approx(101.0)  # the latest served forecast wins
    led.record("AAA", "factor_lstm", "2026-01-02", 100.0, mean, mean * 0.9, mean * 1.1, regimes={"r_high_vix": True})
    led.set_news(fid, 0.5)
    days = pd.bdate_range("2026-01-05", periods=3)
    closes = pd.Series([101.0, 120.0, 99.0], index=days)
    res = led.reconcile(lambda t, start: closes, today=date(2026, 2, 1))
    assert res["outcomes_added"] == 3
    assert led.reconcile(lambda t, start: closes, today=date(2026, 2, 1))["outcomes_added"] == 0
    rec = led.records()
    assert len(rec) == 1 and rec.horizon == 5
    assert np.isnan(rec.actual[0, 3:]).all()
    assert bool(rec.meta["r_news_positive"][0]) and bool(rec.meta["r_high_vix"][0])
    s = led.summary()
    assert s["forecasts"] == 1 and s["steps_scored"] == 3
    assert s["by_model"][0]["coverage"] == pytest.approx(66.7, abs=0.1)  # 120 is outside the band


def test_ledger_pads_mixed_horizons(tmp_path):
    led = Ledger(tmp_path / "l.sqlite")
    for h in (3, 6):
        m = np.full(h, 50.0)
        led.record("B", "naive", "2026-01-02", 50.0, m, m * 0.9, m * 1.1)
    closes = pd.Series(np.full(6, 50.0), index=pd.bdate_range("2026-01-05", periods=6))
    led.reconcile(lambda t, s: closes, today=date(2026, 3, 1))
    rec = led.records()
    assert rec.horizon == 6
    assert rec.unit_scores()["steps_known"].tolist() == [3, 6]


# ------------------------------------------------------------------ champion
def test_champion_roundtrip_and_build():
    assert load_champion().version == 0
    from app.models import FactorLstmForecaster

    assert type(load_champion().build(20)) is FactorLstmForecaster
    corr = ErrorCorrector.fit(synthetic(true_sd=0.08), CorrectorSettings(enabled=True))
    ch = Champion(version=2, config=Config(model={**Config().model, **TINY}, groups=["price", "market"]), corrector=corr.to_dict(), horizon=20)
    save_champion(ch)
    back = load_champion()
    assert back.tag == "v2.0" and back.config.groups == ["price", "market"]
    assert back.config.diff(Config()) and "drop rates factors" in back.config.diff(Config())
    m = back.build(20)
    assert isinstance(m, CorrectedForecaster)


def test_corrected_forecaster_uses_kept_groups_and_corrects(feature_set):
    corr = ErrorCorrector.fit(synthetic(H=20, true_sd=0.08), CorrectorSettings(enabled=True))
    ch = Champion(version=1, config=Config(model={**Config().model, **TINY}, groups=["price", "market"]), corrector=corr.to_dict(), horizon=20)
    m = ch.build(20).fit(feature_set.frame, feature_set.groups)
    assert set(m.groups) == {"price", "market"}
    assert m.corrector_applies and "error corrector" in m.describe()
    raw = m.base.predict(20)
    fc = m.predict(20)
    assert (fc.upper - fc.lower > raw.upper - raw.lower).all()
    assert isinstance(m.shrink, float)  # base attributes still reachable


# ---------------------------------------------------------------- proposals
def test_apply_op_variants():
    rng = random.Random(0)
    cfg = Config()
    assert apply_op(cfg, "drop_group:rates", rng).groups == ["earnings", "fundamentals", "market", "price", "volume"]
    assert apply_op(cfg, "drop_group:price", rng) is None
    assert apply_op(cfg, "add_group:rates", rng) is None
    assert apply_op(cfg, "corrector_scale", rng).corrector.enabled
    assert apply_op(cfg, "corrector_off", rng) is None
    assert apply_op(cfg, "tune:hidden", rng).model["hidden"] in (16, 64)
    assert apply_op(cfg.with_(groups=["price"]), "add_group:market", rng).groups == ["market", "price"]


def test_propose_prioritises_findings_but_keeps_exploration_slot():
    findings = [
        {"suggest": "drop_group:rates", "message": "rates useless", "t": 0.5},
        {"suggest": "corrector_scale", "message": "band too narrow", "t": 4.0},
        {"suggest": "drop_group:volume", "message": "volume useless", "t": 0.2},
    ]
    props = propose(Config(), findings, {}, set(), 3, random.Random(1))
    assert len(props) == 3
    assert props[0]["op"] == "corrector_scale"  # strongest evidence first
    assert props[-1]["reason"].startswith("exploration")
    tried = {p["config"].hash() for p in props}
    again = propose(Config(), findings, {}, tried, 3, random.Random(1))
    assert not tried & {p["config"].hash() for p in again}  # never re-tests a configuration


def test_paired_sign():
    a = synthetic(true_sd=0.08, band_sd=0.05)
    b = ErrorCorrector.fit(a, CorrectorSettings(enabled=True)).apply(a)
    res = paired(a, b, np.ones(len(a), bool), overlap=2)
    assert res["improvement_pct"] > 0 and res["t"] > 2


# ------------------------------------------------------- walk-forward + loop
@pytest.fixture
def datasets(ohlcv, market_frame, earnings_frame):
    out = []
    for name, k in (("TEST", 1.0), ("TEST2", 0.5)):
        p = ohlcv.copy()
        p["close"] = p["close"] * k
        out.append(Dataset(name, p, build_features(p, market_frame, earnings_frame)))
    return out


def test_origin_rows():
    assert origin_rows(100, 10, 3, 5) == [79, 84, 89]
    assert origin_rows(20, 10, 5, 5) == [4, 9]


def test_walkforward_records_and_cache(datasets):
    cfg = Config(model={**Config().model, **TINY})
    rec, imp = walkforward(datasets, cfg, horizon=10, n_origins=3, step=10, workers=1)
    assert len(rec) == 6 and rec.horizon == 10
    assert not np.isnan(rec.actual).any()
    assert (rec.meta["end"] > rec.meta["origin"]).all()
    assert {"ticker", "origin", "signal_weight", "market"} <= set(imp.columns)
    rec2, _ = walkforward(datasets, cfg, horizon=10, n_origins=3, step=10, workers=1)  # cached
    np.testing.assert_array_equal(rec.mean, rec2.mean)
    nv = naive_records(datasets, horizon=10, n_origins=3, step=10)
    assert len(nv) == 6
    pd.testing.assert_series_equal(nv.meta["origin"], rec.meta["origin"])


def test_loop_iteration_end_to_end(datasets, isolated_improve_dir, monkeypatch):
    monkeypatch.setattr(loop_mod, "MIN_HOLDOUT_COVERAGE", 0.0)
    save_champion(Champion(config=Config(model={**Config().model, **TINY})))
    lp = ImprovementLoop(horizon=10, n_origins=6, step=5, challengers=2, workers=1, datasets=datasets, log=lambda *a: None)
    e1 = lp.iteration()
    assert e1["iteration"] == 1 and len(e1["challengers"]) == 2
    assert {"search", "holdout"} <= set(e1["champion_scores"])
    for c in e1["challengers"]:
        assert c["change"] and isinstance(c["passed"], bool)
    e2 = lp.iteration()
    assert e2["iteration"] == 2
    # second iteration never re-tests the first one's challengers against the same champion
    if not e1["promoted"]:
        assert not {json.dumps(c["config"], sort_keys=True) for c in e1["challengers"]} & {
            json.dumps(c["config"], sort_keys=True) for c in e2["challengers"]
        }
    hist = loop_mod.load_history()
    assert [h["iteration"] for h in hist] == [1, 2]
    state = json.loads((isolated_improve_dir / "state.json").read_text())
    assert sum(t for _, t in state["op_stats"].values()) == 4
    assert load_champion().scores["as_of"]
