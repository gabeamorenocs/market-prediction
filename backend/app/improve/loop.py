"""The self-improvement loop (champion vs. challengers).

Each iteration:
  1. Score past live forecasts against actual prices (ledger reconcile).
  2. Re-run the current champion walk-forward on the latest data and compare
     every forecast with what actually happened.
  3. Diagnose the errors: overall bias and band calibration, by horizon, by
     market condition (VIX, volume, earnings, rates, market trend, news on live
     forecasts), by stock, which factor groups help, and data problems.
  4. Propose challengers: first the fixes the diagnosis points at, then
     exploration picked by how often each kind of change has paid off before
     (the loop learns which changes are worth trying -- the "recursive" part).
  5. Evaluate each challenger on the same forecast dates. The error corrector
     is always applied out-of-sample (only errors already known at the time).
  6. Promote a challenger only if it is significantly better on the older
     "search" dates AND still better on the newer "holdout" dates, with the
     95% band still covering >= 90% of outcomes. Otherwise keep the champion.
  7. Refit the champion's error corrector on all known errors and save it --
     the API serves the new champion immediately (its cache key changes).
  8. Log a fresh forecast for every watchlist stock, so the live track record
     keeps growing (these are scored by step 1 of later rounds).

    python -m app.improve.loop --iterations 3
    python -m app.improve.loop --every 24      # repeat daily, forever
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .champion import ALL_GROUPS, SEARCH_SPACE, Champion, Config, load_champion, save_champion
from .corrector import ErrorCorrector, walkforward_correct
from .diagnose import analyze_errors, data_quality, factor_findings
from .ledger import Ledger
from .paths import improve_dir
from .records import Records
from .walkforward import Dataset, load_datasets, naive_records, walkforward

DEFAULT_TICKERS = ["AAPL", "TSLA", "MSFT", "AMZN", "NVDA", "JPM", "XOM", "KO"]
MIN_HOLDOUT_COVERAGE = 90.0


# ------------------------------------------------------------------ scoring
def segments(rec: Records, holdout_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Older origins -> search set (used to choose); newest origins -> holdout (confirm)."""
    origins = np.sort(rec.meta["origin"].unique())
    cut = origins[int(len(origins) * (1 - holdout_frac))]
    o = rec.meta["origin"].to_numpy()
    return o < cut, o >= cut


def seg_scores(rec: Records, mask) -> dict:
    s = rec.unit_scores()[np.asarray(mask, bool)].dropna()
    if s.empty:
        return {}
    return {k: round(float(s[k].mean()), 3) for k in ("interval_score_pct", "coverage", "mape")}


def paired(champ: Records, chall: Records, mask, overlap: float) -> dict:
    """Challenger vs champion on identical forecasts. Positive improvement = challenger better.
    The t-statistic averages over stocks per forecast date and deflates for
    overlapping forecast windows."""
    a = champ.unit_scores()["interval_score_pct"].to_numpy()
    b = chall.unit_scores()["interval_score_pct"].to_numpy()
    m = np.asarray(mask, bool) & ~np.isnan(a) & ~np.isnan(b)
    if m.sum() < 4:
        return {"improvement_pct": 0.0, "t": 0.0, "n": int(m.sum())}
    d = pd.Series(a[m] - b[m]).groupby(champ.meta["origin"].to_numpy()[m]).mean().to_numpy()
    sd = d.std(ddof=1)
    se = sd / np.sqrt(max(len(d) / overlap, 1)) if sd > 0 else np.inf
    return {
        "improvement_pct": round(float((1 - b[m].mean() / a[m].mean()) * 100), 3),
        "t": round(float(d.mean() / se) if np.isfinite(se) else 0.0, 2),
        "n": int(m.sum()),
        **{f"challenger_{k}": v for k, v in seg_scores(chall, m).items()},
    }


# ---------------------------------------------------------------- proposals
def apply_op(cfg: Config, op: str, rng: random.Random) -> Config | None:
    """Return the mutated configuration, or None if ``op`` changes nothing."""
    c = cfg.corrector
    if op == "corrector_bias":
        new = replace(c, enabled=True, bias=True)
    elif op == "corrector_scale":
        new = replace(c, enabled=True, scale=True)
    elif op == "corrector_regimes":
        new = replace(c, enabled=True, regimes=True, bias=True, scale=True)
    elif op == "corrector_off":
        new = replace(c, enabled=False)
    elif op == "corrector_gate":
        if not c.enabled:
            return None
        new = replace(c, t_gate=rng.choice([g for g in (1.5, 2.0, 2.5, 3.0) if g != c.t_gate]))
    elif op.startswith("drop_group:") or op.startswith("add_group:"):
        g = op.split(":", 1)[1]
        groups = list(cfg.groups or ALL_GROUPS)
        if op.startswith("drop_group:"):
            if g == "price" or g not in groups:
                return None
            groups.remove(g)
        else:
            if g in groups:
                return None
            groups.append(g)
        groups = None if set(groups) >= set(ALL_GROUPS) else sorted(groups)
        return cfg.with_(groups=groups)
    elif op.startswith("tune:"):
        p = op.split(":", 1)[1]
        values = SEARCH_SPACE[p]
        cur = cfg.model.get(p)
        i = min(range(len(values)), key=lambda k: abs(values[k] - cur))
        options = [values[j] for j in (i - 1, i + 1) if 0 <= j < len(values) and values[j] != cur]
        if not options:
            return None
        return cfg.with_(model={**cfg.model, p: rng.choice(options)})
    else:
        return None
    return None if new == c else cfg.with_(corrector=new)


def all_ops() -> list[str]:
    return (
        ["corrector_bias", "corrector_scale", "corrector_regimes", "corrector_off", "corrector_gate"]
        + [f"drop_group:{g}" for g in ALL_GROUPS if g != "price"]
        + [f"add_group:{g}" for g in ALL_GROUPS if g != "price"]
        + [f"tune:{p}" for p in SEARCH_SPACE]
    )


def family(op: str) -> str:
    return op.split(":")[0] if op.startswith(("drop_group", "add_group")) else op


def propose(champ: Config, findings: list[dict], stats: dict, tried: set, k: int, rng: random.Random) -> list[dict]:
    """Up to ``k`` challengers: diagnosis-driven fixes first, then exploration
    sampled (Thompson sampling) by each kind of change's past success rate."""
    out, seen = [], set(tried)

    def add(op, reason):
        cfg = apply_op(champ, op, rng)
        if cfg is None or cfg.hash() in seen:
            return
        seen.add(cfg.hash())
        out.append({"op": op, "reason": reason, "config": cfg})

    # leave at least one slot for exploration so the loop can't get stuck on one idea
    for f in sorted((f for f in findings if f.get("suggest")), key=lambda f: -abs(f.get("t") or 0)):
        if len(out) >= max(1, k - 1):
            break
        add(f["suggest"], f["message"])
    ops = all_ops()
    draws = []
    for op in ops:
        wins, tries = stats.get(family(op), [0, 0])
        draws.append((rng.betavariate(1 + wins, 1 + tries - wins), op))
    for _, op in sorted(draws, reverse=True):
        if len(out) >= k:
            break
        add(op, "exploration (chosen by past success rate of this kind of change)")
    return out


# --------------------------------------------------------------------- loop
class ImprovementLoop:
    def __init__(
        self,
        tickers=None,
        years: float = 5,
        horizon: int = 30,
        n_origins: int = 40,
        step: int = 10,
        challengers: int = 3,
        holdout_frac: float = 0.4,
        t_gate: float = 2.0,
        workers: int | None = None,
        seed: int = 0,
        ledger: Ledger | None = None,
        datasets: list[Dataset] | None = None,
        log=print,
    ):
        self.tickers = [t.upper() for t in (tickers or DEFAULT_TICKERS)]
        self.years, self.horizon, self.n_origins, self.step = years, horizon, n_origins, step
        self.k, self.holdout_frac, self.t_gate, self.workers = challengers, holdout_frac, t_gate, workers
        self.rng = random.Random(seed)
        self.ledger = ledger
        self._datasets = datasets
        self.log = log
        self.overlap = max(horizon / step, 1.0)
        self.dir = improve_dir()

    # state ------------------------------------------------------------
    def _state(self) -> dict:
        p = self.dir / "state.json"
        return json.loads(p.read_text()) if p.exists() else {"iteration": 0, "op_stats": {}, "tried": {}}

    def _save_state(self, s: dict) -> None:
        (self.dir / "state.json").write_text(json.dumps(s, indent=1))

    def _append_history(self, entry: dict) -> None:
        with open(self.dir / "history.jsonl", "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def _evaluate(self, data, cfg: Config):
        raw, imp = walkforward(data, cfg, self.horizon, self.n_origins, self.step, self.workers)
        return walkforward_correct(raw, cfg.corrector), raw, imp

    # one round -------------------------------------------------------------
    def iteration(self) -> dict:
        t_start = time.time()
        state = self._state()
        state["iteration"] += 1
        it = state["iteration"]
        champ = load_champion()
        entry: dict = {"iteration": it, "started_at": datetime.now(timezone.utc).isoformat(), "champion_before": champ.tag}
        self.log(f"\n=== Iteration {it} — champion {champ.tag} ===")

        # 1) live forecasts vs. actual prices
        findings: list[dict] = []
        if self.ledger is not None:
            try:
                entry["reconcile"] = self.ledger.reconcile()
            except Exception as exc:  # network trouble must not stop the loop
                entry["reconcile"] = {"error": str(exc)}
            live = self.ledger.records(model="factor_lstm")
            entry["live"] = self.ledger.summary()
            for f in analyze_errors(live, divisor=3.0, t_gate=self.t_gate, min_n=10):
                f["source"] = "live"
                findings.append(f)
            self.log(f"Live ledger: {entry['live'].get('forecasts', 0)} forecasts, {entry['live'].get('steps_scored', 0)} days scored")

        # 2) data + data-quality checks
        if self._datasets is None:  # download once per run; every iteration sees the same data
            self._datasets, self._failed = load_datasets(self.tickers, self.years)
        data, failed = self._datasets, getattr(self, "_failed", {})
        issues = [i for d in data for i in data_quality(d.ticker, d.prices, d.features.frame)]
        bad = {i["ticker"] for i in issues if i["severity"] == "error"}
        data = [d for d in data if d.ticker not in bad]
        entry.update(data_issues=issues, excluded=sorted(bad) + sorted(failed), tickers=[d.ticker for d in data])
        for i in issues:
            self.log(f"  data {i['severity']}: {i['message']}")
        if len(data) < 2:
            raise RuntimeError(f"Not enough usable tickers (failed: {failed}, data errors: {sorted(bad)})")
        entry["data_end"] = max(d.features.frame.index[-1] for d in data).strftime("%Y-%m-%d")

        # 3) champion vs. reality
        champ_rec, champ_raw, champ_imp = self._evaluate(data, champ.config)
        naive = naive_records(data, self.horizon, self.n_origins, self.step)
        search, hold = segments(champ_rec, self.holdout_frac)
        entry["window"] = {
            "search": [str(champ_rec.meta["origin"][search].min().date()), str(champ_rec.meta["origin"][search].max().date())],
            "holdout": [str(champ_rec.meta["origin"][hold].min().date()), str(champ_rec.meta["origin"][hold].max().date())],
            "units": len(champ_rec),
        }
        entry["champion_scores"] = {"search": seg_scores(champ_rec, search), "holdout": seg_scores(champ_rec, hold)}
        entry["naive_scores"] = {"search": seg_scores(naive, search), "holdout": seg_scores(naive, hold)}
        self.log(
            f"Champion holdout: interval score {entry['champion_scores']['holdout'].get('interval_score_pct')}% "
            f"(random walk {entry['naive_scores']['holdout'].get('interval_score_pct')}%), "
            f"coverage {entry['champion_scores']['holdout'].get('coverage')}%"
        )

        # 4) diagnose
        findings += analyze_errors(champ_rec, t_gate=self.t_gate)
        used = list(champ.config.groups or ALL_GROUPS)
        imp_cols = [c for c in champ_imp.columns if c in ALL_GROUPS]
        findings += factor_findings(champ_imp[imp_cols], used, self.t_gate)
        entry["findings"] = findings
        entry["signal_weight_mean"] = round(float(champ_imp["signal_weight"].mean()), 3) if "signal_weight" in champ_imp else None
        for f in findings:
            if f.get("significant"):
                self.log(f"  finding: {f['message']} (t={f['t']})")

        # 5) challengers
        tried = set(state["tried"].get(champ.tag, []))
        props = propose(champ.config, findings, state["op_stats"], tried, self.k, self.rng)
        results, best = [], None
        for p in props:
            t0 = time.time()
            cfg = p["config"]
            rec, _, _ = self._evaluate(data, cfg)
            s, h = paired(champ_rec, rec, search, self.overlap), paired(champ_rec, rec, hold, self.overlap)
            passed = (
                s["t"] >= self.t_gate
                and s["improvement_pct"] > 0
                and h["improvement_pct"] > 0
                and h.get("challenger_coverage", 0) >= MIN_HOLDOUT_COVERAGE
            )
            r = {
                "op": p["op"],
                "reason": p["reason"],
                "change": cfg.diff(champ.config),
                "search": s,
                "holdout": h,
                "passed": passed,
                "seconds": round(time.time() - t0, 1),
                "config": cfg.to_dict(),
            }
            results.append(r)
            tried.add(cfg.hash())
            fam = family(p["op"])
            w, n = state["op_stats"].get(fam, [0, 0])
            state["op_stats"][fam] = [w + int(passed), n + 1]
            self.log(
                f"  challenger [{', '.join(r['change'])}]: search {s['improvement_pct']:+.2f}% (t={s['t']}), "
                f"holdout {h['improvement_pct']:+.2f}% -> {'PASS' if passed else 'reject'}"
            )
            if passed and (best is None or s["t"] > best[0]["search"]["t"]):
                best = (r, cfg, rec)
        state["tried"][champ.tag] = sorted(tried)
        entry["challengers"] = results

        # 6) promote, then 7) refit the corrector on every error known today
        if best is not None:
            r, cfg, rec = best
            new = Champion(
                version=champ.version + 1,
                revision=0,
                config=cfg,
                horizon=self.horizon,
                promoted_at=datetime.now(timezone.utc).isoformat(),
                change="; ".join(r["change"]) + f" — because: {r['reason']}",
            )
            champ_rec = rec
            self.log(f"PROMOTED -> {new.tag}: {new.change}")
        else:
            new = champ
            new.horizon = self.horizon
        old_corr = new.corrector
        fitted = ErrorCorrector.fit(walkforward(data, new.config, self.horizon, self.n_origins, self.step, self.workers)[0], new.config.corrector)
        new.corrector = fitted.to_dict() if fitted.active else None
        if best is None and new.corrector != old_corr:
            new.revision += 1
        s2, h2 = segments(champ_rec, self.holdout_frac)
        new.scores = {
            "search": seg_scores(champ_rec, s2),
            "holdout": seg_scores(champ_rec, h2),
            "naive_holdout": seg_scores(naive, h2),
            "as_of": entry["data_end"],
        }
        save_champion(new)
        entry.update(
            promoted=best is not None,
            champion_after=new.tag,
            corrector=fitted.describe(),
            seconds=round(time.time() - t_start, 1),
        )
        self._append_history(entry)
        self._save_state(state)
        self.log(f"Champion now {new.tag}. Iteration took {entry['seconds']:.0f}s.")
        return entry

    def run(self, iterations: int = 1) -> list[dict]:
        return [self.iteration() for _ in range(iterations)]


def load_history(limit: int = 20) -> list[dict]:
    p = improve_dir() / "history.jsonl"
    if not p.exists():
        return []
    lines = p.read_text().strip().splitlines()[-limit:]
    return [json.loads(l) for l in lines if l.strip()]


def forecast_watchlist(models=("factor_lstm", "naive"), days: int = 30, log=print) -> int:
    """Log a fresh forecast for every watched stock, so the live track record
    grows every day even when nobody opens the app. Returns forecasts logged."""
    from ..services.predictor import Predictor
    from ..services.watchlist import Watchlist

    symbols = Watchlist().symbols()
    if not symbols:
        return 0
    predictor, n = Predictor(ledger=Ledger()), 0
    for sym in symbols:
        for model in models:
            try:
                predictor.predict(sym, days=days, model_name=model)
                n += 1
            except Exception as exc:  # one bad symbol must not stop the round
                log(f"  watchlist {sym} ({model}) failed: {exc}")
    log(f"Logged {n} watchlist forecasts for {len(symbols)} stocks.")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickers", nargs="*", default=DEFAULT_TICKERS)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--challengers", type=int, default=3, help="challengers per iteration")
    ap.add_argument("--origins", type=int, default=40, help="past forecast dates per stock")
    ap.add_argument("--step", type=int, default=10, help="trading days between forecast dates")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--years", type=float, default=5)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=float, default=None, help="repeat every N hours, forever (Ctrl+C to stop)")
    ap.add_argument("--no-watchlist", action="store_true", help="don't log forecasts for watchlist stocks")
    a = ap.parse_args(argv)

    while True:
        loop = ImprovementLoop(
            a.tickers, a.years, a.horizon, a.origins, a.step, a.challengers,
            workers=a.workers, seed=a.seed + int(time.time()) % 10_000 if a.every else a.seed, ledger=Ledger(),
        )
        loop.run(a.iterations)
        if not a.no_watchlist:
            forecast_watchlist()
        if not a.every:
            break
        print(f"\nSleeping {a.every:g}h until the next round...", flush=True)
        time.sleep(a.every * 3600)


if __name__ == "__main__":
    main()
