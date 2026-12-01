import { Fragment, useEffect, useRef, useState } from "react";
import { fetchWatchForecast } from "../api.js";
import SearchBox from "./SearchBox.jsx";
import TrackChart from "./TrackChart.jsx";

const money = (v) => (v == null ? "—" : `$${Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`);
const shortDate = (s) => (s ? new Date(`${s}T12:00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "");

function Change({ value, title }) {
  if (value == null) return <span className="muted">—</span>;
  const flat = Math.abs(value) < 0.05;
  const dir = flat ? "flat" : value > 0 ? "up" : "down";
  return (
    <span className={`change ${dir}`} title={title}>
      <span aria-hidden="true">{flat ? "●" : value > 0 ? "▲" : "▼"}</span> {value > 0 ? "+" : ""}
      {value.toFixed(2)}%
    </span>
  );
}

/** 3-month price line. Single series, so no legend: the column header names it. */
function Sparkline({ values, start, symbol }) {
  if (!values?.length) return <span className="muted">—</span>;
  const w = 120;
  const h = 36;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const pts = values.map((v, i) => [(i / (values.length - 1)) * (w - 4) + 2, h - 3 - ((v - min) / span) * (h - 6)]);
  const d = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");
  const [lx, ly] = pts[pts.length - 1];
  return (
    <svg className="spark" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`${symbol} closing prices since ${shortDate(start)}: low ${money(min)}, high ${money(max)}`}>
      <title>{`Since ${shortDate(start)}: low ${money(min)}, high ${money(max)}`}</title>
      <path d={d} fill="none" stroke="var(--hist)" strokeWidth="1.6" strokeLinejoin="round" strokeLinecap="round" />
      <circle cx={lx} cy={ly} r="2.6" fill="var(--hist)" stroke="var(--surface)" strokeWidth="1.5" />
    </svg>
  );
}

/** Several stocks side by side: price, recent moves, the 30-day forecast with its
 *  range, and how this stock's past forecasts compared with real prices. */
export default function Watchlist({ watch, onAdd, onRemove, onOpen, onRefresh, theme }) {
  const [open, setOpen] = useState(() => new Set()); // symbols whose forecast-vs-actual chart is shown
  const [backtest, setBacktest] = useState({}); // symbol -> backtest summary, once its chart has loaded
  const toggle = (sym) =>
    setOpen((o) => {
      const n = new Set(o);
      n.has(sym) ? n.delete(sym) : n.add(sym);
      return n;
    });
  const { items, loading, error, adding } = watch;
  const [fc, setFc] = useState({}); // symbol -> { data } | { error } | { loading }
  const [nonce, setNonce] = useState(0); // bumped by Refresh
  const done = useRef({}); // finished results, readable inside the effect without re-running it
  const key = items.map((i) => i.symbol).join(",");

  // Load forecasts two at a time (a first forecast trains a model, which takes a few seconds).
  // If the list changes mid-way, the old run stops and a new one picks up whatever is missing.
  useEffect(() => {
    let stop = false;
    const todo = items.map((i) => i.symbol).filter((s) => !done.current[s]);
    if (!todo.length) return;
    setFc((m) => ({ ...m, ...Object.fromEntries(todo.map((s) => [s, { loading: true }])) }));
    const worker = async () => {
      while (todo.length && !stop) {
        const s = todo.shift();
        let res;
        try {
          res = { data: await fetchWatchForecast(s) };
        } catch (err) {
          res = { error: err.message };
        }
        if (stop) return;
        done.current[s] = res;
        setFc((m) => ({ ...m, [s]: res }));
      }
    };
    worker();
    worker();
    return () => {
      stop = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, nonce]);

  const refresh = () => {
    done.current = {};
    setFc({});
    setNonce((n) => n + 1);
    onRefresh();
  };

  return (
    <section className="card watchlist" aria-label="Watchlist">
      <div className="watch-head">
        <div>
          <h2>
            Watchlist <span className="badge">{items.length}</span>
          </h2>
          <p className="hint">
            30-day forecasts from the multi-factor model. Each stock is re-forecast daily by the improvement loop, and
            scored once the dates pass.
          </p>
        </div>
        <div className="watch-actions">
          <SearchBox
            size="compact"
            onSelect={onAdd}
            loading={adding}
            buttonLabel="Add"
            busyLabel="Adding…"
            placeholder="Add a company or ticker"
            clearOnSelect
          />
          <button type="button" className="secondary" onClick={refresh} disabled={loading || !items.length}>
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="alert" role="alert">
          {error}
        </div>
      )}

      {loading && !items.length ? (
        <p className="muted-text">Loading your watchlist…</p>
      ) : !items.length ? (
        <p className="muted-text watch-empty">
          Your watchlist is empty. Add stocks above, or use <strong>☆ Watch</strong> on any forecast, to follow several
          stocks side by side.
        </p>
      ) : (
        <div className="watch-table" role="table" aria-label="Watched stocks">
          <div className="watch-row watch-header" role="row">
            <span role="columnheader">Stock</span>
            <span role="columnheader">Last 3 months</span>
            <span role="columnheader" className="num">Last close</span>
            <span role="columnheader" className="num">Today</span>
            <span role="columnheader" className="num">1 month</span>
            <span role="columnheader" className="num">30-day forecast</span>
            <span role="columnheader" className="num">Likely range (95%)</span>
            <span role="columnheader" className="num">Past forecasts vs. actual</span>
            <span role="columnheader">
              <span className="sr-only">Actions</span>
            </span>
          </div>
          {items.map((it) => {
            const q = it.quote;
            const f = fc[it.symbol] || {};
            const d = f.data;
            const tr = d?.track_record;
            const bt = backtest[it.symbol];
            const isOpen = open.has(it.symbol);
            return (
              <Fragment key={it.symbol}>
              <div className={`watch-row ${isOpen ? "expanded" : ""}`} role="row">
                <span role="cell" className="w-stock">
                  <button type="button" className="link" onClick={() => onOpen(it)}>
                    <strong>{it.symbol}</strong>
                    <span className="w-name">{it.name || ""}</span>
                  </button>
                </span>
                <span role="cell" className="w-spark">
                  {q ? <Sparkline values={q.spark} start={q.spark_start} symbol={it.symbol} /> : <span className="muted">{it.error || "—"}</span>}
                </span>
                <span role="cell" className="num" data-label="Last close">
                  {money(q?.last)}
                  {q && <span className="w-sub">{shortDate(q.as_of)}</span>}
                </span>
                <span role="cell" className="num" data-label="Today">
                  <Change value={q?.change_1d_pct} title="Change since the previous close" />
                </span>
                <span role="cell" className="num" data-label="1 month">
                  <Change value={q?.change_1m_pct} title="Change over the last 21 trading days" />
                </span>
                <span role="cell" className="num" data-label="30-day forecast">
                  {f.loading ? (
                    <span className="w-loading">Training…</span>
                  ) : f.error ? (
                    <span className="muted" title={f.error}>Unavailable</span>
                  ) : d ? (
                    <>
                      {money(d.predicted)}
                      <span className="w-sub">
                        <Change value={d.change_pct} title={`Forecast for ${shortDate(d.date)}`} /> by {shortDate(d.date)}
                      </span>
                    </>
                  ) : (
                    "—"
                  )}
                </span>
                <span role="cell" className="num" data-label="Likely range">
                  {d ? (
                    <>
                      <span className="nowrap">{money(d.lower)} – {money(d.upper)}</span>
                      <span className="w-sub">±{(((d.upper - d.lower) / 2 / d.predicted) * 100).toFixed(0)}%</span>
                    </>
                  ) : (
                    "—"
                  )}
                </span>
                <span role="cell" className="num" data-label="Past forecasts">
                  {bt?.model ? (
                    <>
                      <span className="nowrap">{bt.model.mape.toFixed(1)}% error</span>
                      <span className="w-sub" title="Same dates, guessing the price stays the same">
                        simple guess {bt.random_walk.mape.toFixed(1)}%
                      </span>
                    </>
                  ) : tr?.scored_units ? (
                    <>
                      {tr.coverage.toFixed(0)}% in range
                      <span className="w-sub">
                        {tr.scored_units} scored · {tr.mape.toFixed(1)}% avg error
                      </span>
                    </>
                  ) : (
                    <button type="button" className="link-btn" onClick={() => toggle(it.symbol)}>
                      Check past
                    </button>
                  )}
                </span>
                <span role="cell" className="w-actions">
                  <button
                    type="button"
                    className={`secondary small ${isOpen ? "on" : ""}`}
                    onClick={() => toggle(it.symbol)}
                    aria-expanded={isOpen}
                    aria-controls={`track-${it.symbol}`}
                    title="Past forecasts compared with actual prices"
                  >
                    vs. actual <span aria-hidden="true">{isOpen ? "▴" : "▾"}</span>
                  </button>
                  <button type="button" className="secondary small" onClick={() => onOpen(it)}>
                    Open
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => onRemove(it.symbol)}
                    aria-label={`Remove ${it.symbol} from watchlist`}
                    title="Remove"
                  >
                    ×
                  </button>
                </span>
              </div>
              {isOpen && (
                <div className="watch-track" id={`track-${it.symbol}`} role="row">
                  <div role="cell">
                    <TrackChart
                      ticker={it.symbol}
                      model="factor_lstm"
                      theme={theme}
                      embedded
                      onSummary={(sum) => setBacktest((b) => (b[it.symbol] === sum ? b : { ...b, [it.symbol]: sum }))}
                    />
                  </div>
                </div>
              )}
              </Fragment>
            );
          })}
        </div>
      )}
    </section>
  );
}
