import { useEffect, useMemo, useState } from "react";
import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { fetchTrack } from "../api.js";

// Same slots as the main chart: actual = history blue, forecasts = forecast orange.
const PALETTE = {
  light: { actual: "#2a78d6", pred: "#eb6834", grid: "#e4e3df", axis: "#6b6a66" },
  dark: { actual: "#3987e5", pred: "#d95926", grid: "#2e2e2c", axis: "#a3a29b" },
};

const money = (v) => (v == null ? "—" : `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`);
const pct = (v, d = 1) => (v == null ? "—" : `${v.toFixed(d)}%`);
const signed = (v) => (v == null ? "—" : `${v > 0 ? "+" : ""}${v.toFixed(1)}%`);
const shortDate = (d) => new Date(d + "T00:00:00").toLocaleDateString(undefined, { month: "short", year: "2-digit" });
const longDate = (d) => new Date(d + "T00:00:00").toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });

const cache = new Map(); // ticker|model -> response, for this page session

function TrackTooltip({ active, payload, label, segments }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  const seg = row.seg != null ? segments[row.seg] : null;
  return (
    <div className="tooltip">
      <div className="tooltip-date">{longDate(label)}</div>
      {row.close != null && (
        <div className="tooltip-row">
          <i className="swatch hist" /> Actual <b>{money(row.close)}</b>
        </div>
      )}
      {seg && row[`f${row.seg}`] != null && !row[`a${row.seg}`] && (
        <>
          <div className="tooltip-row">
            <i className={`swatch ${seg.live ? "pred-live" : "pred"}`} /> Forecast <b>{money(row[`f${row.seg}`])}</b>
          </div>
          <div className="tooltip-row muted">
            made {longDate(seg.origin)}
            {seg.live ? " (live)" : ""}
          </div>
          <div className="tooltip-row muted">
            95% range {money(row[`b${row.seg}`][0])} – {money(row[`b${row.seg}`][1])}
          </div>
          {row.close != null && (
            <div className="tooltip-row muted">
              Error <b>{signed((row[`f${row.seg}`] / row.close - 1) * 100)}</b>
            </div>
          )}
        </>
      )}
    </div>
  );
}

/** Past 30-day forecasts drawn over the prices that actually followed. */
export default function TrackChart({ ticker, model, theme, embedded = false, onSummary }) {
  const key = `${ticker}|${model}`;
  const [state, setState] = useState(() => (cache.has(key) ? { data: cache.get(key) } : { loading: true }));
  const [bands, setBands] = useState(true);
  const c = PALETTE[theme] || PALETTE.light;

  useEffect(() => {
    let stop = false;
    if (cache.has(key)) {
      setState({ data: cache.get(key) });
      return;
    }
    setState({ loading: true });
    fetchTrack(ticker, model)
      .then((data) => {
        cache.set(key, data);
        if (!stop) setState({ data });
      })
      .catch((err) => !stop && setState({ error: err.message }));
    return () => {
      stop = true;
    };
  }, [key, ticker, model]);

  const data = state.data;
  useEffect(() => {
    if (data && onSummary) onSummary(data.summary);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data]);

  const { rows, segments } = useMemo(() => {
    if (!data) return { rows: [], segments: [] };
    const segs = [
      ...data.backtest.map((s) => ({ ...s, live: false })),
      // the most recent few live forecasts: one per day (the longest, if several horizons were asked for)
      ...Object.values(
        data.live.reduce((acc, s) => {
          if (!acc[s.origin] || s.path.length > acc[s.origin].path.length) acc[s.origin] = s;
          return acc;
        }, {})
      )
        .slice(-3)
        .map((s) => ({ ...s, live: true })),
    ];
    const byDate = new Map(data.actual.map((a) => [a.date, { date: a.date, close: a.close }]));
    const get = (d) => {
      if (!byDate.has(d)) byDate.set(d, { date: d });
      return byDate.get(d);
    };
    segs.forEach((s, i) => {
      // start each forecast line at the price on the day it was made
      const o = get(s.origin);
      o[`f${i}`] = s.p0;
      o[`b${i}`] = [s.p0, s.p0];
      o[`a${i}`] = true; // the starting point, not a forecast
      for (const p of s.path) {
        const r = get(p.date);
        r[`f${i}`] = p.predicted;
        r[`b${i}`] = [p.lower, p.upper];
        if (r.close == null && p.actual != null) r.close = p.actual;
        r.seg = i;
      }
    });
    const rows = [...byDate.values()].sort((a, b) => (a.date < b.date ? -1 : 1));
    return { rows, segments: segs };
  }, [data]);

  const s = data?.summary;
  const better = s?.model && s?.random_walk ? s.model.mape < s.random_walk.mape : null;

  return (
    <section className={`${embedded ? "" : "card "}track`} aria-label={`${ticker} past forecasts compared with actual prices`}>
      <div className="chart-head">
        <div>
          <h3>{embedded ? `${ticker}: forecasts vs. actual prices` : "Forecasts vs. actual prices"}</h3>
          <p className="hint track-hint">
            Each orange line is a {data?.horizon_days || 30}-day forecast, made on the day it starts using only data
            available then. The blue line is what the price actually did.
          </p>
          <div className="legend" aria-hidden="true">
            <span><i className="swatch hist" /> Actual close</span>
            <span><i className="swatch pred" /> Past forecast (backtest)</span>
            {data?.live?.length > 0 && <span><i className="swatch pred-live" /> Live forecast</span>}
            {bands && <span><i className="swatch band" /> 95% range</span>}
          </div>
        </div>
        <label className="toggle">
          <input type="checkbox" checked={bands} onChange={(e) => setBands(e.target.checked)} /> Show ranges
        </label>
      </div>

      {state.loading && (
        <div className="track-loading">
          <span className="search-spinner" aria-hidden="true" /> Re-running the model on the past 12 months… this takes a few
          seconds the first time.
        </div>
      )}
      {state.error && <div className="alert">Couldn't build the comparison: {state.error}</div>}

      {data && (
        <>
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                <CartesianGrid stroke={c.grid} vertical={false} />
                <XAxis dataKey="date" tickFormatter={shortDate} minTickGap={48} tick={{ fill: c.axis, fontSize: 12 }} stroke={c.grid} />
                <YAxis
                  domain={["auto", "auto"]}
                  tickFormatter={(v) => `$${Math.round(v).toLocaleString()}`}
                  width={64}
                  tick={{ fill: c.axis, fontSize: 12 }}
                  stroke={c.grid}
                />
                <Tooltip content={<TrackTooltip segments={segments} />} cursor={{ stroke: c.axis, strokeDasharray: "3 3" }} />
                {bands &&
                  segments.map((sg, i) => (
                    <Area
                      key={`b${i}`}
                      dataKey={`b${i}`}
                      stroke="none"
                      fill={c.pred}
                      fillOpacity={sg.live ? 0.08 : 0.1}
                      isAnimationActive={false}
                      connectNulls={false}
                      activeDot={false}
                    />
                  ))}
                <Line dataKey="close" stroke={c.actual} strokeWidth={2} dot={false} isAnimationActive={false} connectNulls />
                {segments.map((sg, i) => (
                  <Line
                    key={`f${i}`}
                    dataKey={`f${i}`}
                    stroke={c.pred}
                    strokeWidth={sg.live ? 2.2 : 1.8}
                    strokeDasharray={sg.live ? undefined : "5 3"}
                    dot={false}
                    activeDot={false}
                    isAnimationActive={false}
                    connectNulls={false}
                  />
                ))}
              </ComposedChart>
            </ResponsiveContainer>
          </div>

          {s?.model && (
            <div className="stats track-stats">
              <div>
                <div className="stat-label">Average % error</div>
                <div className="stat-value">{pct(s.model.mape, 2)}</div>
                <div className="stat-hint">
                  "Price stays the same": {pct(s.random_walk.mape, 2)}
                  {better != null && (better ? " · this model was closer" : " · the simple guess was closer")}
                </div>
              </div>
              <div>
                <div className="stat-label">Actual inside the 95% range</div>
                <div className="stat-value">{pct(s.model.coverage, 0)}</div>
                <div className="stat-hint">of days · target ≈ 95%</div>
              </div>
              <div>
                <div className="stat-label">Direction right after 30 days</div>
                <div className="stat-value">{s.direction_calls ? pct(s.direction_hit_rate, 0) : "—"}</div>
                <div className="stat-hint">
                  {s.direction_calls ? `of ${s.direction_calls} forecasts that predicted a move` : "no forecast predicted a move"}
                </div>
              </div>
              <div>
                <div className="stat-label">Forecasts compared</div>
                <div className="stat-value">{s.forecasts}</div>
                <div className="stat-hint">
                  backtest{data.live.length ? ` + ${data.live.length} live (scored as prices arrive)` : ""}
                </div>
              </div>
            </div>
          )}

          <details className="sub">
            <summary className="sub-title">Each forecast in a table</summary>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Made on</th>
                    <th>Price then</th>
                    <th>Forecast ({data.horizon_days} days)</th>
                    <th>Actual</th>
                    <th>Error</th>
                    <th>Inside range?</th>
                  </tr>
                </thead>
                <tbody>
                  {[...segments].reverse().map((sg) => {
                    const last = sg.path[sg.path.length - 1];
                    const known = [...sg.path].reverse().find((p) => p.actual != null);
                    const end = last.actual != null ? last : null;
                    return (
                      <tr key={`${sg.live}-${sg.origin}`}>
                        <td>
                          {longDate(sg.origin)}
                          {sg.live && <span className="pill">live</span>}
                        </td>
                        <td>{money(sg.p0)}</td>
                        <td>{money(last.predicted)}</td>
                        <td>{end ? money(end.actual) : known ? `${money(known.actual)} so far` : "pending"}</td>
                        <td>{end ? signed((last.predicted / end.actual - 1) * 100) : "—"}</td>
                        <td>{end ? (end.actual >= last.lower && end.actual <= last.upper ? "Yes" : "No") : "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}
    </section>
  );
}
