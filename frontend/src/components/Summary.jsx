import { MODELS } from "./Settings.jsx";

const money = (v) => `$${Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const longDate = (s) => new Date(`${s}T12:00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });

/** The headline answer: who the company is, where the price is, and what the model expects. */
export default function Summary({ data, company, watched, onToggleWatch }) {
  const m = data.metadata;
  const end = data.predicted[data.predicted.length - 1];
  const change = m.predicted_change_pct;
  const flat = Math.abs(change) < 0.05;
  const dir = flat ? "flat" : change > 0 ? "up" : "down";
  const model = MODELS.find((x) => x.value === data.model);
  const f = company?.fundamentals || {};
  const name = company?.name || f.name || data.ticker;
  const meta = [data.ticker, company?.exchange || f.exchange, f.sector].filter(Boolean);

  return (
    <section className="card summary" aria-label={`${name} forecast summary`}>
      <div className="summary-top">
        <div className="summary-id">
          <h2>{name}</h2>
          <div className="summary-meta">{meta.join(" · ")}</div>
        </div>
        {onToggleWatch && (
          <button
            type="button"
            className={`watch-toggle ${watched ? "on" : ""}`}
            aria-pressed={!!watched}
            onClick={() => onToggleWatch(!watched)}
          >
            <span aria-hidden="true">{watched ? "★" : "☆"}</span> {watched ? "Watching" : "Watch"}
          </button>
        )}
      </div>

      <div className="summary-figures">
        <div className="figure">
          <div className="figure-label">Last close</div>
          <div className="figure-value">{money(m.last_close)}</div>
          <div className="figure-hint">{longDate(m.history_end)}</div>
        </div>
        <div className="figure">
          <div className="figure-label">Forecast for {longDate(end.date)}</div>
          <div className="figure-value">
            {money(end.predicted)}
            <span className={`change ${dir}`}>
              <span aria-hidden="true">{flat ? "●" : change > 0 ? "▲" : "▼"}</span> {change > 0 ? "+" : ""}
              {change.toFixed(2)}%
            </span>
          </div>
          <div className="figure-hint">{data.horizon_days} trading days ahead</div>
        </div>
        <div className="figure">
          <div className="figure-label">Likely range ({Math.round(m.confidence_level * 100)}%)</div>
          <div className="figure-value range">
            {money(end.lower)} – {money(end.upper)}
          </div>
          <div className="figure-hint">
            ±{(((end.upper - end.lower) / 2 / end.predicted) * 100).toFixed(0)}% around the forecast
          </div>
        </div>
      </div>

      <p className="summary-text">
        {m.forecast_parts ? (
          <ForecastWhy parts={m.forecast_parts} change={change} days={data.horizon_days} />
        ) : flat ? (
          <>
            The model sees <strong>no reliable signal of a move</strong>, so its best estimate is today's price.
          </>
        ) : (
          <>
            The model expects {data.ticker} to move <strong>{dir}</strong> by about {Math.abs(change).toFixed(1)}%.
          </>
        )}{" "}
        The range is built so the real price should land inside it about {Math.round(m.confidence_level * 100)}% of
        the time.{" "}
        <span className="muted">
          Model: {model?.label || m.model_label}
          {m.improvement ? ` · champion ${m.improvement.champion}` : ""}
        </span>
      </p>
    </section>
  );
}

const signed = (v, d = 1) => `${v > 0 ? "+" : ""}${v.toFixed(d)}%`;

/** Plain-English breakdown of the multi-factor forecast: expected return for the
 *  stock's market risk, plus whatever directional signal survived validation. */
function ForecastWhy({ parts: p, change, days }) {
  const usedSignal = Math.abs(p.signal_pct) >= 0.05;
  return (
    <>
      Forecast <strong>{signed(change)}</strong> over {days} trading days. Of that,{" "}
      <strong>{signed(p.drift_pct)}</strong> is the return investors expect for this stock's market risk (beta{" "}
      {p.beta_adjusted?.toFixed(2)} at a {p.risk_free_pct?.toFixed(1)}% T-bill rate ≈ {p.expected_annual_return_pct?.toFixed(1)}
      %/year).{" "}
      {usedSignal ? (
        <>
          The price, volume, market, rate and earnings factors add <strong>{signed(p.signal_pct)}</strong>.
        </>
      ) : (
        <>
          The factors' own view ({signed(p.raw_signal_pct)}) is left out, because it didn't beat chance on data the
          model hadn't seen.
        </>
      )}
    </>
  );
}
