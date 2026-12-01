/** Which factor groups fed the model, how much each one helped on held-out data,
 *  and which ones were unavailable (and why). */
const fmt = (v) => (v == null ? "—" : `${v > 0 ? "+" : ""}${v.toFixed(2)}%`);

export default function FactorsPanel({ data }) {
  const { used = [], unavailable = [] } = data.metadata.factors || {};
  const priceOnly = data.model !== "factor_lstm";
  const max = Math.max(1, ...used.map((f) => f.importance ?? 0));

  return (
    <section className="card factors" aria-label="Factors used by the model">
      <div className="section-head">
        <h3>Factors used</h3>
        {!priceOnly && (
          <span className="hint">
            Importance = how much worse the held-out 95% forecast range gets when that factor is scrambled
          </span>
        )}
      </div>

      {!priceOnly && data.metadata.forecast_parts && (
        <dl className="parts">
          <div>
            <dt>Expected return for its market risk</dt>
            <dd>{fmt(data.metadata.forecast_parts.drift_pct)}</dd>
          </div>
          <div>
            <dt>Factor signal used</dt>
            <dd>{fmt(data.metadata.forecast_parts.signal_pct)}</dd>
          </div>
          <div className="total">
            <dt>Forecast change ({data.horizon_days} trading days)</dt>
            <dd>{fmt(data.metadata.predicted_change_pct)}</dd>
          </div>
          <div className="aside">
            <dt>Factors' raw view (before the significance test)</dt>
            <dd>{fmt(data.metadata.forecast_parts.raw_signal_pct)}</dd>
          </div>
        </dl>
      )}

      {!priceOnly && data.metadata.signal_weight != null && (
        <p className={`signal-note ${data.metadata.signal_weight > 0 ? "has-signal" : ""}`}>
          <strong>Directional signal weight: {data.metadata.signal_weight.toFixed(2)}</strong>{" "}
          {data.metadata.signal_weight > 0
            ? "— on held-out data the factors predicted direction better than chance, so the forecast line leans on them by this weight (1 = fully)."
            : "— on held-out data the factors did not predict direction better than chance, so their view is left out and the forecast follows only the expected return for the stock's market risk. The factors still widen the band when conditions are riskier (e.g. high VIX or earnings due)."}
        </p>
      )}

      {!priceOnly && data.metadata.improvement && (
        <p className="champion-line">
          Model settings from self-improvement champion <strong>{data.metadata.improvement.champion}</strong>
          {data.metadata.improvement.corrector_applied
            ? `, with error corrections learned from past mistakes: ${data.metadata.improvement.corrector.join("; ")}.`
            : "."}
        </p>
      )}

      {priceOnly ? (
        <p className="muted-text">
          {data.metadata.model_label} uses <strong>closing-price history only</strong>. Choose{" "}
          <em>Multi-factor LSTM</em> to add trading volume, the S&amp;P 500 and VIX, interest rates, the earnings
          cycle and fundamentals.
        </p>
      ) : (
        <ul className="factor-list">
          {[...used]
            .sort((a, b) => (b.importance ?? 0) - (a.importance ?? 0))
            .map((f) => {
              const v = f.importance ?? 0;
              const helpful = v > 0.5;
              return (
                <li key={f.group}>
                  <div className="factor-name">
                    {f.label}
                    <span className="factor-features">{f.features.join(", ")}</span>
                  </div>
                  <div className="factor-bar-track" aria-hidden="true">
                    {helpful && <div className="factor-bar" style={{ width: `${(v / max) * 100}%` }} />}
                  </div>
                  <div className={`factor-value ${helpful ? "" : "muted"}`}>
                    {helpful ? `+${v.toFixed(1)}%` : "no measurable help"}
                  </div>
                </li>
              );
            })}
        </ul>
      )}

      {unavailable.length > 0 && (
        <div className="unavailable">
          <div className="unavailable-title">Not used</div>
          <ul>
            {unavailable.map((u) => (
              <li key={u.group}>
                <strong>{u.label}:</strong> {u.reason}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
