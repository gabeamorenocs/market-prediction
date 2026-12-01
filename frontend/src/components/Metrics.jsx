const money = (v) => `$${Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

export default function Metrics({ data }) {
  const m = data.metadata;
  const trained = new Date(m.training_date).toLocaleString();

  return (
    <section className="card" aria-label="Model accuracy">
      <div className="section-head">
        <h3>How accurate was it recently?</h3>
        <span className="hint">The model was re-run as if the last {m.holdout_days} trading days hadn't happened yet</span>
      </div>
      <div className="stats">
        <Stat label="Typical error (RMSE)" value={money(m.rmse)} hint="In dollars; big misses count extra" />
        <Stat label="Average % error (MAPE)" value={`${m.mape.toFixed(2)}%`} hint="How far off the forecast line was, on average" />
        {m.band_coverage != null && (
          <Stat
            label="Days inside the range"
            value={`${Math.round(m.band_coverage)}%`}
            hint={`Share of the ${m.holdout_days} held-out days inside the ${Math.round(m.confidence_level * 100)}% band`}
          />
        )}
      </div>
      <dl className="meta">
        <div><dt>Model</dt><dd>{m.model_spec}</dd></div>
        <div><dt>Trained</dt><dd>{trained}{m.cache_hit ? " (cached)" : " (fresh)"}</dd></div>
        <div><dt>Training data</dt><dd>{m.training_points.toLocaleString()} days · {m.history_start} → {m.history_end}</dd></div>
      </dl>
    </section>
  );
}

function Stat({ label, value, hint }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      <div className="stat-hint">{hint}</div>
    </div>
  );
}
