export const MODELS = [
  { value: "factor_lstm", label: "Multi-factor (recommended)", hint: "Price, volume, market, rates, earnings" },
  { value: "lstm", label: "LSTM, price only", hint: "Neural network on past prices" },
  { value: "arima", label: "ARIMA", hint: "Classic statistical model" },
  { value: "naive", label: "Random walk", hint: "Baseline: price stays the same" },
];

/** Forecast settings. Changes apply when the user presses "Update forecast". */
export default function Settings({ form, setForm, dirty, onApply, loading }) {
  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.type === "range" ? Number(e.target.value) : e.target.value }));
  return (
    <div className="settings" role="group" aria-label="Forecast settings">
      <label className="field">
        <span>Model</span>
        <select value={form.model} onChange={set("model")}>
          {MODELS.map((m) => (
            <option key={m.value} value={m.value}>
              {m.label}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        <span>
          Forecast <output>{form.days} trading days</output>
        </span>
        <input type="range" min={5} max={120} step={1} value={form.days} onChange={set("days")} />
      </label>
      <label className="field">
        <span>
          History used <output>{form.years} {form.years === 1 ? "year" : "years"}</output>
        </span>
        <input type="range" min={1} max={10} step={1} value={form.years} onChange={set("years")} />
      </label>
      <button type="button" className={`secondary ${dirty ? "attention" : ""}`} onClick={onApply} disabled={loading || !dirty}>
        {loading ? "Updating…" : dirty ? "Update forecast" : "Up to date"}
      </button>
    </div>
  );
}
