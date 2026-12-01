import { useMemo, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

// Categorical slots 1 & 2 of the reference palette, stepped per mode.
const PALETTE = {
  light: { hist: "#2a78d6", pred: "#eb6834", grid: "#e4e3df", axis: "#6b6a66", ref: "#9b9a95" },
  dark: { hist: "#3987e5", pred: "#d95926", grid: "#2e2e2c", axis: "#a3a29b", ref: "#6b6a66" },
};

const RANGES = [
  { key: "6M", months: 6 },
  { key: "1Y", months: 12 },
  { key: "2Y", months: 24 },
  { key: "All", months: null },
];

const money = (v) => (v == null ? "—" : `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`);
const shortDate = (d) => new Date(d + "T00:00:00").toLocaleDateString(undefined, { month: "short", year: "2-digit" });
const longDate = (d) => new Date(d + "T00:00:00").toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  const p = payload[0].payload;
  return (
    <div className="tooltip">
      <div className="tooltip-date">{longDate(label)}</div>
      {p.close != null && (
        <div className="tooltip-row">
          <i className="swatch hist" /> Close <b>{money(p.close)}</b>
        </div>
      )}
      {p.predicted != null && !p.isAnchor && (
        <>
          <div className="tooltip-row">
            <i className="swatch pred" /> Predicted <b>{money(p.predicted)}</b>
          </div>
          <div className="tooltip-row muted">
            95% range {money(p.band[0])} – {money(p.band[1])}
          </div>
        </>
      )}
    </div>
  );
}

export default function PriceChart({ data, theme }) {
  const [range, setRange] = useState("1Y");
  const c = PALETTE[theme] || PALETTE.light;
  const lastHist = data.historical[data.historical.length - 1];

  const rows = useMemo(() => {
    const months = RANGES.find((r) => r.key === range)?.months;
    let hist = data.historical;
    if (months) {
      const cutoff = new Date(lastHist.date + "T00:00:00");
      cutoff.setMonth(cutoff.getMonth() - months);
      const iso = cutoff.toISOString().slice(0, 10);
      hist = hist.filter((h) => h.date >= iso);
    }
    const out = hist.map((h) => ({ date: h.date, close: h.close }));
    // Anchor the forecast line and band to the last real close so they connect.
    out[out.length - 1] = { ...out[out.length - 1], predicted: lastHist.close, band: [lastHist.close, lastHist.close], isAnchor: true };
    for (const p of data.predicted) out.push({ date: p.date, predicted: p.predicted, band: [p.lower, p.upper] });
    return out;
  }, [data, range, lastHist]);

  const conf = Math.round((data.metadata.confidence_level || 0.95) * 100);

  return (
    <section className="card chart-card" aria-label={`${data.ticker} historical and predicted prices`}>
      <div className="chart-head">
        <div>
          <h2>
            {data.ticker} <span className="muted">· {data.metadata.model_label}</span>
          </h2>
          <div className="legend" aria-hidden="true">
            <span><i className="swatch hist" /> Historical close</span>
            <span><i className="swatch pred" /> Predicted ({data.horizon_days} days)</span>
            <span><i className="swatch band" /> {conf}% confidence band</span>
          </div>
        </div>
        <div className="segmented" role="group" aria-label="History range shown">
          {RANGES.map((r) => (
            <button key={r.key} type="button" className={range === r.key ? "active" : ""} aria-pressed={range === r.key} onClick={() => setRange(r.key)}>
              {r.key}
            </button>
          ))}
        </div>
      </div>

      <div className="chart-wrap">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
            <CartesianGrid stroke={c.grid} strokeDasharray="0" vertical={false} />
            <XAxis
              dataKey="date"
              tickFormatter={shortDate}
              minTickGap={48}
              tick={{ fill: c.axis, fontSize: 12 }}
              axisLine={{ stroke: c.grid }}
              tickLine={false}
            />
            <YAxis
              domain={["auto", "auto"]}
              tickFormatter={(v) => `$${Math.round(v)}`}
              tick={{ fill: c.axis, fontSize: 12 }}
              axisLine={false}
              tickLine={false}
              width={56}
            />
            <Tooltip content={<ChartTooltip />} cursor={{ stroke: c.ref, strokeWidth: 1 }} isAnimationActive={false} />
            <Area dataKey="band" stroke="none" fill={c.pred} fillOpacity={0.18} isAnimationActive={false} activeDot={false} />
            <ReferenceLine x={lastHist.date} stroke={c.ref} strokeDasharray="4 4" label={{ value: "Forecast →", position: "insideTopLeft", fill: c.axis, fontSize: 12 }} />
            <Line dataKey="close" stroke={c.hist} strokeWidth={2} dot={false} isAnimationActive={false} activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--surface)" }} />
            <Line dataKey="predicted" stroke={c.pred} strokeWidth={2} strokeDasharray="6 3" dot={false} isAnimationActive={false} activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--surface)" }} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
