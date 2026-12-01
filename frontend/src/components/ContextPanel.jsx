const compact = (v) =>
  v == null ? null : `$${Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 2 }).format(v)}`;
const num = (v, d = 2) => (v == null ? null : Number(v).toFixed(d));
const pct = (v) => (v == null ? null : `${(v * 100).toFixed(1)}%`);
const when = (iso) => {
  if (!iso) return "";
  const hours = (Date.now() - new Date(iso).getTime()) / 36e5;
  if (hours < 1) return "just now";
  if (hours < 24) return `${Math.round(hours)}h ago`;
  return `${Math.round(hours / 24)}d ago`;
};

const SENTIMENT_ICON = { positive: "▲", negative: "▼", neutral: "●" };

function Sentiment({ value }) {
  if (!value) return null;
  return (
    <span className={`sentiment ${value}`}>
      <span aria-hidden="true">{SENTIMENT_ICON[value]}</span> {value}
    </span>
  );
}

/** Today's fundamentals, next earnings and recent headlines. Display-only. */
export default function ContextPanel({ context }) {
  const { data, error } = context;
  if (error) return <section className="card muted-text">Company context unavailable: {error}</section>;
  if (!data) return <section className="card muted-text">Loading fundamentals and news…</section>;

  const f = data.fundamentals || {};
  const rows = [
    ["Sector", f.sector && `${f.sector}${f.industry ? ` · ${f.industry}` : ""}`],
    ["Market cap", compact(f.market_cap)],
    ["P/E (trailing)", num(f.trailing_pe, 1)],
    ["P/E (forward)", num(f.forward_pe, 1)],
    ["Beta", num(f.beta)],
    ["Profit margin", pct(f.profit_margin)],
    ["Revenue growth (YoY)", pct(f.revenue_growth)],
    ["Dividend yield", f.dividend_yield != null ? `${num(f.dividend_yield)}%` : null],
    ["52-week range", f.low_52w != null && f.high_52w != null ? `$${num(f.low_52w)} – $${num(f.high_52w)}` : null],
    [
      "Next earnings",
      f.next_earnings && `${f.next_earnings}${f.next_eps_estimate != null ? ` · EPS est. $${num(f.next_eps_estimate)}` : ""}`,
    ],
  ].filter(([, v]) => v);

  const s = data.news_sentiment || {};

  return (
    <section className="card context" aria-label={`${data.ticker} fundamentals and news`}>
      <div className="context-grid">
        <div>
          <div className="section-head">
            <h3>Fundamentals{f.name ? ` · ${f.name}` : ""}</h3>
            <span className="hint">Today's values</span>
          </div>
          {rows.length ? (
            <dl className="kv">
              {rows.map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd>{v}</dd>
                </div>
              ))}
            </dl>
          ) : (
            <p className="muted-text">No fundamentals available for this symbol.</p>
          )}
        </div>

        <div>
          <div className="section-head">
            <h3>Recent news</h3>
            {s.count > 0 && (
              <span className="hint">
                Overall <Sentiment value={s.label} /> ({s.count} headlines)
              </span>
            )}
          </div>
          {data.news?.length ? (
            <ul className="news">
              {data.news.map((n, i) => (
                <li key={i}>
                  {n.url ? (
                    <a href={n.url} target="_blank" rel="noopener noreferrer">
                      {n.title}
                    </a>
                  ) : (
                    <span>{n.title}</span>
                  )}
                  <div className="news-meta">
                    <Sentiment value={n.sentiment} />
                    {n.publisher && <span>{n.publisher}</span>}
                    {n.published && <span>{when(n.published)}</span>}
                  </div>
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted-text">No recent headlines.</p>
          )}
        </div>
      </div>
      <p className="context-note">{data.note} Sentiment is a simple keyword score, not a trading signal.</p>
    </section>
  );
}
