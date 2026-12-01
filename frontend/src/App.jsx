import { useEffect, useRef, useState } from "react";
import { addToWatchlist, fetchContext, fetchImprovement, fetchPrediction, fetchWatchlist, removeFromWatchlist } from "./api.js";
import { useTheme } from "./useTheme.js";
import SearchBox from "./components/SearchBox.jsx";
import Settings from "./components/Settings.jsx";
import Summary from "./components/Summary.jsx";
import PriceChart from "./components/PriceChart.jsx";
import Metrics from "./components/Metrics.jsx";
import ForecastTable from "./components/ForecastTable.jsx";
import FactorsPanel from "./components/FactorsPanel.jsx";
import ContextPanel from "./components/ContextPanel.jsx";
import ImprovementPanel from "./components/ImprovementPanel.jsx";
import Watchlist from "./components/Watchlist.jsx";
import TrackChart from "./components/TrackChart.jsx";

const QUICK = [
  { symbol: "AAPL", name: "Apple" },
  { symbol: "TSLA", name: "Tesla" },
  { symbol: "MSFT", name: "Microsoft" },
  { symbol: "NVDA", name: "NVIDIA" },
  { symbol: "AMZN", name: "Amazon" },
  { symbol: "KO", name: "Coca-Cola" },
  { symbol: "JPM", name: "JPMorgan" },
  { symbol: "XOM", name: "Exxon Mobil" },
];

const TABS = [
  { id: "forecast", label: "Forecast" },
  { id: "actual", label: "Forecasts vs. actual" },
  { id: "company", label: "Company & news" },
  { id: "why", label: "Why this forecast" },
  { id: "record", label: "Track record" },
];

const DEFAULTS = { model: "factor_lstm", days: 30, years: 5 };

function loadRecent() {
  try {
    return JSON.parse(localStorage.getItem("recent") || "[]").slice(0, 6);
  } catch {
    return [];
  }
}

export default function App() {
  const [themePref, theme, setThemePref] = useTheme();
  const [company, setCompany] = useState(null); // { symbol, name, exchange }
  const [form, setForm] = useState(DEFAULTS);
  const [applied, setApplied] = useState(DEFAULTS);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [context, setContext] = useState({ ticker: null, data: null, error: "" });
  const [improvement, setImprovement] = useState({ data: null, error: "" });
  const [tab, setTab] = useState("forecast");
  const [recent, setRecent] = useState(loadRecent);
  const req = useRef(0);
  const [watch, setWatch] = useState({ items: [], loading: true, error: "", adding: false });

  const loadWatchlist = () =>
    fetchWatchlist()
      .then((d) => setWatch((w) => ({ ...w, items: d.items, loading: false, error: "" })))
      .catch((err) => setWatch((w) => ({ ...w, loading: false, error: `Couldn't load the watchlist: ${err.message}` })));

  async function watchAdd(c) {
    setWatch((w) => ({ ...w, adding: true, error: "" }));
    try {
      const item = await addToWatchlist(c.symbol, c.name || "");
      setWatch((w) => ({
        ...w,
        adding: false,
        items: w.items.some((i) => i.symbol === item.symbol) ? w.items : [...w.items, item],
      }));
    } catch (err) {
      setWatch((w) => ({ ...w, adding: false, error: `Couldn't add ${c.symbol.toUpperCase()}: ${err.message}` }));
    }
  }

  async function watchRemove(symbol) {
    const before = watch.items;
    setWatch((w) => ({ ...w, items: w.items.filter((i) => i.symbol !== symbol) })); // optimistic
    try {
      await removeFromWatchlist(symbol);
    } catch (err) {
      setWatch((w) => ({ ...w, items: before, error: `Couldn't remove ${symbol}: ${err.message}` }));
    }
  }

  const loadImprovement = () =>
    fetchImprovement()
      .then((data) => setImprovement({ data, error: "" }))
      .catch((err) => setImprovement((s) => ({ ...s, error: s.data ? "" : err.message })));

  useEffect(() => {
    loadImprovement();
    loadWatchlist();
  }, []);

  function remember(c) {
    const next = [c, ...recent.filter((r) => r.symbol !== c.symbol)].slice(0, 6);
    setRecent(next);
    try {
      localStorage.setItem("recent", JSON.stringify(next));
    } catch {
      /* private mode: recent list just isn't kept */
    }
  }

  async function run(c, settings = form) {
    const ticker = c.symbol.toUpperCase();
    const id = ++req.current;
    setCompany(c);
    setLoading(true);
    setError("");
    if (context.ticker !== ticker) {
      setContext({ ticker, data: null, error: "" });
      fetchContext(ticker)
        .then((data) => setContext((s) => (s.ticker === ticker ? { ...s, data } : s)))
        .catch((err) => setContext((s) => (s.ticker === ticker ? { ...s, error: err.message } : s)));
    }
    try {
      const data = await fetchPrediction({ ...settings, ticker });
      if (id !== req.current) return;
      setResult(data);
      setApplied(settings);
      remember({ symbol: ticker, name: c.name || "" });
      loadImprovement(); // the forecast was just added to the live ledger
    } catch (err) {
      if (id === req.current) setError(err.message);
    } finally {
      if (id === req.current) setLoading(false);
    }
  }

  const dirty = JSON.stringify(form) !== JSON.stringify(applied);
  const showing = result && company && result.ticker === company.symbol.toUpperCase();
  const home = () => {
    setResult(null);
    setCompany(null);
    setError("");
  };

  return (
    <div className="app">
      <header className="topbar">
        <button type="button" className="brand" onClick={home} aria-label="Market Prediction home">
          <svg viewBox="0 0 32 32" aria-hidden="true">
            <rect width="32" height="32" rx="8" fill="var(--accent)" />
            <path d="M7 21l6-6 4 4 8-9" fill="none" stroke="#fff" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <span>Market Prediction</span>
        </button>
        {(result || loading || error) && (
          <button type="button" className="nav-link" onClick={home}>
            Watchlist{watch.items.length ? <span className="badge">{watch.items.length}</span> : null}
          </button>
        )}
        {(result || loading || error) && (
          <div className="topbar-search">
            <SearchBox size="compact" onSelect={(c) => run(c)} loading={loading} initial={company?.symbol || ""} />
          </div>
        )}
        <div className="theme-switch" role="group" aria-label="Color theme">
          {["light", "system", "dark"].map((t) => (
            <button key={t} type="button" className={themePref === t ? "active" : ""} aria-pressed={themePref === t} onClick={() => setThemePref(t)}>
              {t[0].toUpperCase() + t.slice(1)}
            </button>
          ))}
        </div>
      </header>

      {!result && !loading && !error && (
        <section className="hero">
          <h1>Forecast any stock</h1>
          <p className="hero-sub">
            Type a company name or ticker. You'll get a price forecast with an honest range, the company's fundamentals
            and news, and a record of how well past forecasts matched reality.
          </p>
          <SearchBox onSelect={(c) => run(c)} loading={loading} />
          <div className="chips" aria-label="Popular stocks">
            <span className="chips-label">Try</span>
            {QUICK.map((q) => (
              <button key={q.symbol} type="button" className="chip" onClick={() => run(q)}>
                {q.name} <span>{q.symbol}</span>
              </button>
            ))}
          </div>
          {recent.length > 0 && (
            <div className="chips" aria-label="Recent searches">
              <span className="chips-label">Recent</span>
              {recent.map((q) => (
                <button key={q.symbol} type="button" className="chip" onClick={() => run(q)}>
                  {q.name ? `${q.name} ` : ""}
                  <span>{q.symbol}</span>
                </button>
              ))}
            </div>
          )}
          {watch.items.length === 0 && !watch.loading && <ol className="how">
            <li>
              <strong>Search</strong>
              <span>Any listed company, ETF or index, by name or ticker.</span>
            </li>
            <li>
              <strong>Forecast</strong>
              <span>Price path for the coming weeks with a 95% range, from price, volume, market, rates and earnings data.</span>
            </li>
            <li>
              <strong>Check</strong>
              <span>Every forecast is scored against real prices later, and the model only changes when a fix proves itself.</span>
            </li>
          </ol>}
        </section>
      )}

      {!result && !loading && !error && (
        <Watchlist
          watch={watch}
          onAdd={watchAdd}
          onRemove={watchRemove}
          onOpen={(it) => run({ symbol: it.symbol, name: it.name })}
          onRefresh={loadWatchlist}
          theme={theme}
        />
      )}

      {error && (
        <div className="alert" role="alert">
          <strong>Couldn't get a forecast{company ? ` for ${company.symbol}` : ""}.</strong> {error}
        </div>
      )}

      {loading && !showing && (
        <section className="card summary skeleton" aria-busy="true">
          <div className="sk sk-title" />
          <div className="sk sk-line" />
          <p className="muted-text">
            Fetching {company?.name || company?.symbol} prices and training the model… the first forecast for a stock takes
            a few seconds.
          </p>
        </section>
      )}

      {showing && (
        <main className={loading ? "stale" : ""} aria-busy={loading}>
          <Summary
            data={result}
            company={{ ...company, ...(context.ticker === result.ticker ? context.data : {}) }}
            watched={watch.items.some((i) => i.symbol === result.ticker)}
            onToggleWatch={(on) =>
              on ? watchAdd({ symbol: result.ticker, name: company?.name || context.data?.fundamentals?.name || "" }) : watchRemove(result.ticker)
            }
          />
          <Settings form={form} setForm={setForm} dirty={dirty} onApply={() => run(company, form)} loading={loading} />

          <div className="tabs" role="tablist" aria-label="Forecast details">
            {TABS.map((t) => (
              <button
                key={t.id}
                role="tab"
                id={`tab-${t.id}`}
                aria-selected={tab === t.id}
                aria-controls={`panel-${t.id}`}
                tabIndex={tab === t.id ? 0 : -1}
                className={tab === t.id ? "active" : ""}
                onClick={() => setTab(t.id)}
                onKeyDown={(e) => {
                  const i = TABS.findIndex((x) => x.id === tab);
                  if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
                    const n = TABS[(i + (e.key === "ArrowRight" ? 1 : TABS.length - 1)) % TABS.length].id;
                    setTab(n);
                    document.getElementById(`tab-${n}`)?.focus();
                  }
                }}
              >
                {t.label}
              </button>
            ))}
          </div>

          <div role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`} className="tabpanel">
            {tab === "forecast" && (
              <>
                <PriceChart data={result} theme={theme} />
                <Metrics data={result} />
                <ForecastTable data={result} />
              </>
            )}
            {tab === "actual" && <TrackChart ticker={result.ticker} model={result.model} theme={theme} />}
            {tab === "company" && <ContextPanel context={context.ticker === result.ticker ? context : { data: null, error: "" }} />}
            {tab === "why" && <FactorsPanel data={result} />}
            {tab === "record" && <ImprovementPanel data={improvement.data} error={improvement.error} />}
          </div>
        </main>
      )}

      <footer className="disclaimer">
        <strong>Disclaimer:</strong> predictions are for educational purposes only and are not financial advice. Past
        prices do not predict future results.
      </footer>
    </div>
  );
}
