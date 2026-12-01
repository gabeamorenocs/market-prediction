import { useEffect, useId, useRef, useState } from "react";
import { searchSymbols } from "../api.js";

const TICKER_RE = /^[A-Za-z0-9^][A-Za-z0-9.\-^=]{0,14}$/;

/** Company-name or ticker search with suggestions (ARIA combobox).
 *  Calls onSelect({ symbol, name, exchange, type }). */
export default function SearchBox({ onSelect, loading, size = "large", initial = "", buttonLabel = "Forecast", busyLabel = "Forecasting…", placeholder, clearOnSelect = false }) {
  const [text, setText] = useState(initial);
  const [results, setResults] = useState([]);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const [busy, setBusy] = useState(false);
  const [hint, setHint] = useState("");
  const seq = useRef(0);
  const listId = useId();
  const wrap = useRef(null);

  useEffect(() => setText(initial), [initial]);

  // debounced search-as-you-type
  useEffect(() => {
    const q = text.trim();
    setHint("");
    if (q.length < 1) {
      setResults([]);
      return;
    }
    const id = ++seq.current;
    const t = setTimeout(async () => {
      setBusy(true);
      try {
        const body = await searchSymbols(q);
        if (id === seq.current) {
          setResults(body.results);
          setActive(body.results.length ? 0 : -1);
        }
      } catch {
        if (id === seq.current) setResults([]);
      } finally {
        if (id === seq.current) setBusy(false);
      }
    }, 220);
    return () => clearTimeout(t);
  }, [text]);

  useEffect(() => {
    const close = (e) => wrap.current && !wrap.current.contains(e.target) && setOpen(false);
    document.addEventListener("pointerdown", close);
    return () => document.removeEventListener("pointerdown", close);
  }, []);

  function choose(r) {
    setText(clearOnSelect ? "" : r.symbol);
    setOpen(false);
    onSelect(r);
  }

  async function submit(e) {
    e.preventDefault();
    const q = text.trim();
    if (!q) return setHint("Type a company name like “Tesla” or a ticker like TSLA.");
    if (open && active >= 0 && results[active]) return choose(results[active]);
    // exact ticker typed? use it directly; otherwise take the best match
    const exact = results.find((r) => r.symbol.toLowerCase() === q.toLowerCase());
    if (exact) return choose(exact);
    let list = results;
    if (!list.length) {
      try {
        list = (await searchSymbols(q)).results;
      } catch {
        list = [];
      }
    }
    if (list.length) return choose(list[0]);
    if (TICKER_RE.test(q)) return choose({ symbol: q.toUpperCase(), name: "" });
    setHint(`No company or ticker found for “${q}”.`);
  }

  function onKey(e) {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setOpen(true);
      setActive((a) => Math.min(results.length - 1, a + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((a) => Math.max(0, a - 1));
    } else if (e.key === "Escape") {
      setOpen(false);
    }
  }

  const showList = open && text.trim() && (results.length > 0 || !busy);

  return (
    <form className={`search search-${size}`} onSubmit={submit} ref={wrap} role="search">
      <div className="search-field">
        <svg className="search-icon" viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="11" cy="11" r="7" fill="none" stroke="currentColor" strokeWidth="2" />
          <path d="M20 20l-4.2-4.2" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
        </svg>
        <input
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            setOpen(true);
          }}
          onFocus={() => setOpen(true)}
          onKeyDown={onKey}
          placeholder={placeholder || (size === "large" ? "Company name or ticker, e.g. Tesla or NVDA" : "Search another stock")}
          aria-label="Company name or ticker"
          role="combobox"
          aria-expanded={!!showList}
          aria-controls={listId}
          aria-autocomplete="list"
          aria-activedescendant={showList && active >= 0 ? `${listId}-${active}` : undefined}
          autoComplete="off"
          spellCheck={false}
          maxLength={60}
        />
        {busy && <span className="search-spinner" aria-hidden="true" />}
        <button className="primary" type="submit" disabled={loading}>
          {loading ? busyLabel : buttonLabel}
        </button>
      </div>

      {showList && (
        <ul className="suggestions" id={listId} role="listbox" aria-label="Matching companies">
          {results.length === 0 ? (
            <li className="suggestion-empty">No matches yet — keep typing, or press Enter to try it as a ticker.</li>
          ) : (
            results.map((r, i) => (
              <li
                key={r.symbol}
                id={`${listId}-${i}`}
                role="option"
                aria-selected={i === active}
                className={i === active ? "active" : ""}
                onPointerDown={(e) => {
                  e.preventDefault();
                  choose(r);
                }}
                onPointerEnter={() => setActive(i)}
              >
                <span className="sugg-symbol">{r.symbol}</span>
                <span className="sugg-name">{r.name}</span>
                <span className="sugg-meta">
                  {r.exchange}
                  {r.type !== "Stock" && <span className="pill">{r.type}</span>}
                </span>
              </li>
            ))
          )}
        </ul>
      )}
      {hint && (
        <p className="search-hint" role="alert">
          {hint}
        </p>
      )}
    </form>
  );
}
