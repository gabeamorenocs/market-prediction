/** State of the self-improvement loop: current champion, how it scores against
 *  reality, what the error analysis found, what each iteration tried, and the
 *  live track record of forecasts served by this app. */

const pct = (v, d = 2) => (v == null ? "—" : `${v.toFixed(d)}%`);
const signed = (v) => (v == null ? "—" : `${v > 0 ? "+" : ""}${v.toFixed(2)}%`);
const day = (s) => (s ? s.slice(0, 10) : "—");

export default function ImprovementPanel({ data, error }) {
  if (error) {
    return (
      <section className="card improve" aria-label="Self-improvement loop">
        <h3>Self-improvement loop</h3>
        <p className="muted-text">Couldn't load the loop's status: {error}</p>
      </section>
    );
  }
  if (!data) return null;
  const { champion, history = [], live = {} } = data;
  const last = history[history.length - 1];
  const hold = champion.scores?.holdout || {};
  const naive = champion.scores?.naive_holdout || {};
  const findings = (last?.findings || []).filter((f) => f.significant).slice(0, 8);
  const issues = last?.data_issues || [];
  const iterations = [...history].reverse();

  return (
    <section className="card improve" aria-label="Self-improvement loop">
      <div className="section-head">
        <h3>
          Self-improvement loop <span className="badge">champion {champion.tag}</span>
        </h3>
        <span className="hint">
          Compares past forecasts with actual prices, finds systematic errors, tries fixes, and keeps a fix only if it
          wins on data it wasn't chosen on
        </span>
      </div>

      {!history.length ? (
        <p className="muted-text">
          The loop hasn't run yet. Run <code>make improve</code> to start it (or <code>make improve-daily</code> to
          repeat it every day). The app keeps serving the current model in the meantime.
        </p>
      ) : (
        <>
          <p className="champion-change">
            <strong>{champion.version === 0 ? "Current model:" : `Promoted ${day(champion.promoted_at)}:`}</strong>{" "}
            {champion.change}
          </p>

          <div className="stats improve-stats">
            <div>
              <div className="stat-label">Interval score, newest dates</div>
              <div className="stat-value">{pct(hold.interval_score_pct)}</div>
              <div className="stat-hint">Random walk: {pct(naive.interval_score_pct)} · lower is better</div>
            </div>
            <div>
              <div className="stat-label">Price inside 95% range</div>
              <div className="stat-value">{pct(hold.coverage, 1)}</div>
              <div className="stat-hint">Target ≈ 95%</div>
            </div>
            <div>
              <div className="stat-label">Avg. % error</div>
              <div className="stat-value">{pct(hold.mape)}</div>
              <div className="stat-hint">Random walk: {pct(naive.mape)}</div>
            </div>
            <div>
              <div className="stat-label">Iterations · promotions</div>
              <div className="stat-value">
                {history.length} · {history.filter((h) => h.promoted).length}
              </div>
              <div className="stat-hint">Data through {champion.scores?.as_of || "—"}</div>
            </div>
          </div>

          {champion.corrector_rules?.length > 0 && (
            <div className="sub">
              <div className="sub-title">Error corrections learned from past mistakes</div>
              <ul className="plain">
                {champion.corrector_rules.map((r) => (
                  <li key={r}>{r}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="sub">
            <div className="sub-title">Latest error analysis</div>
            {findings.length ? (
              <ul className="findings">
                {findings.map((f) => (
                  <li key={`${f.source || "bt"}-${f.kind}-${f.key}`}>
                    <span className={`tag ${f.source === "live" ? "live" : ""}`}>{f.source === "live" ? "live" : "backtest"}</span>
                    {f.message}
                    <span className="muted"> (t = {f.t})</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="muted-text">No statistically significant systematic error found.</p>
            )}
            {issues.length > 0 && (
              <ul className="findings">
                {issues.map((i) => (
                  <li key={i.key}>
                    <span className={`tag ${i.severity === "error" ? "bad" : "warn"}`}>data</span>
                    {i.message}
                  </li>
                ))}
              </ul>
            )}
          </div>

          <details className="sub">
            <summary className="sub-title">What each iteration tried</summary>
            <div className="table-scroll">
              <table className="iter-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Change tried</th>
                    <th>Older dates</th>
                    <th>Newest dates</th>
                    <th>Result</th>
                  </tr>
                </thead>
                <tbody>
                  {iterations.flatMap((h) =>
                    (h.challengers || []).map((c, i) => (
                      <tr key={`${h.iteration}-${i}`}>
                        <td>{i === 0 ? h.iteration : ""}</td>
                        <td>
                          {c.change.join("; ")}
                          <span className="why">{c.reason}</span>
                        </td>
                        <td>
                          {signed(c.search.improvement_pct)} <span className="muted">t={c.search.t}</span>
                        </td>
                        <td>{signed(c.holdout.improvement_pct)}</td>
                        <td className={c.passed ? "pass" : "muted"}>{c.passed ? "Promoted" : "Rejected"}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
            <p className="context-note">
              % = change in interval score vs. the champion (positive = better). A change is promoted only if it is
              significantly better on the older dates (t ≥ 2) <em>and</em> still better on the newest dates.
            </p>
          </details>
        </>
      )}

      <div className="sub">
        <div className="sub-title">Live track record (forecasts made in this app)</div>
        {live.forecasts ? (
          <div className="table-scroll">
          <table className="live-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Forecasts</th>
                <th>Days scored</th>
                <th>Inside range</th>
                <th>Avg. % error</th>
              </tr>
            </thead>
            <tbody>
              {live.by_model.map((m) => (
                <tr key={m.model}>
                  <td>{m.model}</td>
                  <td>{m.forecasts}</td>
                  <td>{m.steps_scored}</td>
                  <td>{m.scored_units ? pct(m.coverage, 1) : "—"}</td>
                  <td>{m.scored_units ? pct(m.mape) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          </div>
        ) : (
          <p className="muted-text">No forecasts logged yet.</p>
        )}
        <p className="context-note">
          Every forecast is saved with the market conditions and news sentiment at the time. Once its dates pass, the
          loop (or <code>make reconcile</code>) fetches the real closing prices and scores it. This is the only fully
          honest test, and the only way news can be evaluated.
        </p>
      </div>
    </section>
  );
}
