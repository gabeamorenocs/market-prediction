const money = (v) => `$${Number(v).toFixed(2)}`;

export default function ForecastTable({ data }) {
  return (
    <details className="card table-card">
      <summary>Forecast values ({data.predicted.length} trading days)</summary>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Date</th>
              <th scope="col">Predicted</th>
              <th scope="col">Lower ({Math.round(data.metadata.confidence_level * 100)}%)</th>
              <th scope="col">Upper</th>
            </tr>
          </thead>
          <tbody>
            {data.predicted.map((p) => (
              <tr key={p.date}>
                <td>{p.date}</td>
                <td>{money(p.predicted)}</td>
                <td>{money(p.lower)}</td>
                <td>{money(p.upper)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
