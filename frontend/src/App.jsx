import { useCallback, useEffect, useState } from "react";
import { api } from "./api";

const FILTERS = [
  ["pending_review", "Pending"],
  ["approved", "Approved"],
  ["rejected", "Rejected"],
  ["", "All"],
];

function loadReviewer() {
  try {
    return localStorage.getItem("medimg.reviewer") ?? "";
  } catch {
    return "";
  }
}
function saveReviewer(v) {
  try {
    localStorage.setItem("medimg.reviewer", v);
  } catch {
    /* storage unavailable — keep in memory only */
  }
}

function Disclaimer({ model }) {
  return (
    <div className="disclaimer">
      ⚠️ FOR EDUCATION ONLY — NOT FOR CLINICAL USE. Not a medical device. AI output must never be used for diagnosis.
      {model && <span className="model"> Model: {model}</span>}
    </div>
  );
}

function StudyList({ items, selectedId, onSelect }) {
  if (!items.length) return <p className="muted">No studies. Upload with scripts/send_to_orthanc.py.</p>;
  return (
    <ul className="list">
      {items.map((p) => (
        <li key={p.id} className={p.id === selectedId ? "active" : ""} onClick={() => onSelect(p.id)}>
          <div className="row">
            <strong>#{p.id}</strong>
            <span className={`badge ${p.status}`}>{p.status.replace("_", " ")}</span>
          </div>
          <div className="muted small">
            {p.top_label} · {(p.top_score * 100).toFixed(0)}% · {p.modality}
          </div>
          <div className="muted small">{new Date(p.created_at).toLocaleString()}</div>
        </li>
      ))}
    </ul>
  );
}

function Viewer({ p }) {
  const [show, setShow] = useState(true);
  const [opacity, setOpacity] = useState(0.5);
  return (
    <div className="viewer">
      <div className="stage">
        <img src={api.url(p.image_url)} alt="scan" />
        {show && <img className="overlay" src={api.url(p.heatmap_url)} alt="Grad-CAM" style={{ opacity }} />}
      </div>
      <div className="controls">
        <label>
          <input type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} /> Grad-CAM overlay
          ({p.cam_label})
        </label>
        <label>
          Opacity
          <input type="range" min="0" max="1" step="0.05" value={opacity} onChange={(e) => setOpacity(+e.target.value)} />
        </label>
      </div>
      <p className="muted small">
        The heatmap shows which regions most increased the score for “{p.cam_label}”. It is not a lesion outline and
        can highlight shortcuts (text markers, tubes, borders).
      </p>
    </div>
  );
}

function Scores({ p }) {
  const rows = Object.entries(p.scores).sort((a, b) => b[1] - a[1]);
  return (
    <div className="panel">
      <h3>Model confidence</h3>
      {rows.map(([label, s]) => {
        const t = p.thresholds[label] ?? 0.5;
        const flagged = p.flagged.includes(label);
        return (
          <div key={label} className="score">
            <span className={flagged ? "flag" : ""}>{label}</span>
            <div className="bar">
              <div className="fill" style={{ width: `${s * 100}%` }} />
              <div className="thr" style={{ left: `${t * 100}%` }} title={`threshold ${t.toFixed(2)}`} />
            </div>
            <span className="pct">{(s * 100).toFixed(1)}%</span>
          </div>
        );
      })}
      <p className="muted small">Tick = per-class operating threshold chosen on validation data (Youden J).</p>
    </div>
  );
}

function Review({ p, onDone }) {
  const [reviewer, setReviewer] = useState(loadReviewer);
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);

  async function submit(action) {
    if (!reviewer.trim()) return setErr("Enter your name first.");
    setBusy(true);
    setErr(null);
    try {
      saveReviewer(reviewer);
      await api.review(p.id, { action, reviewer, comment: comment || null });
      setComment("");
      onDone();
    } catch (e) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="panel">
      <h3>Radiologist review</h3>
      <input placeholder="Reviewer name" value={reviewer} onChange={(e) => setReviewer(e.target.value)} />
      <textarea placeholder="Comment (optional)" value={comment} onChange={(e) => setComment(e.target.value)} />
      <div className="row">
        <button className="approve" disabled={busy} onClick={() => submit("approve")}>Approve</button>
        <button className="reject" disabled={busy} onClick={() => submit("reject")}>Reject</button>
      </div>
      {err && <p className="error">{err}</p>}
      <p className="muted small">Current status: {p.status}. Every decision is written to the append-only audit log.</p>
    </div>
  );
}

function AuditLog({ entries }) {
  return (
    <div className="panel audit">
      <h3>Audit log</h3>
      <table>
        <thead>
          <tr><th>Time (UTC)</th><th>Study</th><th>Action</th><th>Actor</th><th>Comment</th><th>Model</th></tr>
        </thead>
        <tbody>
          {entries.map((a) => (
            <tr key={a.id}>
              <td>{a.at.replace("T", " ").replace("+00:00", "")}</td>
              <td>{a.prediction_id ?? "—"}</td>
              <td>{a.action}</td>
              <td>{a.actor}</td>
              <td>{a.comment ?? ""}</td>
              <td className="small">{a.model_version}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [filter, setFilter] = useState("pending_review");
  const [items, setItems] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [selected, setSelected] = useState(null);
  const [audit, setAudit] = useState([]);
  const [error, setError] = useState(null);

  const refresh = useCallback(async () => {
    try {
      const [h, list, log] = await Promise.all([api.health(), api.list(filter), api.audit()]);
      setHealth(h);
      setItems(list);
      setAudit(log);
      setError(null);
    } catch (e) {
      setError(`API unreachable: ${e.message}`);
    }
  }, [filter]);

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 5000);
    return () => clearInterval(t);
  }, [refresh]);

  useEffect(() => {
    if (selectedId == null) return setSelected(null);
    api.get(selectedId).then(setSelected).catch((e) => setError(e.message));
  }, [selectedId, audit.length]);

  return (
    <div className="app">
      <Disclaimer model={health?.model_version} />
      <header>
        <h1>medimg · AI-assisted review</h1>
        <div className="row">
          {FILTERS.map(([v, label]) => (
            <button key={v} className={filter === v ? "tab active" : "tab"} onClick={() => setFilter(v)}>{label}</button>
          ))}
          <button className="tab" onClick={() => api.poll().then(refresh).catch((e) => setError(e.message))}>Poll Orthanc now</button>
        </div>
      </header>
      {error && <p className="error">{error}</p>}
      {health?.last_error && <p className="error">Worker: {health.last_error}</p>}
      <main>
        <aside><StudyList items={items} selectedId={selectedId} onSelect={setSelectedId} /></aside>
        {selected ? (
          <>
            <section><Viewer p={selected} /></section>
            <section className="side">
              <Scores p={selected} />
              <Review p={selected} onDone={refresh} />
            </section>
          </>
        ) : (
          <section className="muted placeholder">Select a study.</section>
        )}
      </main>
      <AuditLog entries={audit} />
    </div>
  );
}
