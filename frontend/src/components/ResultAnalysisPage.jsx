import React, { useEffect, useState, useCallback } from 'react';
import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  BarChart,
  Bar,
  LineChart,
  Line,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import { AlertTriangle, BarChart3, Filter, RefreshCw, Search } from 'lucide-react';
import { api, formatTime, getClassBadge, scoreColor } from '../services/api';

const PIE_COLORS = {
  BENIGN: '#10b981',
  SUSPICIOUS: '#f59e0b',
  DANGEROUS: '#ef4444',
};

const TOOLTIP_STYLE = {
  backgroundColor: '#0d1322',
  border: '1px solid #2a3e63',
  borderRadius: 8,
  color: '#eef2ff',
  fontSize: 12,
};

function ConfusionMatrix({ matrix, labels }) {
  if (!Array.isArray(matrix) || matrix.length === 0) {
    return <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>No confusion matrix recorded.</div>;
  }
  const cols = labels && labels.length === matrix.length ? labels : matrix.map((_, i) => `C${i}`);
  const maxVal = Math.max(1, ...matrix.flat());

  return (
    <div style={{ overflowX: 'auto' }}>
      <div
        className="cm-grid"
        style={{ gridTemplateColumns: `80px repeat(${cols.length}, minmax(72px, 1fr))` }}
      >
        <div className="cm-header">Actual \ Pred</div>
        {cols.map((c) => (
          <div key={`h-${c}`} className="cm-header">{c}</div>
        ))}
        {matrix.map((row, ri) => (
          <React.Fragment key={`r-${ri}`}>
            <div className="cm-header" style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end' }}>
              {cols[ri]}
            </div>
            {row.map((val, ci) => {
              const intensity = val / maxVal;
              const isDiag = ri === ci;
              const bg = isDiag
                ? `rgba(16, 185, 129, ${0.12 + intensity * 0.45})`
                : `rgba(239, 68, 68, ${intensity > 0 ? 0.1 + intensity * 0.4 : 0.04})`;
              return (
                <div key={`c-${ri}-${ci}`} className="cm-cell" style={{ background: bg }}>
                  {val}
                </div>
              );
            })}
          </React.Fragment>
        ))}
      </div>
    </div>
  );
}

export default function ResultAnalysisPage({ stats, liveEvents, onRefreshStats }) {
  const [trainingResults, setTrainingResults] = useState([]);
  const [history, setHistory] = useState([]);
  const [historyTotal, setHistoryTotal] = useState(0);
  const [loadingHistory, setLoadingHistory] = useState(false);

  const [filters, setFilters] = useState({
    date_from: '',
    date_to: '',
    model: 'all',
    category: 'all',
    classification: 'all',
    search: '',
  });

  const loadTraining = useCallback(async () => {
    try {
      const res = await api.get('/models/training-results');
      setTrainingResults(res.data.latest || []);
    } catch {
      setTrainingResults([]);
    }
  }, []);

  const loadHistory = useCallback(async () => {
    setLoadingHistory(true);
    try {
      const params = { limit: 100 };
      if (filters.date_from) params.date_from = filters.date_from;
      if (filters.date_to) params.date_to = filters.date_to;
      if (filters.model !== 'all') params.model = filters.model;
      if (filters.category !== 'all') params.category = filters.category;
      if (filters.classification !== 'all') params.classification = filters.classification;
      if (filters.search.trim()) params.search = filters.search.trim();
      const res = await api.get('/predictions', { params });
      setHistory(res.data.items || []);
      setHistoryTotal(res.data.total || 0);
    } catch {
      setHistory([]);
    } finally {
      setLoadingHistory(false);
    }
  }, [filters]);

  useEffect(() => {
    loadTraining();
  }, [loadTraining]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const summary = stats?.summary || {};
  const charts = stats?.charts || {};
  const classificationData = charts.classification_breakdown || [];
  const hasEvents = (summary.total_events_analyzed || 0) > 0;
  const modelComparison = charts.model_comparison || [];
  const loginTimeline = charts.login_timeline || [];
  const dailyTrend = charts.daily_trend || [];
  const scoreDist = charts.threat_score_distribution || [];

  const handleRefreshAll = () => {
    onRefreshStats?.();
    loadTraining();
    loadHistory();
  };

  return (
    <>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
        <div>
          <h2 style={{ fontSize: 19, fontWeight: 700, display: 'flex', alignItems: 'center', gap: 8 }}>
            <BarChart3 size={20} color="#22d3ee" /> Result Analysis
          </h2>
          <p style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
            Live ML detection results, model evaluation metrics, security summary, historical queries, and Recharts visualizations from SQLite.
          </p>
        </div>
        <button className="btn btn-primary btn-sm" onClick={handleRefreshAll}>
          <RefreshCw size={13} /> Refresh Analysis
        </button>
      </div>

      {/* SECTION C: Security Analysis */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label"><span>Total Analysed</span></div>
          <div className="kpi-value">{summary.total_events_analyzed ?? 0}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label"><span>Benign</span></div>
          <div className="kpi-value" style={{ color: '#34d399' }}>{summary.total_benign ?? 0}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label"><span>Suspicious</span></div>
          <div className="kpi-value" style={{ color: '#fbbf24' }}>{summary.total_suspicious ?? 0}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label"><span>Dangerous</span></div>
          <div className="kpi-value" style={{ color: '#f87171' }}>{summary.total_dangerous ?? 0}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label"><span>Failed Logins</span></div>
          <div className="kpi-value" style={{ color: '#fb923c' }}>{summary.failed_login_attempts ?? 0}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label"><span>Detected Anomalies</span></div>
          <div className="kpi-value" style={{ color: '#c084fc' }}>{summary.detected_anomalies ?? 0}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label"><span>Generated Alerts</span></div>
          <div className="kpi-value" style={{ color: '#22d3ee' }}>{summary.total_alerts ?? 0}</div>
        </div>
      </div>

      {/* SECTION E: Result Visualisation (6 Recharts Charts) */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">1. Threat Detection Pie Chart</div>
          </div>
          {!hasEvents ? (
            <div className="empty-state">No analysed events in SQLite yet.</div>
          ) : (
            <ResponsiveContainer width="100%" height={240}>
              <PieChart>
                <Pie
                  data={classificationData.filter((d) => d.count > 0)}
                  dataKey="count"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={52}
                  outerRadius={88}
                  paddingAngle={2}
                  label={({ name, value }) => `${name}: ${value}`}
                >
                  {classificationData
                    .filter((d) => d.count > 0)
                    .map((entry) => (
                      <Cell key={entry.name} fill={PIE_COLORS[entry.name] || '#64748b'} />
                    ))}
                </Pie>
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">2. Benign vs Suspicious vs Dangerous</div>
          </div>
          {!hasEvents ? (
            <div className="empty-state">No classification counts available yet.</div>
          ) : (
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={classificationData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                  {classificationData.map((entry) => (
                    <Cell key={entry.name} fill={PIE_COLORS[entry.name] || '#06b6d4'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">3. Model Performance Comparison (%)</div>
          </div>
          {modelComparison.length === 0 ? (
            <div className="empty-state">
              No trained model evaluation metrics found. Run <code className="mono">python train_models.py</code>.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={modelComparison}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
                <XAxis dataKey="model_name" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 100]} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend />
                <Bar dataKey="accuracy" name="Accuracy %" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                <Bar dataKey="precision" name="Precision %" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="recall" name="Recall %" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="f1_score" name="F1 %" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">4. Login Failure Timeline</div>
          </div>
          {loginTimeline.length === 0 ? (
            <div className="empty-state">No authentication events recorded in SQLite yet.</div>
          ) : (
            <ResponsiveContainer width="100%" height={250}>
              <AreaChart data={loginTimeline}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
                <XAxis dataKey="date" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend />
                <Area type="monotone" dataKey="failed" name="Failed Logins" stroke="#ef4444" fill="rgba(239,68,68,0.2)" />
                <Area type="monotone" dataKey="success" name="Successful Logins" stroke="#10b981" fill="rgba(16,185,129,0.18)" />
              </AreaChart>
            </ResponsiveContainer>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">5. Daily Security Event Trend</div>
          </div>
          {dailyTrend.length === 0 ? (
            <div className="empty-state">No daily trend data yet.</div>
          ) : (
            <ResponsiveContainer width="100%" height={250}>
              <LineChart data={dailyTrend}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
                <XAxis dataKey="date" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend />
                <Line type="monotone" dataKey="benign" name="Benign" stroke="#10b981" strokeWidth={2} />
                <Line type="monotone" dataKey="suspicious" name="Suspicious" stroke="#f59e0b" strokeWidth={2} />
                <Line type="monotone" dataKey="dangerous" name="Dangerous" stroke="#ef4444" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">6. Threat Score Distribution (0–100)</div>
          </div>
          {!hasEvents ? (
            <div className="empty-state">No threat score distribution data yet.</div>
          ) : (
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={scoreDist}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
                <XAxis dataKey="range" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="count" name="Events" fill="#22d3ee" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>

      {/* SECTION B: Model Performance Results */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Model Performance Results (From SQLite <code className="mono">model_training_results</code>)</div>
            <div className="card-subtitle">Actual evaluation metrics computed on held-out test splits</div>
          </div>
        </div>

        {trainingResults.length === 0 ? (
          <div className="empty-state">
            <div>No model training records exist in SQLite yet.</div>
            <div style={{ fontSize: 12 }}>Run <code className="mono">python train_models.py</code> to train Isolation Forest &amp; XGBoost and record metrics.</div>
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            {trainingResults.some((m) => m.is_synthetic_dataset) && (
              <div className="notice">
                <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <strong>Synthetic Dataset Disclaimer:</strong> These metrics were evaluated on a clearly labelled controlled synthetic dataset (<code className="mono">logzero_synthetic_dataset.csv</code>) and do <strong>not</strong> represent real-world cybersecurity detection performance.
                </div>
              </div>
            )}

            <div className="grid-2">
              {trainingResults.map((m) => (
                <div
                  key={m.id}
                  style={{
                    background: 'var(--bg-input)',
                    border: '1px solid var(--border)',
                    borderRadius: 10,
                    padding: 16,
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 10,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                    <div>
                      <div style={{ fontSize: 15, fontWeight: 700 }}>{m.model_name}</div>
                      <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        v{m.model_version} &bull; Trained: {formatTime(m.timestamp)}
                      </div>
                    </div>
                    <span className={getClassBadge(m.status)}>{m.status}</span>
                  </div>

                  <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Dataset: <code className="mono">{m.dataset_name}</code> &bull; Train: <strong>{m.training_samples}</strong> &bull; Test: <strong>{m.testing_samples}</strong>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 8 }}>
                    {[
                      ['Accuracy', m.accuracy],
                      ['Precision', m.precision_score],
                      ['Recall', m.recall_score],
                      ['F1-Score', m.f1_score],
                    ].map(([lbl, val]) => (
                      <div
                        key={lbl}
                        style={{
                          padding: '8px 10px',
                          background: 'var(--bg-card)',
                          borderRadius: 6,
                          border: '1px solid var(--border)',
                        }}
                      >
                        <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>{lbl}</div>
                        <div className="mono" style={{ fontSize: 15, fontWeight: 700 }}>
                          {val != null ? `${(val * 100).toFixed(2)}%` : '—'}
                        </div>
                      </div>
                    ))}
                  </div>

                  <div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 4 }}>Confusion Matrix</div>
                    <ConfusionMatrix matrix={m.confusion_matrix} labels={m.class_labels} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* SECTION A: Live Detection Results */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Live Detection Results (Latest 15 Events)</div>
            <div className="card-subtitle">Real-time output from Isolation Forest + XGBoost</div>
          </div>
        </div>
        {liveEvents.length === 0 ? (
          <div className="empty-state">No live detection events yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Source</th>
                  <th>Application</th>
                  <th>Category</th>
                  <th>Isolation Forest</th>
                  <th>XGBoost</th>
                  <th>Threat Score</th>
                  <th>Final Classification</th>
                </tr>
              </thead>
              <tbody>
                {liveEvents.slice(0, 15).map((ev) => (
                  <tr key={ev.id}>
                    <td className="mono" style={{ fontSize: 11.5, whiteSpace: 'nowrap' }}>{formatTime(ev.timestamp)}</td>
                    <td><span className="badge badge-neutral">{ev.source}</span></td>
                    <td className="mono">{ev.application_name || '—'}</td>
                    <td>{ev.event_category}</td>
                    <td><span className={getClassBadge(ev.isolation_forest_result)}>{ev.isolation_forest_result || '—'}</span></td>
                    <td><span className={getClassBadge(ev.xgboost_prediction)}>{ev.xgboost_prediction || '—'}</span></td>
                    <td className="mono" style={{ color: scoreColor(ev.threat_score), fontWeight: 600 }}>
                      {ev.threat_score ?? 0}/100
                    </td>
                    <td><span className={getClassBadge(ev.final_classification)}>{ev.final_classification}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* SECTION D: Historical Results with Filters */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              <Filter size={15} /> Historical Results (SQLite Query)
            </div>
            <div className="card-subtitle">Showing {history.length} of {historyTotal} matching stored predictions</div>
          </div>
        </div>

        <div className="filter-bar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flex: 1, minWidth: 200 }}>
            <Search size={14} color="#64748b" />
            <input
              className="input"
              style={{ flex: 1 }}
              placeholder="Search description, app, user, IP..."
              value={filters.search}
              onChange={(e) => setFilters((f) => ({ ...f, search: e.target.value }))}
            />
          </div>
          <input
            type="date"
            className="input"
            title="From date"
            value={filters.date_from}
            onChange={(e) => setFilters((f) => ({ ...f, date_from: e.target.value }))}
          />
          <input
            type="date"
            className="input"
            title="To date"
            value={filters.date_to}
            onChange={(e) => setFilters((f) => ({ ...f, date_to: e.target.value }))}
          />
          <select
            className="select"
            value={filters.model}
            onChange={(e) => setFilters((f) => ({ ...f, model: e.target.value }))}
          >
            <option value="all">All Models</option>
            <option value="isolation">Isolation Forest</option>
            <option value="isolation_anomaly">IF Anomalies Only</option>
            <option value="xgboost">XGBoost</option>
            <option value="AE">Autoencoder</option>
            <option value="BiLSTM">BiLSTM-GRU</option>
            <option value="Transformer">Transformer</option>
            <option value="GNN">GNN (GAT)</option>
          </select>
          <select
            className="select"
            value={filters.category}
            onChange={(e) => setFilters((f) => ({ ...f, category: e.target.value }))}
          >
            <option value="all">All Categories</option>
            <option value="application">Application</option>
            <option value="authentication">Authentication</option>
            <option value="network">Network</option>
            <option value="system">System</option>
          </select>
          <select
            className="select"
            value={filters.classification}
            onChange={(e) => setFilters((f) => ({ ...f, classification: e.target.value }))}
          >
            <option value="all">All Classifications</option>
            <option value="BENIGN">BENIGN</option>
            <option value="SUSPICIOUS">SUSPICIOUS</option>
            <option value="DANGEROUS">DANGEROUS</option>
          </select>
          <button
            className="btn btn-sm"
            onClick={() =>
              setFilters({ date_from: '', date_to: '', model: 'all', category: 'all', classification: 'all', search: '' })
            }
          >
            Reset
          </button>
        </div>

        {loadingHistory ? (
          <div className="empty-state">Querying SQLite...</div>
        ) : history.length === 0 ? (
          <div className="empty-state">No historical records match your current filters.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Timestamp</th>
                  <th>Category</th>
                  <th>Source</th>
                  <th>App / User</th>
                  <th>Isolation Forest</th>
                  <th>XGBoost</th>
                  <th>Score</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {history.map((ev) => (
                  <tr key={ev.id}>
                    <td className="mono">#{ev.id}</td>
                    <td className="mono" style={{ fontSize: 11.5, whiteSpace: 'nowrap' }}>{formatTime(ev.timestamp)}</td>
                    <td>{ev.event_category}</td>
                    <td><span className="badge badge-neutral">{ev.source}</span></td>
                    <td>
                      <div className="mono" style={{ fontSize: 12 }}>{ev.application_name || ev.username || '—'}</div>
                      <div style={{ fontSize: 11, color: 'var(--text-muted)', maxWidth: 260, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {ev.description}
                      </div>
                    </td>
                    <td><span className={getClassBadge(ev.isolation_forest_result)}>{ev.isolation_forest_result || '—'}</span></td>
                    <td><span className={getClassBadge(ev.xgboost_prediction)}>{ev.xgboost_prediction || '—'}</span></td>
                    <td className="mono" style={{ color: scoreColor(ev.threat_score), fontWeight: 600 }}>{ev.threat_score ?? 0}</td>
                    <td><span className={getClassBadge(ev.final_classification)}>{ev.final_classification}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
