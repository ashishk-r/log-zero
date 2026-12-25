import React, { useEffect, useState } from 'react';
import { Database, Download, RefreshCw } from 'lucide-react';
import { api, CSV_EXPORTS, formatTime, getClassBadge } from '../services/api';

export default function DatabasePage() {
  const [info, setInfo] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadInfo = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.get('/database/info');
      setInfo(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadInfo();
  }, []);

  if (loading) {
    return <div className="card"><div className="empty-state">Loading database status...</div></div>;
  }

  if (error || !info) {
    return (
      <div className="card">
        <div className="empty-state" style={{ color: '#f87171' }}>
          Failed to fetch database info: {error}
        </div>
      </div>
    );
  }

  const tableEntries = Object.entries(info.table_counts || {});
  const trainingHistory = info.training_history || [];

  return (
    <>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label"><span>Connection</span><Database size={14} /></div>
          <div style={{ marginTop: 4 }}>
            <span className={getClassBadge(info.connection_status)}>{info.connection_status}</span>
          </div>
          <div className="kpi-foot">{info.database_type}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label"><span>Database File</span></div>
          <div className="mono" style={{ fontSize: 13.5, fontWeight: 600, marginTop: 6 }}>{info.database_file}</div>
          <div className="kpi-foot">Compatible with DB Browser for SQLite</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label"><span>Total Stored Events</span></div>
          <div className="kpi-value">{info.total_stored_events}</div>
          <div className="kpi-foot">system + app + auth + network</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label"><span>ML Predictions</span></div>
          <div className="kpi-value" style={{ color: '#22d3ee' }}>{info.total_ml_predictions}</div>
          <div className="kpi-foot">Persisted across restarts</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label"><span>Security Alerts</span></div>
          <div className="kpi-value" style={{ color: '#fbbf24' }}>{info.total_security_alerts}</div>
          <div className="kpi-foot">Last update: {formatTime(info.last_database_update)}</div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Secure CSV Data Exports</div>
            <div className="card-subtitle">Sanitized exports generated directly from SQLite (no raw SQL or credentials exposed)</div>
          </div>
          <button className="btn btn-sm" onClick={loadInfo}>
            <RefreshCw size={13} /> Refresh
          </button>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }}>
          <a className="btn btn-primary" href={CSV_EXPORTS.events} download>
            <Download size={14} /> Export Events CSV
          </a>
          <a className="btn btn-primary" href={CSV_EXPORTS.predictions} download>
            <Download size={14} /> Export Predictions CSV
          </a>
          <a className="btn btn-primary" href={CSV_EXPORTS.alerts} download>
            <Download size={14} /> Export Security Alerts CSV
          </a>
          <a className="btn btn-primary" href={CSV_EXPORTS.trainingResults} download>
            <Download size={14} /> Export Training Results CSV
          </a>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">SQLite Table Record Counts (All 10 Required Tables)</div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Table Name</th>
                <th>Stored Records</th>
              </tr>
            </thead>
            <tbody>
              {tableEntries.map(([name, count]) => (
                <tr key={name}>
                  <td className="mono">{name}</td>
                  <td className="mono" style={{ fontWeight: 600 }}>{count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">Model Training History</div>
        </div>
        {trainingHistory.length === 0 ? (
          <div className="empty-state">
            No training runs recorded yet. Execute <code className="mono">python train_models.py</code>.
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Model</th>
                  <th>Version</th>
                  <th>Status</th>
                  <th>Dataset</th>
                  <th>Train / Test</th>
                  <th>Accuracy</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1-Score</th>
                </tr>
              </thead>
              <tbody>
                {trainingHistory.map((row) => (
                  <tr key={row.id}>
                    <td className="mono" style={{ fontSize: 11.5 }}>{formatTime(row.timestamp)}</td>
                    <td style={{ fontWeight: 600 }}>{row.model_name}</td>
                    <td className="mono">v{row.model_version}</td>
                    <td><span className={getClassBadge(row.status)}>{row.status}</span></td>
                    <td className="mono" style={{ fontSize: 11.5 }}>{row.dataset_name}</td>
                    <td className="mono">{row.training_samples} / {row.testing_samples}</td>
                    <td className="mono">{row.accuracy != null ? `${(row.accuracy * 100).toFixed(2)}%` : '—'}</td>
                    <td className="mono">{row.precision_score != null ? `${(row.precision_score * 100).toFixed(2)}%` : '—'}</td>
                    <td className="mono">{row.recall_score != null ? `${(row.recall_score * 100).toFixed(2)}%` : '—'}</td>
                    <td className="mono">{row.f1_score != null ? `${(row.f1_score * 100).toFixed(2)}%` : '—'}</td>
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
