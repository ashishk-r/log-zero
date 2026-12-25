import React, { useState } from 'react';
import { Activity, ChevronDown, ChevronRight, RefreshCw } from 'lucide-react';
import { formatTime, getClassBadge, scoreColor } from '../services/api';

export default function LiveLogsPage({ events, wsConnected, onRefresh }) {
  const [expandedId, setExpandedId] = useState(null);
  const [sourceFilter, setSourceFilter] = useState('all');

  const filtered = events.filter((ev) => {
    if (sourceFilter === 'all') return true;
    if (sourceFilter === 'agent') return ev.source !== 'simulator';
    return ev.source === 'simulator';
  });

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <div className="card-title">
            <Activity size={16} color="#22d3ee" /> Live Detection Feed
            <span className={wsConnected ? 'badge badge-benign' : 'badge badge-dangerous'}>
              <span className={`pulse-dot ${wsConnected ? '' : 'off'}`} />
              {wsConnected ? 'WebSocket Streaming' : 'Reconnecting'}
            </span>
          </div>
          <div className="card-subtitle">
            Initial history fetched from SQLite; new laptop &amp; test events stream in real time without refreshing.
          </div>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <select className="select" value={sourceFilter} onChange={(e) => setSourceFilter(e.target.value)}>
            <option value="all">All Sources</option>
            <option value="agent">Real Laptop Events Only</option>
            <option value="simulator">Simulator Test Events Only</option>
          </select>
          <button className="btn btn-sm" onClick={onRefresh}>
            <RefreshCw size={13} /> Reload DB
          </button>
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="empty-state">
          <div>No live log events match this view yet.</div>
          <div style={{ fontSize: 12 }}>
            Run <code className="mono">python agent/monitor_agent.py</code> to stream real laptop processes, network connections, and login events.
          </div>
        </div>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th style={{ width: 28 }}></th>
                <th>Timestamp</th>
                <th>Source</th>
                <th>Application</th>
                <th>Event</th>
                <th>Isolation Forest</th>
                <th>XGBoost</th>
                <th>Path</th>
                <th>Threat Score</th>
                <th>Final Status</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((ev) => {
                const isOpen = expandedId === ev.id;
                const fmtProbs = (p) =>
                  p ? Object.entries(p).map(([k, v]) => `${k}=${(v * 100).toFixed(1)}%`).join(' | ') : '— (FAST path)';
                return (
                  <React.Fragment key={ev.id}>
                    <tr style={{ cursor: 'pointer' }} onClick={() => setExpandedId(isOpen ? null : ev.id)}>
                      <td>{isOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}</td>
                      <td className="mono" style={{ fontSize: 11.5, whiteSpace: 'nowrap' }}>{formatTime(ev.timestamp)}</td>
                      <td><span className="badge badge-neutral">{ev.source}</span></td>
                      <td className="mono">{ev.application_name || '—'}</td>
                      <td>
                        <div style={{ fontWeight: 500 }}>{ev.event_type}</div>
                        <div style={{ fontSize: 11.5, color: 'var(--text-muted)', maxWidth: 320, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {ev.description}
                        </div>
                      </td>
                      <td><span className={getClassBadge(ev.isolation_forest_result)}>{ev.isolation_forest_result || '—'}</span></td>
                      <td><span className={getClassBadge(ev.xgboost_prediction)}>{ev.xgboost_prediction || '—'}</span></td>
                      <td>
                        <span className={`badge ${ev.path_used === 'DEEP' ? 'badge-suspicious' : 'badge-info'}`} style={{ fontSize: 10 }}>
                          {ev.path_used || 'FAST'}
                        </span>
                      </td>
                      <td>
                        <div className="score-bar-wrap">
                          <div className="score-bar-track">
                            <div
                              className="score-bar-fill"
                              style={{ width: `${Math.min(100, ev.threat_score || 0)}%`, background: scoreColor(ev.threat_score) }}
                            />
                          </div>
                          <span className="mono" style={{ fontSize: 11.5 }}>{ev.threat_score ?? 0}/100</span>
                        </div>
                      </td>
                      <td><span className={getClassBadge(ev.final_classification)}>{ev.final_classification}</span></td>
                    </tr>
                    {isOpen && (
                      <tr>
                        <td colSpan={10} style={{ background: 'var(--bg-input)', padding: '12px 18px' }}>
                          <div className="grid-2" style={{ fontSize: 12 }}>
                            <div>
                              <div style={{ color: 'var(--text-muted)', marginBottom: 4 }}>Full Description</div>
                              <div className="mono" style={{ wordBreak: 'break-word' }}>{ev.description}</div>
                              <div style={{ color: 'var(--text-muted)', marginTop: 10, marginBottom: 4 }}>Detection Explanation</div>
                              <div>{ev.explanation || '—'}</div>
                              <div style={{ color: 'var(--text-muted)', marginTop: 10, marginBottom: 4 }}>GNN Campaign Correlation</div>
                              <div className="mono" style={{ fontSize: 11.5 }}>
                                Score: <strong>{ev.gnn_score != null ? `${ev.gnn_score}/100` : '— (FAST path)'}</strong>
                                {ev.campaign_id && <> &bull; Campaign: <strong>{ev.campaign_id}</strong></>}
                                {ev.correlated_entities?.length > 0 && (
                                  <div style={{ color: 'var(--text-secondary)', marginTop: 3 }}>
                                    Entities: {ev.correlated_entities.slice(0, 12).join(', ')}
                                  </div>
                                )}
                              </div>
                            </div>
                            <div className="mono" style={{ fontSize: 11.5, display: 'flex', flexDirection: 'column', gap: 4 }}>
                              <div>Record #{ev.id} ({ev.linked_table} #{ev.linked_event_id}) &bull; Path: <strong>{ev.path_used || 'FAST'}</strong> &bull; Latency: {ev.inference_latency_ms ?? 0} ms</div>
                              <div>User: {ev.username || '—'} | Src IP: {ev.src_ip || '—'} | Category: {ev.event_category}</div>
                              <div>Models: {ev.model_name} (v{ev.model_version})</div>
                              <div>[1] IF Score: {ev.isolation_forest_score ?? '—'} | Risk: {ev.isolation_forest_risk ?? '—'}/100</div>
                              <div>[2] XGB Probs: {fmtProbs(ev.xgboost_probabilities)}</div>
                              <div>[3] Autoencoder Err: {ev.ae_error ?? '—'} | Risk: {ev.ae_risk ?? '—'}/100 | Anomaly: {ev.ae_error != null ? (ev.ae_is_anomaly ? 'YES' : 'NO') : '—'}</div>
                              <div>[4] BiLSTM-GRU: {fmtProbs(ev.seq_probs)}</div>
                              <div>[5] Transformer: {fmtProbs(ev.transformer_probs)}</div>
                              <div>[6] GNN (GAT): {ev.gnn_score != null ? `${ev.gnn_score}/100` : '— (FAST path)'}</div>
                            </div>
                          </div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
