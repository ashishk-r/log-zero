import React, { useEffect, useState, useCallback } from 'react';
import { ShieldAlert, RefreshCw, MessageSquarePlus, FileWarning } from 'lucide-react';
import { api, formatTime, getClassBadge, scoreColor } from '../services/api';

export default function AlertsPage({ onAlertsChanged }) {
  const [tab, setTab] = useState('alerts');
  const [alerts, setAlerts] = useState([]);
  const [incidents, setIncidents] = useState([]);
  const [actions, setActions] = useState([]);
  const [feedbackList, setFeedbackList] = useState([]);
  const [campaigns, setCampaigns] = useState([]);
  const [statusFilter, setStatusFilter] = useState('all');
  const [editingAlert, setEditingAlert] = useState(null);
  const [updateForm, setUpdateForm] = useState({ status: 'OPEN', assigned_to: '', investigation_notes: '' });
  const [feedbackAlert, setFeedbackAlert] = useState(null);
  const [feedbackForm, setFeedbackForm] = useState({ verdict: 'TRUE_POSITIVE', corrected_label: 'SUSPICIOUS', comments: '' });

  const loadAll = useCallback(async () => {
    try {
      const [aRes, iRes, rRes, fRes, cRes] = await Promise.all([
        api.get('/alerts', { params: { status: statusFilter !== 'all' ? statusFilter : undefined, limit: 100 } }),
        api.get('/incidents'),
        api.get('/response-actions'),
        api.get('/feedback'),
        api.get('/campaigns'),
      ]);
      setAlerts(aRes.data.items || []);
      setIncidents(iRes.data.items || []);
      setActions(rRes.data.actions || []);
      setFeedbackList(fRes.data.items || []);
      setCampaigns(cRes.data.items || []);
    } catch {
      // Keep UI clean on network error
    }
  }, [statusFilter]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const openEditModal = (alert) => {
    setEditingAlert(alert);
    setUpdateForm({
      status: alert.status || 'OPEN',
      assigned_to: alert.assigned_to || '',
      investigation_notes: alert.investigation_notes || '',
    });
  };

  const saveAlertUpdate = async (e) => {
    e.preventDefault();
    if (!editingAlert) return;
    await api.patch(`/alerts/${editingAlert.id}`, updateForm);
    setEditingAlert(null);
    loadAll();
    onAlertsChanged?.();
  };

  const submitFeedback = async (e) => {
    e.preventDefault();
    if (!feedbackAlert) return;
    await api.post('/feedback', {
      alert_id: feedbackAlert.id,
      prediction_id: feedbackAlert.prediction_id,
      analyst_name: 'SOC Analyst',
      verdict: feedbackForm.verdict,
      corrected_label: feedbackForm.corrected_label,
      comments: feedbackForm.comments,
    });
    setFeedbackAlert(null);
    setFeedbackForm({ verdict: 'TRUE_POSITIVE', corrected_label: 'SUSPICIOUS', comments: '' });
    loadAll();
  };

  const createIncidentFromAlert = async (alert) => {
    await api.post('/incidents', {
      alert_id: alert.id,
      title: alert.title,
      description: alert.description,
      severity: alert.severity,
      investigator: alert.assigned_to || 'SOC Analyst',
    });
    setTab('incidents');
    loadAll();
  };

  return (
    <div className="card">
      <div className="card-header">
        <div className="card-title">
          <ShieldAlert size={17} color="#f59e0b" /> Security Alerts, Feedback &amp; Incident History
        </div>
        <button className="btn btn-sm" onClick={loadAll}>
          <RefreshCw size={13} /> Refresh
        </button>
      </div>

      <div className="tabs">
        <button className={`tab-btn ${tab === 'alerts' ? 'active' : ''}`} onClick={() => setTab('alerts')}>
          Security Alerts ({alerts.length})
        </button>
        <button className={`tab-btn ${tab === 'actions' ? 'active' : ''}`} onClick={() => setTab('actions')}>
          Response Actions ({actions.length})
        </button>
        <button className={`tab-btn ${tab === 'incidents' ? 'active' : ''}`} onClick={() => setTab('incidents')}>
          Incident Reports ({incidents.length})
        </button>
        <button className={`tab-btn ${tab === 'campaigns' ? 'active' : ''}`} onClick={() => setTab('campaigns')}>
          GNN Campaigns ({campaigns.length})
        </button>
        <button className={`tab-btn ${tab === 'feedback' ? 'active' : ''}`} onClick={() => setTab('feedback')}>
          Analyst Feedback ({feedbackList.length})
        </button>
      </div>

      {tab === 'alerts' && (
        <>
          <div className="filter-bar">
            <select className="select" value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
              <option value="all">All Statuses</option>
              <option value="OPEN">OPEN</option>
              <option value="INVESTIGATING">INVESTIGATING</option>
              <option value="RESOLVED">RESOLVED</option>
              <option value="FALSE_POSITIVE">FALSE_POSITIVE</option>
            </select>
          </div>
          {alerts.length === 0 ? (
            <div className="empty-state">No security alerts recorded in SQLite yet.</div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Timestamp</th>
                    <th>Severity</th>
                    <th>Status</th>
                    <th>Title</th>
                    <th>Score</th>
                    <th>Assignee</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {alerts.map((a) => (
                    <tr key={a.id}>
                      <td className="mono">#{a.id}</td>
                      <td className="mono" style={{ fontSize: 11.5, whiteSpace: 'nowrap' }}>{formatTime(a.timestamp)}</td>
                      <td><span className={getClassBadge(a.severity)}>{a.severity}</span></td>
                      <td><span className={getClassBadge(a.status)}>{a.status}</span></td>
                      <td>
                        <div style={{ fontWeight: 500 }}>{a.title}</div>
                        <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>{a.investigation_notes || a.description}</div>
                      </td>
                      <td className="mono" style={{ color: scoreColor(a.threat_score), fontWeight: 600 }}>{a.threat_score ?? 0}</td>
                      <td>{a.assigned_to || '—'}</td>
                      <td>
                        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                          <button className="btn btn-sm btn-primary" onClick={() => openEditModal(a)}>Update</button>
                          <button className="btn btn-sm" onClick={() => setFeedbackAlert(a)} title="Submit feedback">
                            <MessageSquarePlus size={12} />
                          </button>
                          <button className="btn btn-sm" onClick={() => createIncidentFromAlert(a)} title="Create incident report">
                            <FileWarning size={12} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}

      {tab === 'actions' && (
        actions.length === 0 ? (
          <div className="empty-state">No response actions recorded yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Action Type</th>
                  <th>Target</th>
                  <th>Mode</th>
                  <th>Status</th>
                  <th>Details</th>
                </tr>
              </thead>
              <tbody>
                {actions.map((act) => (
                  <tr key={act.id}>
                    <td className="mono" style={{ fontSize: 11.5 }}>{formatTime(act.timestamp)}</td>
                    <td className="mono">{act.action}</td>
                    <td className="mono">{act.target}</td>
                    <td><span className="badge badge-info">{act.execution_mode}</span></td>
                    <td><span className="badge badge-benign">{act.status}</span></td>
                    <td style={{ fontSize: 12 }}>{act.details}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      )}

      {tab === 'incidents' && (
        incidents.length === 0 ? (
          <div className="empty-state">No incident reports created yet. Click the report icon on an alert to create one.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Code</th>
                  <th>Created</th>
                  <th>Severity</th>
                  <th>Status</th>
                  <th>Title</th>
                  <th>Investigator</th>
                </tr>
              </thead>
              <tbody>
                {incidents.map((inc) => (
                  <tr key={inc.id}>
                    <td className="mono">{inc.incident_code}</td>
                    <td className="mono" style={{ fontSize: 11.5 }}>{formatTime(inc.timestamp)}</td>
                    <td><span className={getClassBadge(inc.severity)}>{inc.severity}</span></td>
                    <td><span className={getClassBadge(inc.status)}>{inc.status}</span></td>
                    <td>{inc.title}</td>
                    <td>{inc.investigator || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      )}

      {tab === 'campaigns' && (
        campaigns.length === 0 ? (
          <div className="empty-state">
            No correlated GNN campaigns recorded yet. Trigger a deep-path event (score &gt; 30 or model disagreement) to populate the attack correlation graph.
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Campaign ID</th>
                  <th>Last Seen</th>
                  <th>Events</th>
                  <th>Max GNN Score</th>
                  <th>Max Threat</th>
                  <th>Correlated Entities (users / hosts / processes / IPs)</th>
                  <th>Related Alerts</th>
                </tr>
              </thead>
              <tbody>
                {campaigns.map((c) => (
                  <tr key={c.campaign_id}>
                    <td className="mono" style={{ fontWeight: 700, color: '#fbbf24' }}>{c.campaign_id}</td>
                    <td className="mono" style={{ fontSize: 11.5, whiteSpace: 'nowrap' }}>{formatTime(c.last_seen)}</td>
                    <td className="mono">{c.event_count}</td>
                    <td className="mono" style={{ color: scoreColor(c.max_gnn_score), fontWeight: 600 }}>{c.max_gnn_score}/100</td>
                    <td className="mono" style={{ color: scoreColor(c.max_threat_score), fontWeight: 600 }}>{c.max_threat_score}/100</td>
                    <td className="mono" style={{ fontSize: 11.5, maxWidth: 360 }}>
                      {(c.correlated_entities || []).map((ent) => (
                        <span key={ent} className="badge badge-neutral" style={{ margin: '1px 3px 1px 0', fontSize: 10 }}>
                          {ent}
                        </span>
                      ))}
                    </td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      {(c.related_alert_ids || []).length > 0
                        ? c.related_alert_ids.map((id) => `#${id}`).join(', ')
                        : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      )}

      {tab === 'feedback' && (
        feedbackList.length === 0 ? (
          <div className="empty-state">No analyst feedback recorded yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Alert ID</th>
                  <th>Analyst</th>
                  <th>Verdict</th>
                  <th>Corrected Label</th>
                  <th>Comments</th>
                </tr>
              </thead>
              <tbody>
                {feedbackList.map((f) => (
                  <tr key={f.id}>
                    <td className="mono" style={{ fontSize: 11.5 }}>{formatTime(f.timestamp)}</td>
                    <td className="mono">{f.alert_id ? `#${f.alert_id}` : '—'}</td>
                    <td>{f.analyst_name}</td>
                    <td><span className="badge badge-info">{f.verdict}</span></td>
                    <td><span className={getClassBadge(f.corrected_label)}>{f.corrected_label || '—'}</span></td>
                    <td>{f.comments || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      )}

      {editingAlert && (
        <div className="modal-backdrop">
          <form className="modal-box" onSubmit={saveAlertUpdate}>
            <div style={{ fontSize: 16, fontWeight: 700 }}>Update Alert #{editingAlert.id}</div>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12.5 }}>
              Investigation Status
              <select
                className="select"
                value={updateForm.status}
                onChange={(e) => setUpdateForm((u) => ({ ...u, status: e.target.value }))}
              >
                <option value="OPEN">OPEN</option>
                <option value="INVESTIGATING">INVESTIGATING</option>
                <option value="RESOLVED">RESOLVED</option>
                <option value="FALSE_POSITIVE">FALSE_POSITIVE</option>
              </select>
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12.5 }}>
              Assigned To
              <input
                className="input"
                placeholder="Analyst name"
                value={updateForm.assigned_to}
                onChange={(e) => setUpdateForm((u) => ({ ...u, assigned_to: e.target.value }))}
              />
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12.5 }}>
              Investigation Notes
              <textarea
                className="textarea"
                rows={3}
                value={updateForm.investigation_notes}
                onChange={(e) => setUpdateForm((u) => ({ ...u, investigation_notes: e.target.value }))}
              />
            </label>
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
              <button type="button" className="btn" onClick={() => setEditingAlert(null)}>Cancel</button>
              <button type="submit" className="btn btn-primary">Save Changes</button>
            </div>
          </form>
        </div>
      )}

      {feedbackAlert && (
        <div className="modal-backdrop">
          <form className="modal-box" onSubmit={submitFeedback}>
            <div style={{ fontSize: 16, fontWeight: 700 }}>Analyst Feedback — Alert #{feedbackAlert.id}</div>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12.5 }}>
              Verdict
              <select
                className="select"
                value={feedbackForm.verdict}
                onChange={(e) => setFeedbackForm((f) => ({ ...f, verdict: e.target.value }))}
              >
                <option value="TRUE_POSITIVE">TRUE_POSITIVE</option>
                <option value="FALSE_POSITIVE">FALSE_POSITIVE</option>
                <option value="BENIGN_OVERRIDE">BENIGN_OVERRIDE</option>
                <option value="NEEDS_REVIEW">NEEDS_REVIEW</option>
              </select>
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12.5 }}>
              Corrected Classification
              <select
                className="select"
                value={feedbackForm.corrected_label}
                onChange={(e) => setFeedbackForm((f) => ({ ...f, corrected_label: e.target.value }))}
              >
                <option value="BENIGN">BENIGN</option>
                <option value="SUSPICIOUS">SUSPICIOUS</option>
                <option value="DANGEROUS">DANGEROUS</option>
              </select>
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12.5 }}>
              Comments
              <textarea
                className="textarea"
                rows={3}
                value={feedbackForm.comments}
                onChange={(e) => setFeedbackForm((f) => ({ ...f, comments: e.target.value }))}
              />
            </label>
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
              <button type="button" className="btn" onClick={() => setFeedbackAlert(null)}>Cancel</button>
              <button type="submit" className="btn btn-primary">Submit Feedback</button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
