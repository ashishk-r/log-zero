import React, { useEffect, useState, useCallback } from 'react';
import { Laptop, RefreshCw } from 'lucide-react';
import { api, formatTime, getClassBadge, scoreColor } from '../services/api';

export default function ActivityPage() {
  const [tab, setTab] = useState('logins');
  const [logins, setLogins] = useState([]);
  const [apps, setApps] = useState([]);
  const [network, setNetwork] = useState([]);
  const [system, setSystem] = useState([]);

  const loadAll = useCallback(async () => {
    try {
      const [lRes, aRes, nRes, sRes] = await Promise.all([
        api.get('/auth-events', { params: { limit: 100 } }),
        api.get('/application-events', { params: { limit: 100 } }),
        api.get('/network-events', { params: { limit: 100 } }),
        api.get('/system-events', { params: { limit: 100 } }),
      ]);
      setLogins(lRes.data.items || []);
      setApps(aRes.data.items || []);
      setNetwork(nRes.data.items || []);
      setSystem(sRes.data.items || []);
    } catch {
      // ignore gracefully
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  return (
    <div className="card">
      <div className="card-header">
        <div className="card-title">
          <Laptop size={17} color="#22d3ee" /> Collected Laptop Activity (SQLite Tables)
        </div>
        <button className="btn btn-sm" onClick={loadAll}>
          <RefreshCw size={13} /> Refresh
        </button>
      </div>

      <div className="tabs">
        <button className={`tab-btn ${tab === 'logins' ? 'active' : ''}`} onClick={() => setTab('logins')}>
          Login History ({logins.length})
        </button>
        <button className={`tab-btn ${tab === 'apps' ? 'active' : ''}`} onClick={() => setTab('apps')}>
          Application Activity ({apps.length})
        </button>
        <button className={`tab-btn ${tab === 'network' ? 'active' : ''}`} onClick={() => setTab('network')}>
          Network Connections ({network.length})
        </button>
        <button className={`tab-btn ${tab === 'system' ? 'active' : ''}`} onClick={() => setTab('system')}>
          System Telemetry ({system.length})
        </button>
      </div>

      {tab === 'logins' && (
        logins.length === 0 ? (
          <div className="empty-state">No authentication events stored yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Status</th>
                  <th>User</th>
                  <th>Method</th>
                  <th>Source IP</th>
                  <th>Failures (Window)</th>
                  <th>Score</th>
                  <th>Prediction</th>
                </tr>
              </thead>
              <tbody>
                {logins.map((r) => (
                  <tr key={r.id}>
                    <td className="mono" style={{ fontSize: 11.5 }}>{formatTime(r.timestamp)}</td>
                    <td><span className={getClassBadge(r.auth_status)}>{r.auth_status}</span></td>
                    <td className="mono">{r.username || '—'}</td>
                    <td>{r.auth_method || '—'}</td>
                    <td className="mono">{r.src_ip || 'local'}</td>
                    <td className="mono">{r.failure_count_window ?? 0}</td>
                    <td className="mono" style={{ color: scoreColor(r.threat_score) }}>{r.threat_score ?? 0}</td>
                    <td><span className={getClassBadge(r.prediction_result)}>{r.prediction_result || '—'}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      )}

      {tab === 'apps' && (
        apps.length === 0 ? (
          <div className="empty-state">No application/process events stored yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Application</th>
                  <th>PID</th>
                  <th>Action</th>
                  <th>User</th>
                  <th>CPU %</th>
                  <th>Mem MB</th>
                  <th>Score</th>
                  <th>Prediction</th>
                </tr>
              </thead>
              <tbody>
                {apps.map((r) => (
                  <tr key={r.id}>
                    <td className="mono" style={{ fontSize: 11.5 }}>{formatTime(r.timestamp)}</td>
                    <td className="mono" style={{ fontWeight: 600 }}>{r.application_name}</td>
                    <td className="mono">{r.process_id ?? '—'}</td>
                    <td>{r.action}</td>
                    <td>{r.username || '—'}</td>
                    <td className="mono">{r.cpu_percent ?? 0}%</td>
                    <td className="mono">{r.memory_mb ?? 0}</td>
                    <td className="mono" style={{ color: scoreColor(r.threat_score) }}>{r.threat_score ?? 0}</td>
                    <td><span className={getClassBadge(r.prediction_result)}>{r.prediction_result || '—'}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      )}

      {tab === 'network' && (
        network.length === 0 ? (
          <div className="empty-state">No network connection events stored yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Process</th>
                  <th>Proto</th>
                  <th>Source</th>
                  <th>Destination</th>
                  <th>Status</th>
                  <th>Score</th>
                  <th>Prediction</th>
                </tr>
              </thead>
              <tbody>
                {network.map((r) => (
                  <tr key={r.id}>
                    <td className="mono" style={{ fontSize: 11.5 }}>{formatTime(r.timestamp)}</td>
                    <td className="mono">{r.process_name || '—'}</td>
                    <td className="mono">{r.protocol || '—'}</td>
                    <td className="mono">{r.src_ip}:{r.src_port}</td>
                    <td className="mono">{r.dst_ip}:{r.dst_port}</td>
                    <td>{r.connection_status || '—'}</td>
                    <td className="mono" style={{ color: scoreColor(r.threat_score) }}>{r.threat_score ?? 0}</td>
                    <td><span className={getClassBadge(r.prediction_result)}>{r.prediction_result || '—'}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      )}

      {tab === 'system' && (
        system.length === 0 ? (
          <div className="empty-state">No system telemetry events stored yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Host</th>
                  <th>Event Type</th>
                  <th>Description</th>
                  <th>CPU / Mem / Disk</th>
                  <th>Score</th>
                  <th>Prediction</th>
                </tr>
              </thead>
              <tbody>
                {system.map((r) => (
                  <tr key={r.id}>
                    <td className="mono" style={{ fontSize: 11.5 }}>{formatTime(r.timestamp)}</td>
                    <td className="mono">{r.hostname || '—'}</td>
                    <td>{r.event_type}</td>
                    <td style={{ fontSize: 12 }}>{r.description}</td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      {r.cpu_percent ?? 0}% / {r.memory_percent ?? 0}% / {r.disk_percent ?? 0}%
                    </td>
                    <td className="mono" style={{ color: scoreColor(r.threat_score) }}>{r.threat_score ?? 0}</td>
                    <td><span className={getClassBadge(r.prediction_result)}>{r.prediction_result || '—'}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      )}
    </div>
  );
}
