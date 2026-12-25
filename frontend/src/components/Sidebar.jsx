import React from 'react';
import {
  LayoutDashboard,
  Activity,
  BarChart3,
  ShieldAlert,
  Laptop,
  Database,
  Shield,
} from 'lucide-react';

const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'live-logs', label: 'Live Logs', icon: Activity },
  { id: 'result-analysis', label: 'Result Analysis', icon: BarChart3 },
  { id: 'alerts', label: 'Alerts & Incidents', icon: ShieldAlert },
  { id: 'activity', label: 'Logins & Apps', icon: Laptop },
  { id: 'database', label: 'Database & Admin', icon: Database },
];

const MODEL_ENTRIES = [
  ['isolation_forest', 'Isolation Forest'],
  ['xgboost', 'XGBoost'],
  ['autoencoder', 'Autoencoder'],
  ['bilstm_gru', 'BiLSTM-GRU'],
  ['transformer', 'Transformer'],
  ['gnn', 'GNN (GAT)'],
];

export default function Sidebar({ activePage, onNavigate, wsConnected, modelStatus, openAlertsCount }) {
  const statusColor = (st) => {
    if (st === 'TRAINED') return '#34d399';
    if (st === 'ERROR') return '#f87171';
    return '#93c5fd';
  };

  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-icon">
          <Shield size={19} />
        </div>
        <div>
          <div className="brand-title">LogZero</div>
          <div className="brand-subtitle">6-Model AI &amp; SOC Platform</div>
        </div>
      </div>

      <nav className="sidebar-nav">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activePage === item.id;
          return (
            <button
              key={item.id}
              className={`nav-item ${isActive ? 'active' : ''}`}
              onClick={() => onNavigate(item.id)}
            >
              <Icon size={17} />
              <span style={{ flex: 1 }}>{item.label}</span>
              {item.id === 'alerts' && openAlertsCount > 0 && (
                <span className="badge badge-dangerous" style={{ padding: '1px 6px', fontSize: 10 }}>
                  {openAlertsCount}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <div className="status-row" style={{ marginBottom: 2 }}>
          <span>WebSocket</span>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: wsConnected ? '#34d399' : '#f87171', fontWeight: 600 }}>
            <span className={`pulse-dot ${wsConnected ? '' : 'off'}`} />
            {wsConnected ? 'LIVE' : 'OFFLINE'}
          </span>
        </div>
        {MODEL_ENTRIES.map(([key, label]) => {
          const st = modelStatus?.[key]?.status || 'NOT TRAINED';
          return (
            <div key={key} className="status-row" style={{ fontSize: 11.5 }}>
              <span>{label}</span>
              <span className="mono" style={{ fontSize: 10.5, fontWeight: 600, color: statusColor(st) }}>
                {st}
              </span>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
