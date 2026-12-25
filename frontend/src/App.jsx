import React, { useEffect, useRef, useState, useCallback } from 'react';
import Sidebar from './components/Sidebar';
import OverviewPage from './components/OverviewPage';
import LiveLogsPage from './components/LiveLogsPage';
import ResultAnalysisPage from './components/ResultAnalysisPage';
import AlertsPage from './components/AlertsPage';
import ActivityPage from './components/ActivityPage';
import DatabasePage from './components/DatabasePage';
import { api, getWebSocketUrl } from './services/api';

const PAGE_TITLES = {
  overview: 'Security Operations Overview',
  'live-logs': 'Live Endpoint Logs',
  'result-analysis': 'Result Analysis & ML Evaluation',
  alerts: 'Security Alerts & Incidents',
  activity: 'Login History & Application Activity',
  database: 'Database Information & Exports',
};

export default function App() {
  const [activePage, setActivePage] = useState('overview');
  const [stats, setStats] = useState(null);
  const [events, setEvents] = useState([]);
  const [wsConnected, setWsConnected] = useState(false);
  const [backendError, setBackendError] = useState(null);
  const wsRef = useRef(null);
  const reconnectTimer = useRef(null);

  const fetchStats = useCallback(async () => {
    try {
      const res = await api.get('/dashboard/stats');
      setStats(res.data);
      setBackendError(null);
    } catch (err) {
      setBackendError('Unable to reach FastAPI backend on port 8000.');
    }
  }, []);

  const fetchRecentLogs = useCallback(async () => {
    try {
      const res = await api.get('/logs/recent', { params: { limit: 100 } });
      setEvents(res.data.items || []);
    } catch {
      // handled by stats error banner
    }
  }, []);

  const refreshAll = useCallback(() => {
    fetchStats();
    fetchRecentLogs();
  }, [fetchStats, fetchRecentLogs]);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    let unmounted = false;

    const connectWs = () => {
      if (unmounted) return;
      try {
        const ws = new WebSocket(getWebSocketUrl());
        wsRef.current = ws;

        ws.onopen = () => {
          if (!unmounted) setWsConnected(true);
        };

        ws.onmessage = (msg) => {
          try {
            const payload = JSON.parse(msg.data);
            if (payload.type === 'new_event' && payload.data) {
              setEvents((prev) => {
                if (prev.some((e) => e.id === payload.data.id)) return prev;
                return [payload.data, ...prev].slice(0, 150);
              });
              fetchStats();
            } else if (payload.type === 'alert_updated') {
              fetchStats();
            }
          } catch {
            // ignore malformed message
          }
        };

        ws.onclose = () => {
          if (unmounted) return;
          setWsConnected(false);
          reconnectTimer.current = setTimeout(connectWs, 3000);
        };

        ws.onerror = () => {
          ws.close();
        };
      } catch {
        setWsConnected(false);
        reconnectTimer.current = setTimeout(connectWs, 4000);
      }
    };

    connectWs();

    return () => {
      unmounted = true;
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, [fetchStats]);

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        wsConnected={wsConnected}
        modelStatus={stats?.live_model_status}
        openAlertsCount={stats?.summary?.open_alerts || 0}
      />

      <main className="main-content">
        <header className="topbar">
          <div className="topbar-title">{PAGE_TITLES[activePage]}</div>
          <div className="topbar-right">
            <span className="badge badge-neutral mono">SQLite: database/logzero.db</span>
            <span className={wsConnected ? 'badge badge-benign' : 'badge badge-dangerous'}>
              <span className={`pulse-dot ${wsConnected ? '' : 'off'}`} />
              {wsConnected ? 'Live Stream' : 'Offline'}
            </span>
          </div>
        </header>

        <div className="page-body">
          {backendError && (
            <div className="notice">
              <strong>Backend Offline:</strong> {backendError} Start it with{' '}
              <code className="mono">uvicorn app.main:app --host 0.0.0.0 --port 8000</code> inside <code className="mono">logzero/backend</code>.
            </div>
          )}

          {activePage === 'overview' && (
            <OverviewPage
              stats={stats}
              recentEvents={events}
              onRefresh={refreshAll}
              onNavigate={setActivePage}
            />
          )}
          {activePage === 'live-logs' && (
            <LiveLogsPage
              events={events}
              wsConnected={wsConnected}
              onRefresh={fetchRecentLogs}
            />
          )}
          {activePage === 'result-analysis' && (
            <ResultAnalysisPage
              stats={stats}
              liveEvents={events}
              onRefreshStats={fetchStats}
            />
          )}
          {activePage === 'alerts' && (
            <AlertsPage onAlertsChanged={fetchStats} />
          )}
          {activePage === 'activity' && (
            <ActivityPage />
          )}
          {activePage === 'database' && (
            <DatabasePage />
          )}
        </div>
      </main>
    </div>
  );
}
