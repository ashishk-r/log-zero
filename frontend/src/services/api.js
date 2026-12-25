import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_BASE || '/api/v1';

export const api = axios.create({
  baseURL: API_BASE,
  timeout: 15000,
});

export function getWebSocketUrl() {
  if (import.meta.env.VITE_WS_URL) return import.meta.env.VITE_WS_URL;
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/events`;
}

export function formatTime(iso) {
  if (!iso) return '—';
  try {
    const d = new Date(iso);
    return d.toLocaleString();
  } catch {
    return String(iso);
  }
}

export function formatShortTime(iso) {
  if (!iso) return '—';
  try {
    return new Date(iso).toLocaleTimeString();
  } catch {
    return String(iso);
  }
}

export function getClassBadge(value) {
  const v = String(value || '').toUpperCase();
  if (v === 'BENIGN' || v === 'NORMAL' || v === 'TRAINED' || v === 'CONNECTED' || v === 'RESOLVED' || v === 'SUCCESS') {
    return 'badge badge-benign';
  }
  if (v === 'SUSPICIOUS' || v === 'INVESTIGATING' || v === 'MEDIUM') {
    return 'badge badge-suspicious';
  }
  if (v === 'DANGEROUS' || v === 'ANOMALY DETECTED' || v === 'ERROR' || v === 'CRITICAL' || v === 'HIGH' || v === 'FAILED' || v === 'LOCKOUT' || v === 'DISCONNECTED') {
    return 'badge badge-dangerous';
  }
  if (v === 'NOT TRAINED' || v === 'OPEN' || v === 'UNSCORED') {
    return 'badge badge-info';
  }
  return 'badge badge-neutral';
}

export function scoreColor(score) {
  const n = Number(score || 0);
  if (n >= 70) return '#ef4444';
  if (n >= 35) return '#f59e0b';
  return '#10b981';
}

export const CSV_EXPORTS = {
  events: `${API_BASE}/export/events`,
  predictions: `${API_BASE}/export/predictions`,
  alerts: `${API_BASE}/export/alerts`,
  trainingResults: `${API_BASE}/export/training-results`,
};
