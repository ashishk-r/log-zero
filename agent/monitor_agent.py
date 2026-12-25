#!/usr/bin/env python3
"""
LogZero Local Laptop Monitoring Agent.

Collects REAL operating-system events from this machine and streams them
to the FastAPI backend (POST /api/v1/events/ingest):
  - Application & process start/stop events (psutil or `ps` fallback)
  - Network connections (psutil or `lsof` fallback on macOS/Linux)
  - Authentication / login events (macOS `log show` / `last` best-effort)
  - System CPU, memory, and disk telemetry

Usage:
    python agent/monitor_agent.py
    python agent/monitor_agent.py --backend http://localhost:8000 --interval 3
    python agent/monitor_agent.py --once   # Collect one real snapshot & exit
"""
import argparse
import getpass
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


HOSTNAME = socket.gethostname()
OS_NAME = f"{platform.system()} {platform.release()}"
DEFAULT_USER = getpass.getuser()

# Filter noisy low-level macOS kernel/helper chatter slightly when streaming new launches
IGNORE_NOISE = {
    "ps", "lsof", "sleep", "log", "grep", "awk", "sed", "sh", "zsh",
    "mdworker_shared", "xpcproxy", "com.apple.geod",
}


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def post_event(backend_url: str, event: Dict[str, Any], timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    endpoint = backend_url.rstrip("/") + "/api/v1/events/ingest"
    data = json.dumps(event).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        print(f"[AGENT] HTTP error {exc.code}: {exc.read().decode('utf-8', errors='ignore')[:200]}", file=sys.stderr)
    except Exception as exc:
        print(f"[AGENT] Could not send event to {endpoint}: {exc}", file=sys.stderr)
    return None


def get_system_metrics() -> Dict[str, Any]:
    cpu_pct = 0.0
    mem_pct = 0.0
    disk_pct = 0.0

    if HAS_PSUTIL:
        try:
            cpu_pct = float(psutil.cpu_percent(interval=0.2))
            mem_pct = float(psutil.virtual_memory().percent)
            disk_pct = float(psutil.disk_usage("/").percent)
        except Exception:
            pass
    else:
        # Fallback using shutil.disk_usage + os.getloadavg
        try:
            du = shutil.disk_usage("/")
            disk_pct = round((du.used / max(1, du.total)) * 100.0, 2)
        except Exception:
            pass
        try:
            load1 = os.getloadavg()[0]
            cpus = os.cpu_count() or 1
            cpu_pct = round(min(100.0, (load1 / cpus) * 100.0), 2)
        except Exception:
            pass

    return {
        "cpu_percent": round(cpu_pct, 2),
        "memory_percent": round(mem_pct, 2),
        "disk_percent": round(disk_pct, 2),
    }


def snapshot_processes() -> Dict[int, Dict[str, Any]]:
    procs: Dict[int, Dict[str, Any]] = {}
    if HAS_PSUTIL:
        for p in psutil.process_iter(["pid", "ppid", "name", "username", "cpu_percent", "memory_info", "cmdline", "exe"]):
            try:
                info = p.info
                pid = int(info["pid"])
                name = info.get("name") or "unknown"
                mem_mb = round((info["memory_info"].rss / (1024 * 1024)), 2) if info.get("memory_info") else 0.0
                cmdline = " ".join(info.get("cmdline") or [])[:400]
                procs[pid] = {
                    "pid": pid,
                    "ppid": info.get("ppid"),
                    "name": name,
                    "username": info.get("username") or DEFAULT_USER,
                    "cpu_percent": round(float(info.get("cpu_percent") or 0.0), 2),
                    "memory_mb": mem_mb,
                    "command_line": cmdline,
                    "executable_path": info.get("exe") or "",
                }
            except (psutil.NoSuchProcess, psutil.AccessDenied, Exception):
                continue
        return procs

    # Pure stdlib fallback via `ps`
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid,ppid,user,pcpu,rss,comm"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        for line in out.splitlines()[1:]:
            parts = line.strip().split(None, 5)
            if len(parts) < 6:
                continue
            pid_s, ppid_s, user, pcpu_s, rss_s, comm = parts
            if not pid_s.isdigit():
                continue
            pid = int(pid_s)
            name = os.path.basename(comm.strip())
            try:
                cpu = float(pcpu_s)
            except ValueError:
                cpu = 0.0
            try:
                mem_mb = round(float(rss_s) / 1024.0, 2)
            except ValueError:
                mem_mb = 0.0
            procs[pid] = {
                "pid": pid,
                "ppid": int(ppid_s) if ppid_s.isdigit() else None,
                "name": name,
                "username": user,
                "cpu_percent": round(cpu, 2),
                "memory_mb": mem_mb,
                "command_line": comm.strip()[:400],
                "executable_path": comm.strip()[:300],
            }
    except Exception:
        pass
    return procs


def snapshot_network_connections() -> Dict[Tuple[str, int, str, int, str], Dict[str, Any]]:
    conns: Dict[Tuple[str, int, str, int, str], Dict[str, Any]] = {}
    if HAS_PSUTIL:
        try:
            for c in psutil.net_connections(kind="inet"):
                if not c.laddr or not c.raddr:
                    continue
                if c.status not in ("ESTABLISHED", "SYN_SENT", "CLOSE_WAIT"):
                    continue
                src_ip, src_port = str(c.laddr.ip), int(c.laddr.port)
                dst_ip, dst_port = str(c.raddr.ip), int(c.raddr.port)
                proto = "TCP" if c.type == socket.SOCK_STREAM else "UDP"
                key = (src_ip, src_port, dst_ip, dst_port, proto)
                proc_name = ""
                if c.pid:
                    try:
                        proc_name = psutil.Process(c.pid).name()
                    except Exception:
                        proc_name = ""
                conns[key] = {
                    "protocol": proto,
                    "src_ip": src_ip,
                    "src_port": src_port,
                    "dst_ip": dst_ip,
                    "dst_port": dst_port,
                    "status": c.status,
                    "pid": c.pid,
                    "process_name": proc_name,
                }
        except Exception:
            pass
        if conns:
            return conns

    # Fallback via `lsof` (works well on macOS without root for user-owned processes)
    try:
        out = subprocess.check_output(
            ["lsof", "-nP", "-iTCP", "-sTCP:ESTABLISHED"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        for line in out.splitlines()[1:]:
            parts = line.split()
            if len(parts) < 9:
                continue
            proc_name, pid_s = parts[0], parts[1]
            name_field = parts[8]
            if "->" not in name_field:
                continue
            left, right = name_field.split("->", 1)
            l_match = re.match(r"\[?([^\]]+)\]?:(\d+)$", left)
            r_match = re.match(r"\[?([^\]]+)\]?:(\d+)$", right)
            if not l_match or not r_match:
                continue
            src_ip, src_port = l_match.group(1), int(l_match.group(2))
            dst_ip, dst_port = r_match.group(1), int(r_match.group(2))
            key = (src_ip, src_port, dst_ip, dst_port, "TCP")
            conns[key] = {
                "protocol": "TCP",
                "src_ip": src_ip,
                "src_port": src_port,
                "dst_ip": dst_ip,
                "dst_port": dst_port,
                "status": "ESTABLISHED",
                "pid": int(pid_s) if pid_s.isdigit() else None,
                "process_name": proc_name,
            }
    except Exception:
        pass
    return conns


def collect_recent_auth_events(seen_lines: Set[str]) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    system_type = platform.system().lower()

    if system_type == "darwin":
        # Non-intrusive real auth/sudo log query on macOS
        try:
            cmd = [
                "log", "show", "--last", "30s", "--style", "compact",
                "--predicate", 'process == "sudo" OR process == "sshd" OR eventMessage CONTAINS[c] "failed password" OR eventMessage CONTAINS[c] "authentication failure"',
            ]
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=6)
            for line in out.splitlines():
                line = line.strip()
                if not line or line.startswith("Timestamp") or line in seen_lines:
                    continue
                seen_lines.add(line)
                low = line.lower()
                is_failed = any(k in low for k in ("fail", "incorrect", "denied", "invalid", "error"))
                status = "FAILED" if is_failed else "SUCCESS"
                events.append({
                    "timestamp": utc_iso(),
                    "event_category": "authentication",
                    "event_type": "FAILED_LOGIN" if is_failed else "AUTH_ACTIVITY",
                    "description": line[:300],
                    "source": "macos_auth_log",
                    "username": DEFAULT_USER,
                    "auth_status": status,
                    "auth_method": "sudo" if "sudo" in low else "ssh" if "ssh" in low else "os_auth",
                    "dst_host": HOSTNAME,
                    "is_privileged": "sudo" in low or "root" in low,
                    "raw_log": line[:500],
                })
        except Exception:
            pass
    elif system_type == "linux":
        for auth_path in ("/var/log/auth.log", "/var/log/secure"):
            if os.path.exists(auth_path) and os.access(auth_path, os.R_OK):
                try:
                    with open(auth_path, "r", encoding="utf-8", errors="ignore") as f:
                        tail = f.readlines()[-40:]
                    for line in tail:
                        line = line.strip()
                        if not line or line in seen_lines:
                            continue
                        low = line.lower()
                        if not any(k in low for k in ("sshd", "sudo", "failed", "accepted", "authentication")):
                            continue
                        seen_lines.add(line)
                        is_failed = any(k in low for k in ("failed", "invalid", "failure"))
                        events.append({
                            "timestamp": utc_iso(),
                            "event_category": "authentication",
                            "event_type": "FAILED_LOGIN" if is_failed else "SUCCESSFUL_LOGIN",
                            "description": line[:300],
                            "source": "linux_auth_log",
                            "username": DEFAULT_USER,
                            "auth_status": "FAILED" if is_failed else "SUCCESS",
                            "auth_method": "sudo" if "sudo" in low else "ssh" if "ssh" in low else "pam",
                            "dst_host": HOSTNAME,
                            "is_privileged": "sudo" in low or "root" in low,
                            "raw_log": line[:500],
                        })
                except Exception:
                    pass
    return events


def collect_initial_login_history() -> List[Dict[str, Any]]:
    """Collect real recent interactive login sessions using `last` (cross-platform macOS/Linux)."""
    events: List[Dict[str, Any]] = []
    try:
        out = subprocess.check_output(["last", "-n", "5"], stderr=subprocess.DEVNULL, text=True, timeout=4)
        for line in out.splitlines():
            line = line.strip()
            if not line or line.startswith("wtmp") or line.startswith("reboot") or line.startswith("shutdown"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            username = parts[0]
            events.append({
                "timestamp": utc_iso(),
                "event_category": "authentication",
                "event_type": "SUCCESSFUL_LOGIN",
                "description": f"Real OS login session observed: {line}",
                "source": "laptop_agent_last",
                "username": username,
                "auth_status": "SUCCESS",
                "auth_method": parts[1] if len(parts) > 1 else "console",
                "dst_host": HOSTNAME,
                "is_privileged": username == "root",
                "raw_log": line,
            })
    except Exception:
        pass
    return events


def build_process_event(proc: Dict[str, Any], action: str) -> Dict[str, Any]:
    name = proc["name"]
    pid = proc["pid"]
    is_priv = proc.get("username") == "root"
    return {
        "timestamp": utc_iso(),
        "event_category": "application",
        "event_type": action,
        "description": f"Application {name} (PID {pid}) {action.replace('_', ' ').lower()} by {proc.get('username', DEFAULT_USER)}",
        "source": "laptop_agent",
        "hostname": HOSTNAME,
        "os_name": OS_NAME,
        "application_name": name,
        "process_id": pid,
        "parent_pid": proc.get("ppid"),
        "username": proc.get("username") or DEFAULT_USER,
        "command_line": proc.get("command_line") or name,
        "executable_path": proc.get("executable_path") or "",
        "action": action,
        "cpu_percent": proc.get("cpu_percent", 0.0),
        "memory_mb": proc.get("memory_mb", 0.0),
        "is_privileged": is_priv,
        "raw_log": f"{action} name={name} pid={pid} user={proc.get('username')} cmd={proc.get('command_line', '')}",
    }


def build_network_event(conn: Dict[str, Any]) -> Dict[str, Any]:
    proc = conn.get("process_name") or "unknown"
    return {
        "timestamp": utc_iso(),
        "event_category": "network",
        "event_type": "NETWORK_CONNECTION",
        "description": (
            f"{proc} {conn['protocol']} connection "
            f"{conn['src_ip']}:{conn['src_port']} -> {conn['dst_ip']}:{conn['dst_port']} ({conn['status']})"
        ),
        "source": "laptop_agent",
        "hostname": HOSTNAME,
        "os_name": OS_NAME,
        "application_name": proc,
        "process_id": conn.get("pid"),
        "protocol": conn["protocol"],
        "src_ip": conn["src_ip"],
        "src_port": conn["src_port"],
        "dst_ip": conn["dst_ip"],
        "dst_port": conn["dst_port"],
        "connection_status": conn["status"],
        "direction": "OUTBOUND",
        "raw_log": f"NET {conn['protocol']} {conn['src_ip']}:{conn['src_port']}->{conn['dst_ip']}:{conn['dst_port']} proc={proc}",
    }


def build_system_telemetry_event(metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "timestamp": utc_iso(),
        "event_category": "system",
        "event_type": "SYSTEM_HEARTBEAT",
        "description": (
            f"Laptop telemetry on {HOSTNAME} ({OS_NAME}): "
            f"CPU={metrics['cpu_percent']}% | Memory={metrics['memory_percent']}% | Disk={metrics['disk_percent']}%"
        ),
        "source": "laptop_agent",
        "hostname": HOSTNAME,
        "os_name": OS_NAME,
        "severity": "WARNING" if metrics["cpu_percent"] > 85 or metrics["memory_percent"] > 90 else "INFO",
        "cpu_percent": metrics["cpu_percent"],
        "memory_percent": metrics["memory_percent"],
        "disk_percent": metrics["disk_percent"],
        "username": DEFAULT_USER,
    }


def print_result(res: Optional[Dict[str, Any]], label: str):
    if not res:
        return
    cls = res.get("final_classification", "UNKNOWN")
    score = res.get("threat_score", 0)
    iso = res.get("isolation_forest_result", "N/A")
    xgb_p = res.get("xgboost_prediction", "N/A")
    print(f"  -> [{cls}] Score={score}/100 | IF={iso} | XGB={xgb_p} | {label}")


def run_agent(backend_url: str, interval: float = 3.0, once: bool = False):
    print("=" * 64)
    print("  LogZero Real-Time Laptop Monitoring Agent")
    print(f"  Host: {HOSTNAME} | OS: {OS_NAME} | User: {DEFAULT_USER}")
    print(f"  Backend: {backend_url}")
    print(f"  Collector mode: {'psutil' if HAS_PSUTIL else 'OS CLI fallback (ps/lsof/last)'}")
    print("=" * 64)

    # Initial system heartbeat
    metrics = get_system_metrics()
    res = post_event(backend_url, build_system_telemetry_event(metrics))
    print_result(res, "SYSTEM_HEARTBEAT")

    # Initial process snapshot (send top 8 interesting user processes on startup so DB gets real data immediately)
    prev_procs = snapshot_processes()
    user_procs = [
        p for p in prev_procs.values()
        if p["name"].lower() not in IGNORE_NOISE and p.get("username") == DEFAULT_USER
    ]
    user_procs.sort(key=lambda p: (p.get("cpu_percent", 0), p.get("memory_mb", 0)), reverse=True)
    for proc in user_procs[:8]:
        r = post_event(backend_url, build_process_event(proc, "PROCESS_OBSERVED"))
        print_result(r, f"App: {proc['name']} (PID {proc['pid']})")

    # Initial network connections (up to 5 real active connections)
    prev_conns = snapshot_network_connections()
    for conn in list(prev_conns.values())[:5]:
        r = post_event(backend_url, build_network_event(conn))
        print_result(r, f"Net: {conn['process_name']} -> {conn['dst_ip']}:{conn['dst_port']}")

    # Initial real login history from `last`
    for auth_ev in collect_initial_login_history()[:3]:
        r = post_event(backend_url, auth_ev)
        print_result(r, f"Login: {auth_ev['username']} ({auth_ev['auth_status']})")

    if once:
        print("[AGENT] Single snapshot completed.")
        return

    seen_auth_lines: Set[str] = set()
    cycle = 0
    print(f"\n[AGENT] Watching live process, network, and auth events every {interval}s. Press Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(interval)
            cycle += 1

            # 1. Detect newly started / stopped processes
            cur_procs = snapshot_processes()
            new_pids = set(cur_procs.keys()) - set(prev_procs.keys())
            gone_pids = set(prev_procs.keys()) - set(cur_procs.keys())

            for pid in sorted(new_pids):
                proc = cur_procs[pid]
                if proc["name"].lower() in IGNORE_NOISE:
                    continue
                r = post_event(backend_url, build_process_event(proc, "PROCESS_STARTED"))
                print_result(r, f"STARTED: {proc['name']} (PID {pid})")

            for pid in sorted(gone_pids):
                proc = prev_procs[pid]
                if proc["name"].lower() in IGNORE_NOISE:
                    continue
                r = post_event(backend_url, build_process_event(proc, "PROCESS_STOPPED"))
                print_result(r, f"STOPPED: {proc['name']} (PID {pid})")

            prev_procs = cur_procs

            # 2. Detect new network connections
            cur_conns = snapshot_network_connections()
            new_conn_keys = set(cur_conns.keys()) - set(prev_conns.keys())
            for key in list(new_conn_keys)[:10]:
                conn = cur_conns[key]
                r = post_event(backend_url, build_network_event(conn))
                print_result(r, f"NET: {conn['process_name']} -> {conn['dst_ip']}:{conn['dst_port']}")
            prev_conns = cur_conns

            # 3. Check real auth events every ~5 cycles (~15s)
            if cycle % 5 == 0:
                for auth_ev in collect_recent_auth_events(seen_auth_lines):
                    r = post_event(backend_url, auth_ev)
                    print_result(r, f"AUTH: {auth_ev['event_type']}")

            # 4. System telemetry heartbeat every 10 cycles (~30s)
            if cycle % 10 == 0:
                metrics = get_system_metrics()
                r = post_event(backend_url, build_system_telemetry_event(metrics))
                print_result(r, "SYSTEM_HEARTBEAT")

    except KeyboardInterrupt:
        print("\n[AGENT] Monitoring agent stopped cleanly.")


def main():
    parser = argparse.ArgumentParser(description="LogZero Real-Time Laptop Monitoring Agent")
    parser.add_argument("--backend", default="http://localhost:8000", help="FastAPI backend base URL")
    parser.add_argument("--interval", type=float, default=3.0, help="Polling interval in seconds")
    parser.add_argument("--once", action="store_true", help="Collect one real snapshot and exit")
    args = parser.parse_args()
    run_agent(backend_url=args.backend, interval=args.interval, once=args.once)


if __name__ == "__main__":
    main()
