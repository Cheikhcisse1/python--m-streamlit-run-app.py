"""
Collecteur de métriques réseau en temps réel
Collecte : latence, bande passante, paquets perdus, DNS, débit
"""

import time
import json
import csv
import subprocess
import socket
import statistics
import os
from datetime import datetime
from pathlib import Path

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

# ─── Configuration ──────────────────────────────────────────────
TARGETS = ["8.8.8.8", "1.1.1.1", "google.com"]  # Cibles à surveiller
DNS_HOSTS = ["google.com", "youtube.com", "github.com"]
COLLECT_INTERVAL = 10        # secondes entre chaque collecte
DATA_FILE = Path(__file__).parent.parent / "data" / "network_metrics.csv"

# ─── Fonctions de collecte ───────────────────────────────────────

def ping(host: str, count: int = 5) -> dict:
    """Mesure latence et perte de paquets via ping système."""
    try:
        result = subprocess.run(
            ["ping", "-c", str(count), "-W", "2", host],
            capture_output=True, text=True, timeout=15
        )
        output = result.stdout

        # Parse latence min/avg/max
        latencies = []
        for line in output.split("\n"):
            if "min/avg/max" in line or "rtt" in line:
                parts = line.split("=")[-1].strip().split("/")
                if len(parts) >= 3:
                    try:
                        return {
                            "host": host,
                            "latency_min": float(parts[0].strip()),
                            "latency_avg": float(parts[1].strip()),
                            "latency_max": float(parts[2].strip()),
                            "packet_loss": _parse_packet_loss(output),
                            "reachable": True
                        }
                    except ValueError:
                        pass

        # Fallback: parse ligne par ligne
        for line in output.split("\n"):
            if "time=" in line:
                try:
                    t = float(line.split("time=")[1].split(" ")[0])
                    latencies.append(t)
                except (IndexError, ValueError):
                    pass

        if latencies:
            return {
                "host": host,
                "latency_min": min(latencies),
                "latency_avg": statistics.mean(latencies),
                "latency_max": max(latencies),
                "packet_loss": _parse_packet_loss(output),
                "reachable": True
            }

        return {"host": host, "latency_min": -1, "latency_avg": -1,
                "latency_max": -1, "packet_loss": 100.0, "reachable": False}

    except (subprocess.TimeoutExpired, Exception) as e:
        return {"host": host, "latency_min": -1, "latency_avg": -1,
                "latency_max": -1, "packet_loss": 100.0, "reachable": False}


def _parse_packet_loss(ping_output: str) -> float:
    """Extrait le pourcentage de perte de paquets."""
    for line in ping_output.split("\n"):
        if "packet loss" in line or "paquets perdus" in line:
            for part in line.split(","):
                if "%" in part:
                    try:
                        return float(part.strip().replace("%", "").split()[-1])
                    except ValueError:
                        pass
    return 0.0


def measure_dns_resolution(hosts: list) -> dict:
    """Mesure le temps de résolution DNS."""
    times = []
    failures = 0
    for host in hosts:
        try:
            start = time.time()
            socket.gethostbyname(host)
            times.append((time.time() - start) * 1000)  # ms
        except socket.gaierror:
            failures += 1

    return {
        "dns_avg_ms": round(statistics.mean(times), 2) if times else -1,
        "dns_max_ms": round(max(times), 2) if times else -1,
        "dns_failures": failures
    }


def get_network_interfaces() -> dict:
    """Récupère les stats des interfaces réseau via psutil."""
    if not PSUTIL_AVAILABLE:
        return {"bytes_sent": -1, "bytes_recv": -1, "packets_sent": -1,
                "packets_recv": -1, "errin": -1, "errout": -1, "dropin": -1, "dropout": -1}

    stats = psutil.net_io_counters()
    return {
        "bytes_sent": stats.bytes_sent,
        "bytes_recv": stats.bytes_recv,
        "packets_sent": stats.packets_sent,
        "packets_recv": stats.packets_recv,
        "errin": stats.errin,
        "errout": stats.errout,
        "dropin": stats.dropin,
        "dropout": stats.dropout
    }


def get_system_metrics() -> dict:
    """Métriques système (CPU, RAM, connexions actives)."""
    if not PSUTIL_AVAILABLE:
        return {"cpu_percent": -1, "ram_percent": -1, "active_connections": -1}

    connections = psutil.net_connections(kind='inet')
    active = sum(1 for c in connections if c.status == 'ESTABLISHED')

    return {
        "cpu_percent": psutil.cpu_percent(interval=1),
        "ram_percent": psutil.virtual_memory().percent,
        "active_connections": active
    }


def collect_snapshot() -> dict:
    """Collecte un snapshot complet des métriques réseau."""
    timestamp = datetime.now().isoformat()
    snapshot = {"timestamp": timestamp}

    # Ping vers la première cible principale
    ping_result = ping(TARGETS[0], count=4)
    snapshot["latency_avg_ms"] = ping_result["latency_avg"]
    snapshot["latency_max_ms"] = ping_result["latency_max"]
    snapshot["packet_loss_pct"] = ping_result["packet_loss"]
    snapshot["primary_reachable"] = int(ping_result["reachable"])

    # Ping secondaire (redondance)
    ping2 = ping(TARGETS[1], count=3)
    snapshot["latency_avg_ms_2"] = ping2["latency_avg"]

    # DNS
    dns = measure_dns_resolution(DNS_HOSTS[:2])
    snapshot["dns_avg_ms"] = dns["dns_avg_ms"]
    snapshot["dns_failures"] = dns["dns_failures"]

    # Interfaces réseau
    net = get_network_interfaces()
    snapshot.update(net)

    # Système
    sys_m = get_system_metrics()
    snapshot.update(sys_m)

    return snapshot


# ─── Collecte continue ───────────────────────────────────────────

def init_csv(filepath: Path):
    """Crée le fichier CSV avec en-têtes si inexistant."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if not filepath.exists():
        sample = collect_snapshot()
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(sample.keys()))
            writer.writeheader()
        print(f"✅ Fichier CSV créé : {filepath}")


def save_snapshot(snapshot: dict, filepath: Path):
    """Ajoute un snapshot au fichier CSV."""
    with open(filepath, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(snapshot.keys()))
        writer.writerow(snapshot)


def run_collector(interval: int = COLLECT_INTERVAL, max_samples: int = None):
    """Lance la collecte en boucle continue."""
    init_csv(DATA_FILE)
    count = 0
    print(f"🚀 Collecte démarrée — intervalle {interval}s — fichier: {DATA_FILE}")
    print("   Appuie sur Ctrl+C pour arrêter\n")

    try:
        while True:
            snap = collect_snapshot()
            save_snapshot(snap, DATA_FILE)
            count += 1

            status = "✅" if snap["primary_reachable"] else "❌"
            lat = snap["latency_avg_ms"]
            loss = snap["packet_loss_pct"]
            print(f"[{snap['timestamp'][:19]}] {status} Latence: {lat:.1f}ms | Perte: {loss:.0f}% | DNS: {snap['dns_avg_ms']}ms")

            if max_samples and count >= max_samples:
                print(f"\n✅ {count} échantillons collectés.")
                break

            time.sleep(interval)

    except KeyboardInterrupt:
        print(f"\n🛑 Collecte arrêtée. {count} échantillons sauvegardés.")


if __name__ == "__main__":
    run_collector(interval=10)
