"""
Collecteur de métriques réseau en temps réel
Fonctionne sur Windows, Linux et macOS
"""
import time, csv, subprocess, socket, statistics, platform
from datetime import datetime
from pathlib import Path

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

TARGETS          = ["8.8.8.8", "1.1.1.1", "google.com"]
DNS_HOSTS        = ["google.com", "youtube.com", "github.com"]
COLLECT_INTERVAL = 10
DATA_FILE        = Path(__file__).parent.parent / "data" / "network_metrics.csv"
IS_WINDOWS       = platform.system() == "Windows"

def ping(host, count=5):
    try:
        if IS_WINDOWS:
            cmd = ["ping", "-n", str(count), "-w", "2000", host]
        else:
            cmd = ["ping", "-c", str(count), "-W", "2", host]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        output = result.stdout
        latencies = []
        for line in output.split("\n"):
            # Windows: "Minimum = Xms, Maximum = Xms, Average = Xms"
            if IS_WINDOWS and "Average" in line:
                try:
                    avg = float(line.split("Average = ")[1].replace("ms","").strip())
                    mini = float(line.split("Minimum = ")[1].split("ms")[0].strip())
                    maxi = float(line.split("Maximum = ")[1].split("ms")[0].strip())
                    return {"host":host,"latency_min":mini,"latency_avg":avg,"latency_max":maxi,"packet_loss":_parse_loss(output),"reachable":True}
                except Exception:
                    pass
            # Linux/macOS: "min/avg/max"
            if not IS_WINDOWS and ("min/avg/max" in line or "rtt" in line):
                parts = line.split("=")[-1].strip().split("/")
                if len(parts) >= 3:
                    try:
                        return {"host":host,"latency_min":float(parts[0].strip()),"latency_avg":float(parts[1].strip()),"latency_max":float(parts[2].strip()),"packet_loss":_parse_loss(output),"reachable":True}
                    except ValueError:
                        pass
            if "time=" in line or "temps=" in line:
                try:
                    t = float(line.split("time=")[-1].split("ms")[0].split(" ")[0].strip())
                    latencies.append(t)
                except Exception:
                    pass
        if latencies:
            return {"host":host,"latency_min":min(latencies),"latency_avg":statistics.mean(latencies),"latency_max":max(latencies),"packet_loss":_parse_loss(output),"reachable":True}
        return {"host":host,"latency_min":-1,"latency_avg":-1,"latency_max":-1,"packet_loss":100.0,"reachable":False}
    except Exception:
        return {"host":host,"latency_min":-1,"latency_avg":-1,"latency_max":-1,"packet_loss":100.0,"reachable":False}

def _parse_loss(output):
    for line in output.split("\n"):
        if "%" in line and ("loss" in line.lower() or "perdu" in line.lower() or "lost" in line.lower()):
            for part in line.replace("("," ").replace(")"," ").split():
                if "%" in part:
                    try: return float(part.replace("%","").replace(",",""))
                    except ValueError: pass
    return 0.0

def measure_dns(hosts):
    times, failures = [], 0
    for host in hosts:
        try:
            start = time.time()
            socket.gethostbyname(host)
            times.append((time.time()-start)*1000)
        except socket.gaierror:
            failures += 1
    return {"dns_avg_ms":round(statistics.mean(times),2) if times else -1,"dns_max_ms":round(max(times),2) if times else -1,"dns_failures":failures}

def get_net_stats():
    if not PSUTIL_AVAILABLE:
        return {"bytes_sent":-1,"bytes_recv":-1,"packets_sent":-1,"packets_recv":-1,"errin":-1,"errout":-1,"dropin":-1,"dropout":-1}
    s = psutil.net_io_counters()
    return {"bytes_sent":s.bytes_sent,"bytes_recv":s.bytes_recv,"packets_sent":s.packets_sent,"packets_recv":s.packets_recv,"errin":s.errin,"errout":s.errout,"dropin":s.dropin,"dropout":s.dropout}

def get_sys_stats():
    if not PSUTIL_AVAILABLE:
        return {"cpu_percent":-1,"ram_percent":-1,"active_connections":-1}
    conns = psutil.net_connections(kind="inet")
    return {"cpu_percent":psutil.cpu_percent(interval=1),"ram_percent":psutil.virtual_memory().percent,"active_connections":sum(1 for c in conns if c.status=="ESTABLISHED")}

def collect_snapshot():
    snap = {"timestamp": datetime.now().isoformat()}
    p1 = ping(TARGETS[0], 4)
    snap["latency_avg_ms"]   = p1["latency_avg"]
    snap["latency_max_ms"]   = p1["latency_max"]
    snap["packet_loss_pct"]  = p1["packet_loss"]
    snap["primary_reachable"] = int(p1["reachable"])
    p2 = ping(TARGETS[1], 3)
    snap["latency_avg_ms_2"] = p2["latency_avg"]
    dns = measure_dns(DNS_HOSTS[:2])
    snap["dns_avg_ms"]   = dns["dns_avg_ms"]
    snap["dns_failures"] = dns["dns_failures"]
    snap.update(get_net_stats())
    snap.update(get_sys_stats())
    return snap

def run_collector(interval=COLLECT_INTERVAL, max_samples=None):
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    first = not DATA_FILE.exists()
    print(f"Collecte demarre — intervalle {interval}s")
    print("Ctrl+C pour arreter\n")
    try:
        while True:
            snap = collect_snapshot()
            with open(DATA_FILE, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(snap.keys()))
                if first:
                    w.writeheader()
                    first = False
                w.writerow(snap)
            count += 1
            ok  = "OK" if snap["primary_reachable"] else "HORS LIGNE"
            lat = snap["latency_avg_ms"]
            print(f"[{snap['timestamp'][:19]}] {ok} | Latence: {lat:.1f}ms | Perte: {snap['packet_loss_pct']:.0f}% | DNS: {snap['dns_avg_ms']}ms")
            if max_samples and count >= max_samples:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        print(f"\nArrete. {count} echantillons sauvegardes.")

if __name__ == "__main__":
    run_collector()
