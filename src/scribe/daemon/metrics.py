"""System CPU, RAM, GPU VRAM collector and optional local Prometheus metrics server (UI-01.2, NFR-05.2)."""

from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable
import shutil
import subprocess
import threading


@dataclass
class SystemMetrics:
    cpu_percent: float = 0.0
    ram_used_mb: float = 0.0
    ram_total_mb: float = 0.0
    vram_used_mb: float = 0.0
    vram_total_mb: float = 0.0
    gpu_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_percent": round(self.cpu_percent, 1),
            "ram_used_mb": round(self.ram_used_mb, 1),
            "ram_total_mb": round(self.ram_total_mb, 1),
            "vram_used_mb": round(self.vram_used_mb, 1),
            "vram_total_mb": round(self.vram_total_mb, 1),
            "gpu_available": self.gpu_available,
        }


class SystemMetricsCollector:
    """Collects CPU, RAM, and optional NVIDIA GPU VRAM without crashing when hardware tools are absent."""

    def __init__(self) -> None:
        self._has_nvidia_smi = shutil.which("nvidia-smi") is not None
        self._prev_cpu: tuple[int, int] | None = None
        try:
            import psutil  # type: ignore[import-not-found]

            self._psutil = psutil
            self._psutil.cpu_percent(interval=None)
        except Exception:
            self._psutil = None

    def _read_proc_cpu_percent(self) -> float:
        try:
            with open("/proc/stat", "r", encoding="ascii") as f:
                parts = f.readline().split()
            vals = [int(x) for x in parts[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            if self._prev_cpu is None:
                self._prev_cpu = (idle, total)
                return 0.0
            prev_idle, prev_total = self._prev_cpu
            self._prev_cpu = (idle, total)
            dt = total - prev_total
            di = idle - prev_idle
            if dt <= 0:
                return 0.0
            return max(0.0, min(100.0, (1.0 - (di / dt)) * 100.0))
        except OSError:
            return 0.0

    def _read_proc_ram_mb(self) -> tuple[float, float]:
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="ascii") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        info[k.strip()] = int(v.strip().split()[0])
            total_kb = info.get("MemTotal", 0)
            avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
            used_kb = max(0, total_kb - avail_kb)
            return used_kb / 1024.0, total_kb / 1024.0
        except OSError:
            return 0.0, 0.0

    def _read_nvidia_vram_mb(self) -> tuple[bool, float, float]:
        if not self._has_nvidia_smi:
            return False, 0.0, 0.0
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return False, 0.0, 0.0
            first_line = proc.stdout.strip().splitlines()[0]
            used_s, total_s = [x.strip() for x in first_line.split(",")[:2]]
            return True, float(used_s), float(total_s)
        except Exception:
            return False, 0.0, 0.0

    def sample(self) -> SystemMetrics:
        if self._psutil is not None:
            cpu = float(self._psutil.cpu_percent(interval=None))
            vm = self._psutil.virtual_memory()
            ram_used = (vm.total - vm.available) / (1024.0 * 1024.0)
            ram_total = vm.total / (1024.0 * 1024.0)
        else:
            cpu = self._read_proc_cpu_percent()
            ram_used, ram_total = self._read_proc_ram_mb()
        gpu_ok, vram_used, vram_total = self._read_nvidia_vram_mb()
        return SystemMetrics(
            cpu_percent=cpu,
            ram_used_mb=ram_used,
            ram_total_mb=ram_total,
            vram_used_mb=vram_used,
            vram_total_mb=vram_total,
            gpu_available=gpu_ok,
        )


class PrometheusMetricsServer:
    """Optional local-only Prometheus exposition server (off by default, NFR-05.2)."""

    def __init__(self, host: str, port: int, snapshot_fn: Callable[[], dict[str, Any]]) -> None:
        self.host = host
        self.port = port
        self.snapshot_fn = snapshot_fn
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        snapshot_fn = self.snapshot_fn

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:
                if self.path != "/metrics":
                    self.send_response(404)
                    self.end_headers()
                    return
                snap = snapshot_fn()
                lines = [
                    "# HELP scribe_cpu_percent Current system CPU utilization percent",
                    "# TYPE scribe_cpu_percent gauge",
                    f"scribe_cpu_percent {snap.get('cpu_percent', 0.0)}",
                    "# HELP scribe_vram_used_mb Current GPU VRAM used in MB",
                    "# TYPE scribe_vram_used_mb gauge",
                    f"scribe_vram_used_mb {snap.get('vram_used_mb', 0.0)}",
                    "# HELP scribe_queue_depth Number of queued jobs",
                    "# TYPE scribe_queue_depth gauge",
                    f"scribe_queue_depth {snap.get('queue_depth', 0)}",
                ]
                body = ("\n".join(lines) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.end_headers()
                self.wfile.write(body)

        self._server = HTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="scribe-prometheus", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
