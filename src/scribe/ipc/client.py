"""Unix domain socket JSON-RPC 2.0 client for CLI and TUI (IF-01..IF-04)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import queue
import socket
import threading

from scribe.ipc.protocol import ERR_VERSION_MISMATCH, encode_request, parse_message
from scribe.version import PROTOCOL_VERSION


class IPCError(RuntimeError):
    def __init__(self, message: str, code: int = -1) -> None:
        self.code = code
        super().__init__(message)


class IPCVersionError(IPCError):
    """Raised when daemon and client protocol versions are incompatible (IF-04)."""


class IPCClient:
    """Thread-safe JSON-RPC 2.0 Unix socket client supporting RPC calls + push event stream."""

    def __init__(
        self,
        socket_path: Path,
        *,
        protocol_version: str = PROTOCOL_VERSION,
        timeout: float = 10.0,
    ) -> None:
        self.socket_path = socket_path
        self.protocol_version = protocol_version
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, tuple[threading.Event, dict[str, Any]]] = {}
        self._next_id = 1
        self._events: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=1000)
        self._reader_thread: threading.Thread | None = None
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self, *, subscribe: bool = False) -> dict[str, Any]:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(str(self.socket_path))
        sock.settimeout(None)
        self._sock = sock
        self._connected = True
        self._reader_thread = threading.Thread(
            target=self._read_loop, name="scribe-ipc-reader", daemon=True
        )
        self._reader_thread.start()
        try:
            return self.call(
                "handshake",
                {"protocol_version": self.protocol_version, "subscribe": subscribe},
            )
        except Exception:
            self.close()
            raise

    def _read_loop(self) -> None:
        assert self._sock is not None
        try:
            rfile = self._sock.makefile("rb")
            while True:
                line = rfile.readline()
                if not line:
                    break
                try:
                    msg = parse_message(line)
                except Exception:
                    continue
                if "id" in msg and ("result" in msg or "error" in msg):
                    req_id = msg["id"]
                    with self._pending_lock:
                        slot = self._pending.get(req_id)
                    if slot is not None:
                        ev, box = slot
                        box["msg"] = msg
                        ev.set()
                elif msg.get("method") == "event":
                    params = msg.get("params") or {}
                    ev_name = str(params.get("event") or "")
                    ev_data = params.get("data") or {}
                    try:
                        self._events.put_nowait((ev_name, ev_data))
                    except queue.Full:
                        # Drop oldest event if consumer is lagging
                        try:
                            self._events.get_nowait()
                            self._events.put_nowait((ev_name, ev_data))
                        except queue.Empty:
                            pass
        except OSError:
            pass
        finally:
            self._connected = False
            with self._pending_lock:
                for ev, box in self._pending.values():
                    box.setdefault(
                        "msg",
                        {"error": {"code": -1, "message": "IPC connection closed"}},
                    )
                    ev.set()

    def call(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        if not self._connected or self._sock is None:
            raise IPCError("IPC client is not connected")
        with self._pending_lock:
            req_id = self._next_id
            self._next_id += 1
            ev = threading.Event()
            box: dict[str, Any] = {}
            self._pending[req_id] = (ev, box)

        try:
            payload = encode_request(method, params, req_id)
            with self._send_lock:
                self._sock.sendall(payload)
            wait_sec = self.timeout if timeout is None else timeout
            if not ev.wait(timeout=wait_sec):
                raise IPCError(f"IPC call '{method}' timed out after {wait_sec}s")
            resp = box.get("msg") or {}
            if "error" in resp:
                err = resp["error"]
                code = int(err.get("code", -1))
                message = str(err.get("message", "Unknown IPC error"))
                if code == ERR_VERSION_MISMATCH:
                    raise IPCVersionError(message, code=code)
                raise IPCError(message, code=code)
            return resp.get("result")
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

    def drain_events(self, max_items: int = 100) -> list[tuple[str, dict[str, Any]]]:
        items: list[tuple[str, dict[str, Any]]] = []
        for _ in range(max_items):
            try:
                items.append(self._events.get_nowait())
            except queue.Empty:
                break
        return items

    def close(self) -> None:
        self._connected = False
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._reader_thread is not None and self._reader_thread is not threading.current_thread():
            self._reader_thread.join(timeout=1.0)
            self._reader_thread = None
