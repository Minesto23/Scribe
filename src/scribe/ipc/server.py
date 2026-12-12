"""Unix domain socket JSON-RPC 2.0 server with 0600 permissions and push events (IF-01..IF-04, SEC-02)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import logging
import os
import socket
import threading

from scribe.ipc.protocol import (
    ERR_INTERNAL,
    ERR_INVALID_PARAMS,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE_ERROR,
    ERR_VERSION_MISMATCH,
    encode_event,
    encode_response_error,
    encode_response_ok,
    parse_message,
)
from scribe.utils.fs import ensure_private_dir
from scribe.version import PROTOCOL_VERSION, __version__

logger = logging.getLogger("scribe.ipc.server")

CommandHandler = Callable[[dict[str, Any]], Any]


class _ClientConn:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.send_lock = threading.Lock()
        self.subscribed = False

    def send_bytes(self, data: bytes) -> bool:
        with self.send_lock:
            try:
                self.sock.sendall(data)
                return True
            except OSError:
                return False

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class IPCServer:
    """Multi-client Unix domain socket JSON-RPC 2.0 server."""

    def __init__(self, socket_path: Path, handlers: dict[str, CommandHandler]) -> None:
        self.socket_path = socket_path
        self.handlers = dict(handlers)
        self._server_sock: socket.socket | None = None
        self._clients: list[_ClientConn] = []
        self._clients_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._accept_thread: threading.Thread | None = None

    def start(self) -> None:
        ensure_private_dir(self.socket_path.parent)
        if self.socket_path.exists():
            # Remove stale socket if no live daemon answers
            try:
                probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                probe.settimeout(0.5)
                probe.connect(str(self.socket_path))
                probe.close()
                raise RuntimeError(f"Another Scribe daemon is already listening on {self.socket_path}")
            except OSError:
                self.socket_path.unlink(missing_ok=True)

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        # Bind with 077 umask so socket is born 0600 (SEC-02, IF-01)
        prev_umask = os.umask(0o177)
        try:
            srv.bind(str(self.socket_path))
        finally:
            os.umask(prev_umask)
        os.chmod(self.socket_path, 0o600)
        srv.listen(32)
        srv.settimeout(0.25)
        self._server_sock = srv
        self._stop_event.clear()
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="scribe-ipc-accept", daemon=True
        )
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        while not self._stop_event.is_set():
            try:
                conn_sock, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            client = _ClientConn(conn_sock)
            with self._clients_lock:
                self._clients.append(client)
            t = threading.Thread(
                target=self._client_loop,
                args=(client,),
                name="scribe-ipc-client",
                daemon=True,
            )
            t.start()

    def _client_loop(self, client: _ClientConn) -> None:
        try:
            rfile = client.sock.makefile("rb")
            while not self._stop_event.is_set():
                line = rfile.readline()
                if not line:
                    break
                self._handle_line(client, line)
        except OSError:
            pass
        finally:
            with self._clients_lock:
                if client in self._clients:
                    self._clients.remove(client)
            client.close()

    def _handle_line(self, client: _ClientConn, raw_line: bytes) -> None:
        try:
            msg = parse_message(raw_line)
        except Exception as exc:
            client.send_bytes(encode_response_error(None, ERR_PARSE_ERROR, f"Parse error: {exc}"))
            return

        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}
        if not isinstance(method, str) or not isinstance(params, dict):
            client.send_bytes(
                encode_response_error(req_id, ERR_INVALID_PARAMS, "Invalid method or params")
            )
            return

        if method == "handshake":
            client_proto = str(params.get("protocol_version") or "")
            if client_proto != PROTOCOL_VERSION:
                client.send_bytes(
                    encode_response_error(
                        req_id,
                        ERR_VERSION_MISMATCH,
                        f"Incompatible IPC protocol version '{client_proto}'; daemon requires '{PROTOCOL_VERSION}'",
                        data={"server_protocol_version": PROTOCOL_VERSION},
                    )
                )
                return
            if params.get("subscribe"):
                client.subscribed = True
            client.send_bytes(
                encode_response_ok(
                    req_id,
                    {
                        "protocol_version": PROTOCOL_VERSION,
                        "scribe_version": __version__,
                        "subscribed": client.subscribed,
                    },
                )
            )
            return

        handler = self.handlers.get(method)
        if handler is None:
            client.send_bytes(
                encode_response_error(req_id, ERR_METHOD_NOT_FOUND, f"Unknown method '{method}'")
            )
            return

        try:
            result = handler(params)
            client.send_bytes(encode_response_ok(req_id, result))
        except (ValueError, KeyError, TypeError) as exc:
            client.send_bytes(encode_response_error(req_id, ERR_INVALID_PARAMS, str(exc)))
        except Exception as exc:
            logger.exception("IPC handler '%s' failed", method)
            client.send_bytes(encode_response_error(req_id, ERR_INTERNAL, str(exc)))

    def broadcast_event(self, event_name: str, data: dict[str, Any]) -> None:
        """Push an event to all subscribed TUI/CLI clients."""
        payload = encode_event(event_name, data)
        dead: list[_ClientConn] = []
        with self._clients_lock:
            targets = [c for c in self._clients if c.subscribed]
        for client in targets:
            if not client.send_bytes(payload):
                dead.append(client)
        if dead:
            with self._clients_lock:
                for d in dead:
                    if d in self._clients:
                        self._clients.remove(d)
                    d.close()

    def stop(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        with self._clients_lock:
            for c in list(self._clients):
                c.close()
            self._clients.clear()
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
            self._accept_thread = None
        self.socket_path.unlink(missing_ok=True)
