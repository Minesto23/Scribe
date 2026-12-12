"""Newline-delimited JSON-RPC 2.0 framing and error codes (IF-02, IF-04)."""

from __future__ import annotations

from typing import Any
import json

ERR_PARSE_ERROR = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603
ERR_VERSION_MISMATCH = -32001


def encode_request(method: str, params: dict[str, Any] | None, req_id: str | int) -> bytes:
    payload: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": method,
        "params": params or {},
    }
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


def encode_response_ok(req_id: str | int | None, result: Any) -> bytes:
    payload = {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": result,
    }
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


def encode_response_error(
    req_id: str | int | None,
    code: int,
    message: str,
    data: Any = None,
) -> bytes:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    payload = {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": err,
    }
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


def encode_event(event_name: str, data: dict[str, Any]) -> bytes:
    payload = {
        "jsonrpc": "2.0",
        "method": "event",
        "params": {"event": event_name, "data": data},
    }
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


def parse_message(raw_line: bytes | str) -> dict[str, Any]:
    text = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
    parsed = json.loads(text)
    if not isinstance(parsed, dict) or parsed.get("jsonrpc") != "2.0":
        raise ValueError("Invalid JSON-RPC 2.0 envelope")
    return parsed
