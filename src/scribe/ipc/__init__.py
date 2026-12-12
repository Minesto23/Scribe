"""Newline-delimited JSON-RPC 2.0 Unix domain socket IPC layer (IF-01..IF-04)."""

from scribe.ipc.client import IPCClient, IPCError, IPCVersionError
from scribe.ipc.protocol import (
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE_ERROR,
    ERR_VERSION_MISMATCH,
    encode_event,
    encode_request,
    encode_response_error,
    encode_response_ok,
    parse_message,
)
from scribe.ipc.server import IPCServer

__all__ = [
    "ERR_INVALID_PARAMS",
    "ERR_INVALID_REQUEST",
    "ERR_METHOD_NOT_FOUND",
    "ERR_PARSE_ERROR",
    "ERR_VERSION_MISMATCH",
    "IPCClient",
    "IPCError",
    "IPCServer",
    "IPCVersionError",
    "encode_event",
    "encode_request",
    "encode_response_error",
    "encode_response_ok",
    "parse_message",
]
