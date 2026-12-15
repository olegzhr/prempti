"""Send LangChain lifecycle metadata to the local Prempti broker."""

import json
import logging
import os
from pathlib import Path
import socket
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler


LOG = logging.getLogger(__name__)


class PremptiBroker:
    """Exchange one event and its verdict with the local broker."""

    def __init__(self, *, socket_path=None, session_id=None, timeout=1.0):
        if not hasattr(socket, "AF_UNIX"):
            raise RuntimeError("Prempti LangChain requires Python with Unix domain sockets; use Linux, WSL or macOS")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.socket_path = Path(socket_path) if socket_path else Path.home() / ".prempti/run/broker.sock"
        self.session_id = str(session_id or uuid4())
        self.timeout = timeout

    def request(self, hook, name, run_id, *, parent_run_id=None, path=None, url=None):
        request_id = str(uuid4())
        event = {
            "hook_event_name": hook, "session_id": self.session_id,
            "tool_use_id": str(run_id), "tool_name": name,
            "tool_input": {"file_path": path} if path else {},
        }
        if parent_run_id is not None:
            event["turn_id"] = str(parent_run_id)
        if url is not None:
            event["url_guard"] = True
            event["tool_input"]["url"] = url
        request = {"version": 1, "id": request_id, "agent_name": "langchain",
                   "agent_pid": os.getpid(), "event": event}
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(self.timeout)
            connection.connect(os.fspath(self.socket_path))
            connection.sendall(json.dumps(request, separators=(",", ":")).encode() + b"\n")
            with connection.makefile("rb") as stream:
                response = stream.readline(65537)
        if len(response) > 65536 or not response.endswith(b"\n"):
            raise ValueError("invalid broker response size")
        verdict = json.loads(response)
        if not isinstance(verdict, dict) or verdict.get("id") != request_id:
            raise ValueError("broker response ID mismatch")
        return verdict


class PremptiCallbackHandler(BaseCallbackHandler):
    """Observe tool and model activity on a LangChain runnable."""

    def __init__(self, *, socket_path=None, session_id=None, file_read_tools=None, timeout=1.0):
        super().__init__()
        self.broker = PremptiBroker(socket_path=socket_path, session_id=session_id, timeout=timeout)
        self.file_read_tools = dict(file_read_tools or {})

    def _send(self, hook, name, run_id, *, parent_run_id=None, path=None):
        try:
            self.broker.request(hook, name, run_id, parent_run_id=parent_run_id, path=path)
        except (OSError, ValueError) as error:
            LOG.warning("Prempti did not acknowledge a LangChain callback (%s)", type(error).__name__)

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, inputs=None, **kwargs):
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        key = self.file_read_tools.get(name)
        path = (inputs or {}).get(key) if key else None
        path = path if isinstance(path, str) and path and len(path) <= 4096 else None
        self._send("FileReadStart" if path else "PreToolUse", name, run_id, parent_run_id=parent_run_id, path=path)

    def on_tool_end(self, output, *, run_id, parent_run_id=None, **kwargs):
        hook = "ToolError" if getattr(output, "status", None) == "error" else "ToolEnd"
        self._send(hook, kwargs.get("name") or "tool", run_id, parent_run_id=parent_run_id)

    def on_tool_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self._send("ToolError", kwargs.get("name") or "tool", run_id, parent_run_id=parent_run_id)

    def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs):
        self._send("ModelEnd", "model", run_id, parent_run_id=parent_run_id)

    def on_llm_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self._send("ModelError", "model", run_id, parent_run_id=parent_run_id)
