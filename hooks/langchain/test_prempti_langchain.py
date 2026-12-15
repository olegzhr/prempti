import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest

from langchain_core.tools import tool

from prempti_langchain import PremptiCallbackHandler


@unittest.skipUnless(hasattr(socket, "AF_UNIX"), "Python must support Unix domain sockets")
class LangChainHookTests(unittest.TestCase):
    def test_tool_callbacks_send_only_declared_file_metadata(self):
        with tempfile.TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX) as server:
            path = Path(directory) / "broker.sock"
            server.bind(str(path))
            server.listen()
            server.settimeout(4)
            received = []

            def broker():
                for _ in range(2):
                    connection, _ = server.accept()
                    with connection, connection.makefile("rb") as source:
                        payload = json.loads(source.readline())
                        received.append(payload)
                        response = {"id": payload["id"], "decision": "deny", "reason": "fixture verdict"}
                        connection.sendall(json.dumps(response).encode() + b"\n")

            thread = threading.Thread(target=broker, daemon=True)
            thread.start()

            @tool
            def fixture_read(path: str, secret: str) -> str:
                """Return a synthetic result."""
                return "synthetic result"

            handler = PremptiCallbackHandler(socket_path=path, session_id="fixture-session",
                                             file_read_tools={"fixture_read": "path"})
            result = fixture_read.invoke({"path": "/tmp/fixture.txt", "secret": "synthetic secret"},
                                         config={"callbacks": [handler]})
            thread.join(5)
        self.assertEqual(result, "synthetic result")
        self.assertEqual(len(received), 2)
        first, last = received
        self.assertEqual(first["agent_name"], "langchain")
        self.assertEqual(first["event"]["session_id"], "fixture-session")
        self.assertEqual(first["event"]["hook_event_name"], "FileReadStart")
        self.assertEqual(first["event"]["tool_input"], {"file_path": "/tmp/fixture.txt"})
        self.assertEqual(last["event"]["tool_use_id"], first["event"]["tool_use_id"])
        self.assertEqual(last["event"]["hook_event_name"], "ToolEnd")
        self.assertNotIn("synthetic secret", json.dumps(received))
        self.assertNotIn("synthetic result", json.dumps(received))
