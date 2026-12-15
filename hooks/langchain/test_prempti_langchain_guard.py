import socket
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    from prempti_langchain_guard import PremptiUrlGuard
except ModuleNotFoundError as error:
    if error.name != "langchain":
        raise
    PremptiUrlGuard = None


@unittest.skipUnless(PremptiUrlGuard and hasattr(socket, "AF_UNIX"), "LangChain extra and Unix sockets are required")
class UrlGuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = PremptiUrlGuard({"fetch": "url"})
        self.request = SimpleNamespace(tool_call={"name": "fetch", "id": "call-1",
                                                "args": {"url": "https://example.com/data?token=fixture#fragment"}})
        self.handler = Mock(return_value="ran")

    def test_explicit_compatible_allow_forwards_only_policy_url(self):
        with patch.object(self.guard.broker, "request", return_value={"decision": "allow", "langchain_url_guard": True}) as broker:
            self.assertEqual(self.guard.wrap_tool_call(self.request, self.handler), "ran")
            broker.assert_called_once_with("PreToolUse", "fetch", "call-1", url="https://example.com/data")
        self.handler.assert_called_once_with(self.request)

    def test_denial_deferral_approval_and_old_broker_do_not_execute(self):
        replies = ({"decision": decision, "langchain_url_guard": True} for decision in ("deny", "ask", "defer", None))
        for reply in [*replies, {"decision": "allow"}]:
            with self.subTest(reply=reply), patch.object(self.guard.broker, "request", return_value=reply):
                message = self.guard.wrap_tool_call(self.request, self.handler)
                self.assertEqual((message.status, message.tool_call_id), ("error", "call-1"))
        self.handler.assert_not_called()

    def test_broker_failure_and_invalid_argument_do_not_execute(self):
        with patch.object(self.guard.broker, "request", side_effect=TimeoutError):
            self.assertEqual(self.guard.wrap_tool_call(self.request, self.handler).status, "error")
        self.request.tool_call["args"] = {}
        with patch.object(self.guard.broker, "request") as broker:
            self.assertEqual(self.guard.wrap_tool_call(self.request, self.handler).status, "error")
            broker.assert_not_called()
        self.handler.assert_not_called()

    def test_unconfigured_tool_uses_ordinary_handler(self):
        self.request.tool_call["name"] = "other"
        with patch.object(self.guard.broker, "request") as broker:
            self.assertEqual(self.guard.wrap_tool_call(self.request, self.handler), "ran")
            broker.assert_not_called()
