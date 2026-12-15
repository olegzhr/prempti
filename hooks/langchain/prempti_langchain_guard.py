"""Apply Prempti verdicts before selected LangChain tools receive a URL."""

import asyncio
import ipaddress
import re
from urllib.parse import urlsplit, urlunsplit

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from prempti_langchain import PremptiBroker


def policy_url(value):
    if not isinstance(value, str) or not value or len(value) > 4096:
        raise ValueError("A URL argument is required")
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value) or "\\" in value:
        raise ValueError("Invalid URL")
    url = urlsplit(value)
    if url.scheme not in ("http", "https") or not url.hostname or "@" in url.netloc:
        raise ValueError("Expected an absolute HTTP or HTTPS URL without user information")
    if url.netloc.startswith("[") and not re.fullmatch(r"\[[0-9a-fA-F:.]+\](?::[0-9]+)?", url.netloc):
        raise ValueError("Invalid IP address or port")
    host = url.hostname.rstrip(".")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*", host):
            raise ValueError("Invalid host")
    else:
        host = f"[{address}]" if address.version == 6 else str(address)
    port = url.port
    if port == 0:
        raise ValueError("Invalid port")
    netloc = host if port is None else f"{host}:{port}"
    return urlunsplit((url.scheme, netloc, url.path or "/", "", ""))


class PremptiUrlGuard(AgentMiddleware):
    """Allow a configured tool call only after a compatible Prempti broker allows it."""

    def __init__(self, url_tools, *, socket_path=None, session_id=None, timeout=2.0):
        super().__init__()
        self.url_tools = dict(url_tools)
        if any(not isinstance(key, str) or not key or not isinstance(arg, str) or not arg
               for key, arg in self.url_tools.items()):
            raise ValueError("url_tools must map tool names to URL argument names")
        self.broker = PremptiBroker(socket_path=socket_path, session_id=session_id, timeout=timeout)

    def _check(self, call, argument):
        call_id = call.get("id")
        if not call_id:
            raise RuntimeError("Prempti URL checks require a tool call ID")
        try:
            url = policy_url(call["args"].get(argument))
        except ValueError:
            reason = "Prempti requires a valid HTTP or HTTPS URL for this tool."
        else:
            try:
                verdict = self.broker.request("PreToolUse", call["name"], call_id, url=url)
            except (OSError, ValueError):
                reason = "Prempti URL policy is unavailable."
            else:
                decision = verdict.get("decision")
                if verdict.get("langchain_url_guard") is True and decision == "allow":
                    return None
                if decision == "ask":
                    reason = "Prempti requires approval for this URL."
                elif decision == "deny":
                    reason = "Prempti denied this URL."
                else:
                    reason = "Prempti did not authorize this URL."
        return ToolMessage(content=reason, tool_call_id=call_id, name=call["name"], status="error")

    def wrap_tool_call(self, request, handler):
        argument = self.url_tools.get(request.tool_call["name"])
        if argument:
            blocked = self._check(request.tool_call, argument)
            if blocked is not None:
                return blocked
        return handler(request)

    async def awrap_tool_call(self, request, handler):
        argument = self.url_tools.get(request.tool_call["name"])
        if argument:
            blocked = await asyncio.to_thread(self._check, request.tool_call, argument)
            if blocked is not None:
                return blocked
        return await handler(request)
