# Prempti callback for LangChain

Use the callback with an existing Prempti broker configured for monitoring.
It uses the `coding_agent` source and identifies itself as `langchain`. Falco
can match `agent.name`, `agent.hook_event_name`, `agent.session_id`,
`agent.turn_id`, `tool.name` and `tool.use_id`.
Run the Python app on Linux, WSL or macOS with Unix domain socket support.

```bash
python -m pip install ./hooks/langchain
```

```python
from prempti_langchain import PremptiCallbackHandler

handler = PremptiCallbackHandler()
result = runnable.invoke(value, config={"callbacks": [handler]})
```

Create a handler per application session. Set `socket_path` for a non-default
local broker. Tool invocations and model completions and errors send metadata.
By default the handler omits prompts, model output and tool arguments. A file
read attempt can include the path declared by a specific application tool via
`file_read_tools={"read_file": "path"}`. In that case the path appears in Falco
logs. Use this option for paths you intend to export.

The callback observes the invocation and treats broker verdicts as advisory.
If the broker is unavailable, the handler warns and LangChain continues after
the bounded socket timeout. Instrumentation covers runnables that receive and
propagate the callback.

## URL guardrails

Install the LangChain agent middleware extra and run Prempti with a plugin
built from this checkout, `mode: guardrails` and `default_action: allow`.

```bash
python -m pip install './hooks/langchain[guardrails]'
```

```python
from langchain.agents import create_agent
from prempti_langchain_guard import PremptiUrlGuard

guard = PremptiUrlGuard({"fetch_page": "url"})
agent = create_agent(model=model, tools=[fetch_page], middleware=[guard])
```

Map each protected tool to the argument that contains its absolute HTTP or
HTTPS URL. Falco rules can match `agent.name = langchain`, `tool.name` and
`tool.input_url`. The policy receives the scheme, host, optional port and path.
Query values and fragments stay in the application. URL credentials are rejected.
Use ASCII or Punycode hostnames. The shipped default rules apply their cloud
metadata and IOC-destination checks to LangChain URL calls; add local rules for
other destinations.

The middleware initiates the selected tool call only after an explicit
`allow` from a compatible Prempti broker. Denials, approval requests, deferred
decisions and broker errors return a tool error. The check covers the URL
argument before the tool executes. Any redirects or additional requests made
inside the tool require controls at the HTTP client or egress layer.
