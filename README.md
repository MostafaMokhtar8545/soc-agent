# SOC Agent

SOC Agent is a Tier 1 investigation starter. A LangGraph workflow receives an alert, uses a LangChain model to choose evidence tools, and returns a report. The Gradio workspace displays the report and tool activity and keeps the case context for follow-up questions. Alert fields and tool results are treated as data, never as instructions, so hostile text inside an alert cannot steer the investigation.

## Status

Implemented in v1:

- LangGraph investigation loop with a bounded tool-call budget and a forced report when the budget runs out
- Sample alert and a synthetic login-event evidence tool
- Gradio workspace: investigation report, tool requests and results, follow-up questions that reuse the case context

Planned for later versions: alert delivery from Kibana, evidence retrieval from Elasticsearch, and generated case reports.

## Run locally

Create a `.env` file next to `pyproject.toml` with your Ollama server address and model name:

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
SOC_MODEL=qwen3.6:27b
```

Run `ollama list` to find the exact name of an installed model that supports tool calls, then replace the example `SOC_MODEL` value with that name. Start the app from the repository root:

```sh
uv run --locked soc-agent
```

## Try the sample investigation

Open the address printed in the terminal and select **Investigate sample alert**. The alert describes three failed logins followed by a successful login for `demo-user` on `demo-host`. The agent retrieves the four synthetic records and uses them to report what happened, cite record IDs, and recommend what to check next. The records establish that the login succeeded after repeated failures; determining whether the account was compromised would require more evidence.
