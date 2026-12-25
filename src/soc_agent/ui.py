import asyncio
import json
import os

import gradio as gr
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_ollama import ChatOllama
from langfuse.langchain import CallbackHandler

from .agent import alert_message, build_graph
from .tools import SAMPLE_ALERT, search_login_events


WORKSPACE_CSS = """
.gradio-container {
    width: 100% !important;
    max-width: 1200px !important;
    margin-inline: auto !important;
    padding: 1rem !important;
}
.gradio-container > .main { padding-inline: 0 !important; }
#soc-workspace { align-items: flex-start; gap: 1rem; }
#soc-workspace .workspace-panel {
    background: var(--block-background-fill);
    border: 1px solid var(--border-color-primary);
    border-radius: var(--block-radius);
    padding: 1rem;
    min-width: 0 !important;
}
#follow-up-row { align-items: flex-end; gap: 0.5rem; }
#send-follow-up { min-height: 2.75rem; min-width: 5rem !important; flex: 0 0 auto !important; }
@media (max-width: 740px) {
    #soc-workspace { flex-direction: column; }
    #soc-workspace > .workspace-panel { width: 100%; }
}
"""


def workspace_theme():
    return gr.themes.Soft(
        primary_hue="teal", neutral_hue="slate", font=["system-ui", "sans-serif"],
    ).set(
        button_primary_background_fill="#0f766e",
        button_primary_background_fill_hover="#115e59",
        block_label_text_color="#14544a",
    )


def build_ui(graph, callbacks=()):
    async def run(messages, conversation):
        try:
            async with asyncio.timeout(180):
                result = await graph.ainvoke(
                    {"messages": messages, "tool_count": 0},
                    config={"callbacks": list(callbacks), "run_name": "SOC investigation"},
                )
        except Exception as exc:
            raise gr.Error("Investigation failed. Check the model connection and retry.") from exc

        history = result["messages"]
        activity = []
        for message in history[len(messages):]:
            if isinstance(message, AIMessage):
                activity.extend({"tool": call["name"], "arguments": call["args"], "call_id": call["id"]}
                                for call in message.tool_calls)
            elif isinstance(message, ToolMessage):
                content = message.content
                if isinstance(content, str):
                    try:
                        content = json.loads(content)
                    except json.JSONDecodeError:
                        pass
                activity.append({"call_id": message.tool_call_id, "result": content})

        report = history[-1].text or "The investigator returned no report."
        calls = sum("tool" in item for item in activity)
        return (
            [*conversation, {"role": "assistant", "content": report}],
            gr.update(value=activity, visible=bool(activity)),
            f"Tool calls this turn: **{calls}**" if calls else "No tool calls in this turn.",
            history,
            gr.update(value="", interactive=True),
            gr.update(interactive=True),
        )

    async def start():
        conversation = [{"role": "user", "content": SAMPLE_ALERT["title"]}]
        return await run([alert_message(SAMPLE_ALERT)], conversation)

    async def follow_up(question, conversation, history):
        if not history:
            raise gr.Error("Run the sample alert first.")
        question = question.strip()
        if not 1 <= len(question) <= 5000:
            raise gr.Error("Enter a question between 1 and 5,000 characters.")
        return await run(
            [*history, HumanMessage(content=question)],
            [*conversation, {"role": "user", "content": question}],
        )

    with gr.Blocks(title="SOC Agent", fill_width=True) as ui:
        gr.Markdown("# SOC Agent")
        history = gr.State([])
        with gr.Row(elem_id="soc-workspace"):
            with gr.Column(scale=1, min_width=280, elem_classes="workspace-panel"):
                gr.Markdown(
                    f"## Sample alert\n\n**{SAMPLE_ALERT['title']}**\n\n"
                    f"Account `{SAMPLE_ALERT['account']}` · Host `{SAMPLE_ALERT['host']}`\n\n"
                    f"{SAMPLE_ALERT['timestamp'].replace('T', ' ').replace('Z', ' UTC')}",
                    elem_id="case-summary",
                )
                start_button = gr.Button("Investigate sample alert", variant="primary")
                gr.Markdown("## Tool activity")
                tool_summary = gr.Markdown("Run the alert to see evidence requests.")
                activity = gr.JSON(label="Tool requests and results", visible=False, max_height=420)
            with gr.Column(scale=2, min_width=320, elem_id="report-panel", elem_classes="workspace-panel"):
                gr.Markdown("## Investigation report")
                conversation = gr.Chatbot(
                    label="Investigation and follow-ups", show_label=False, layout="panel", height=424,
                    placeholder="Run the sample alert to begin.",
                    feedback_options=None,
                )
                with gr.Row(elem_id="follow-up-row"):
                    question = gr.Textbox(
                        label="Follow-up question", placeholder="Which record shows the successful login?",
                        max_lines=3, interactive=False, scale=1,
                    )
                    send_button = gr.Button("Send", interactive=False, scale=0, elem_id="send-follow-up")
        inputs = [question, conversation, history]
        outputs = [conversation, activity, tool_summary, history, question, send_button]
        start_button.click(start, outputs=outputs, concurrency_id="investigation")
        gr.on([question.submit, send_button.click], follow_up, inputs, outputs,
              concurrency_id="investigation")
    return ui


def main():
    load_dotenv()
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    model = ChatOllama(
        model=os.getenv("SOC_MODEL", "qwen3.6:27b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        temperature=0,
    )
    callbacks = []
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        callbacks.append(CallbackHandler())
    graph = build_graph(model, [search_login_events])
    build_ui(graph, callbacks).queue().launch(
        server_name="127.0.0.1", share=False, theme=workspace_theme(), css=WORKSPACE_CSS,
    )
