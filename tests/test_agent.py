import asyncio

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from soc_agent.agent import alert_message, build_graph
from soc_agent.tools import SAMPLE_ALERT, search_login_events


def test_alert_retrieves_evidence_and_preserves_it_for_follow_up():
    class Model:
        def bind_tools(self, tools):
            assert tools == [search_login_events]
            return self

        async def ainvoke(self, messages):
            if isinstance(messages[-1], HumanMessage) and len(messages) == 2:
                return AIMessage(content="", tool_calls=[{
                    "name": "search_login_events",
                    "args": {"account": "demo-user", "host": "demo-host"},
                    "id": "search-1",
                }])
            evidence = next(message for message in messages if isinstance(message, ToolMessage))
            assert evidence.tool_call_id == "search-1"
            assert "sample-event-4" in evidence.content
            return AIMessage(content="The successful login is recorded in sample-event-4.")

    graph = build_graph(Model(), [search_login_events])
    report = asyncio.run(graph.ainvoke({"messages": [alert_message(SAMPLE_ALERT)], "tool_count": 0}))
    assert report["tool_count"] == 1
    assert "sample-event-4" in report["messages"][-1].content

    follow_up = asyncio.run(graph.ainvoke({
        "messages": [*report["messages"], HumanMessage(content="Which record shows the success?")],
        "tool_count": 0,
    }))
    assert follow_up["tool_count"] == 0
    assert "sample-event-4" in follow_up["messages"][-1].content
