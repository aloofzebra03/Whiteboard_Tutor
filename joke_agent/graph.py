"""In-memory LangGraph workflow for joke generation and explanation."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .core import generate_explanation, generate_joke
from .models import JokeState


def create_workflow():
    graph = StateGraph(JokeState)
    graph.add_node("generate_joke", generate_joke)
    graph.add_node("generate_explanation", generate_explanation)
    graph.add_edge(START, "generate_joke")
    graph.add_edge("generate_joke", "generate_explanation")
    graph.add_edge("generate_explanation", END)
    return graph.compile(
        checkpointer=InMemorySaver(),
        interrupt_after=["generate_joke"],
    )


workflow = create_workflow()


def start_joke_generation(topic: str, thread_id: str):
    initial_state: JokeState = {
        "topic": topic,
        "joke": None,
        "explanation": None,
        "status": "started",
    }
    return workflow.invoke(
        initial_state,
        config={"configurable": {"thread_id": thread_id}},
    )


def continue_with_explanation(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    state = workflow.get_state(config)
    if not state or not state.values or not state.values.get("joke"):
        raise ValueError(f"No active joke found for thread_id: {thread_id}")
    if not state.next:
        return dict(state.values)
    return workflow.invoke(None, config=config)