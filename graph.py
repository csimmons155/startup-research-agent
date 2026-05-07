import operator
from mimetypes import init
from typing import Annotated, List, TypedDict

from langchain_core.load.load import InitValidator
from langgraph.graph import END, StateGraph

from critic import critic_node
from executor import executor_node
from planner import planner_node
from reporter import reporter_node


class AgentState(TypedDict):
    task: str
    plan: List[str]
    context: Annotated[List[str], operator.add]
    feedback: str
    final_report: str
    is_complete: bool


def route_evaluation(state: AgentState):
    """
    This function decides where to route the graph based on critic node's verdict.
    """

    print("--- NODE: EVALUATOR ACTIVATED ---")
    # Condition 1: critic approved the data and moves on to the final report
    if state.get("is_complete"):
        print("    -> ROUTING: Critic node approved. Moving to reporter node.")
        return "route_to_reporter"

    # Condition 2: If context array has more than 20 items, the agent has looped at least 4 times.
    # In this case, we will forcefully break the loop to prevent infinite API spend.
    elif len(state.get("context")) >= 20:
        print(
            f"    -> ROUTING: Context array has {len(state.get('context'))} items. Breaking loop."
        )
        return "route_to_reporter"

    # Condition 3: Critic rejected the data, and we are under the loop limit, so we re-route back to planner node.
    else:
        print("    -> ROUTING: Critic node rejected. Moving back to planner node.")
        return "route_to_planner"


# Build graph infrastructure

workflow = StateGraph(AgentState)
workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)
workflow.add_node("critic", critic_node)
workflow.add_node("reporter", reporter_node)

workflow.set_entry_point("planner")
workflow.add_edge("planner", "executor")
workflow.add_edge("executor", "critic")

workflow.add_conditional_edges(
    "critic",
    route_evaluation,
    {
        "route_to_reporter": "reporter",
        "route_to_planner": "planner",
    },
)

workflow.add_edge("reporter", END)

# Compile and run the graph

app = workflow.compile()

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("BOOTING ENTERPRISE MARKET LANDSCAPE ENGINE...")
    print("=" * 50 + "\n")

    # Test target niche
    # "General Purpose Large Language Models (Foundation Models)"
    initial_task = "Digital Ad Targeting"

    initial_state = {
        "task": initial_task,
        "plan": [],
        "context": [],
        "feedback": "",
        "final_report": "",
        "is_complete": False,
    }

    final_state = app.invoke(initial_state)

    print("\n\n" + "=" * 80)
    print("FINAL VC BRIEFING DOCUMENT:")
    print("=" * 80 + "\n")
    print(final_state["final_report"])
