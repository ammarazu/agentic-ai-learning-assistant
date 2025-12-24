from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from openai import OpenAI

client = OpenAI()

# ---------------- STATE ----------------

class AgentState(TypedDict):
    goal: str
    plan: str
    memory: List[str]
    attempts: int
    approval: str


# ---------------- TOOLS ----------------

def save_plan_to_file(plan: str):
    with open("learning_plan.txt", "w", encoding="utf-8") as f:
        f.write(plan)
    return "Plan saved to learning_plan.txt"


# ---------------- NODES ----------------

def planner_node(state: AgentState) -> AgentState:
    print(f"\n[Planner Attempt {state['attempts'] + 1}]\n")

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an AI learning planner. "
                    "Create a clear, numbered learning plan. "
                    "Make it detailed and practical."
                )
            },
            {"role": "user", "content": state["goal"]}
        ]
    )

    plan = response.choices[0].message.content
    print("Generated Plan:\n", plan)

    return {
        "goal": state["goal"],
        "plan": plan,
        "memory": state["memory"],
        "attempts": state["attempts"] + 1,
        "approval": ""
    }


def quality_router(state: AgentState) -> str:
    steps = len(state["plan"].splitlines())
    print(f"\n[Quality Check] Steps detected: {steps}")

    if steps < 4 and state["attempts"] < 3:
        print("Plan too short → retrying\n")
        return "retry"
    else:
        print("Plan accepted\n")
        return "accept"


def memory_node(state: AgentState) -> AgentState:
    print("\n[Memory Node]\n")

    note = f"Plan accepted with {len(state['plan'].splitlines())} steps."
    state["memory"].append(note)

    for m in state["memory"]:
        print("-", m)

    return state


def human_approval_node(state: AgentState) -> AgentState:
    print("\n[Human Approval Required]\n")
    print("Here is the proposed plan:\n")
    print(state["plan"])

    decision = input("\nApprove plan? (yes / revise): ").strip().lower()
    state["approval"] = decision
    return state


def approval_router(state: AgentState) -> str:
    if state["approval"] == "yes":
        return "approved"
    else:
        return "revise"


def tool_node(state: AgentState) -> AgentState:
    print("\n[Tool Node]\n")
    result = save_plan_to_file(state["plan"])
    print(result)
    return state


# ---------------- GRAPH ----------------

graph = StateGraph(AgentState)

graph.add_node("planner", planner_node)
graph.add_node("memory", memory_node)
graph.add_node("human", human_approval_node)
graph.add_node("tool", tool_node)

graph.set_entry_point("planner")

graph.add_conditional_edges(
    "planner",
    quality_router,
    {
        "retry": "planner",
        "accept": "memory"
    }
)

graph.add_edge("memory", "human")

graph.add_conditional_edges(
    "human",
    approval_router,
    {
        "approved": "tool",
        "revise": "planner"
    }
)

graph.add_edge("tool", END)

agent = graph.compile()

# ---------------- START ----------------

goal = input("Enter your learning goal: ")

final_state = agent.invoke({
    "goal": goal,
    "plan": "",
    "memory": [],
    "attempts": 0,
    "approval": ""
})

print("\n--- FINAL STATE ---\n")
print(final_state)