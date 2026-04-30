from langgraph.graph import StateGraph
from config import CONFIDENCE_THRESHOLD

def build_graph(process_fn, hitl_fn):

    def process_node(state):
        query = state["query"]
        retriever = state["retriever"]

        docs = retriever.invoke(query)

        if not docs:
            state["context"] = []
            state["confidence"] = 0.0
            state["escalate"] = True
            return state

        answer = process_fn(query, docs)

        state["context"] = docs
        state["answer"] = answer
        state["confidence"] = 0.8  # simple mock confidence

        return state

    def routing_node(state):
        if state.get("confidence", 0) < CONFIDENCE_THRESHOLD:
            state["escalate"] = True
        else:
            state["escalate"] = False

        return state

    def output_node(state):
        if state.get("escalate"):
            state["answer"] = hitl_fn(state["query"])

        return state

    # Create graph
    graph = StateGraph(dict)

    graph.add_node("process", process_node)
    graph.add_node("route", routing_node)
    graph.add_node("output", output_node)

    graph.set_entry_point("process")

    graph.add_edge("process", "route")
    graph.add_edge("route", "output")

    return graph.compile()