from langgraph.graph import StateGraph, END
from state import GraphState
import nodes

def route_monitor(state: GraphState):
    """Conditional logic to transition from Monitor to Intervention."""
    if state["monitor_evaluation"] == "INTERVENE":
        return "analytic_agent"
    return "END"

def build_graph():
    """Initializes and wires the LangGraph FSM."""
    workflow = StateGraph(GraphState)
    
    # Register architecture blocks
    workflow.add_node("system_1", nodes.node_a_system_1)
    workflow.add_node("monitor", nodes.node_b_monitor)
    workflow.add_node("analytic_agent", nodes.node_c_analytic_agent)
    workflow.add_node("tree_of_thoughts", nodes.node_d_tree_of_thoughts)
    workflow.add_node("self_correction", nodes.node_e_self_correction)
    
    # Structure default pathway
    workflow.set_entry_point("system_1")
    workflow.add_edge("system_1", "monitor")
    
    # Intervention pathway logic
    workflow.add_conditional_edges(
        "monitor",
        route_monitor,
        {
            "analytic_agent": "analytic_agent",
            "END": END
        }
    )
    workflow.add_edge("analytic_agent", "tree_of_thoughts")
    workflow.add_edge("tree_of_thoughts", "self_correction")
    workflow.add_edge("self_correction", END)
    
    return workflow.compile()

# Automatically compile for easy export
dual_process_agent = build_graph()
