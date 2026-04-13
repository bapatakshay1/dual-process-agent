from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

from state import GraphState, MonitorDecision
import prompts

def node_a_system_1(state: GraphState):
    """Fast, heuristic reasoning node."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=1.0)
    messages = [
        SystemMessage(content=prompts.SYSTEM_1_PROMPT),
        HumanMessage(content=state["query"])
    ]
    response = llm.invoke(messages)
    
    trace = state.get("cognitive_trace", [])
    trace.append({"node": "System 1", "action": "Generated Draft", "content": response.content})
    return {"system_1_draft": response.content, "cognitive_trace": trace}


def node_b_monitor(state: GraphState):
    """Conflict monitor supervised classification."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0.0).with_structured_output(MonitorDecision)
    prompt = ChatPromptTemplate.from_messages([
        ("system", prompts.MONITOR_SYSTEM_PROMPT),
        ("human", prompts.MONITOR_HUMAN_PROMPT.format(query=state['query'], draft=state['system_1_draft']))
    ])
    decision: MonitorDecision = llm.invoke(prompt.format_messages())
    
    trace = state.get("cognitive_trace", [])
    trace.append({"node": "Monitor", "action": f"Decision: {decision.decision}", "content": decision.reasoning})
    
    updates = {
        "monitor_evaluation": decision.decision,
        "monitor_reasoning": decision.reasoning,
        "cognitive_trace": trace
    }
    
    if decision.decision == "ACCEPT_DRAFT":
        updates["final_answer"] = state["system_1_draft"]
    return updates


def node_c_analytic_agent(state: GraphState):
    """System 2 Initialization."""
    trace = state.get("cognitive_trace", [])
    trace.append({"node": "System 2: Analytic Agent", "action": "Engaged", "content": "Initializing deliberate reasoning path due to high uncertainty."})
    return {"cognitive_trace": trace}


def node_d_tree_of_thoughts(state: GraphState):
    """Tree of Thoughts logic mapping."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0.0)
    messages = [
        SystemMessage(content=prompts.TOT_PROMPT),
        HumanMessage(content=state["query"])
    ]
    response = llm.invoke(messages)
    
    trace = state.get("cognitive_trace", [])
    trace.append({"node": "Tree of Thoughts Process", "action": "Generated Logic Tree", "content": response.content})
    return {"system_2_steps": [response.content], "cognitive_trace": trace}


def node_e_self_correction(state: GraphState):
    """Self-Correction evaluation of the generated logic branch."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0.0)
    steps = "\n".join(state.get("system_2_steps", []))
    
    messages = [
        SystemMessage(content=prompts.SELF_CORRECTION_PROMPT),
        HumanMessage(content=prompts.SELF_CORRECTION_HUMAN_PROMPT.format(query=state['query'], steps=steps))
    ]
    response = llm.invoke(messages)
    
    trace = state.get("cognitive_trace", [])
    trace.append({"node": "Self-Correction Loop", "action": "Verified Final Output", "content": response.content})
    return {"final_answer": response.content, "cognitive_trace": trace}
