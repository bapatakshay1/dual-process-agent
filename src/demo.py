import time
import os

# We patch OPENAI_API_KEY for testing
os.environ["OPENAI_API_KEY"] = "mock"

# Mock out ChatOpenAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel

class MockMonitorDecision(BaseModel):
    reasoning: str
    decision: str

class MockChatOpenAI:
    def __init__(self, *args, **kwargs):
        self.structured = False
    
    def with_structured_output(self, schema):
        self.structured = True
        return self
        
    def invoke(self, input_msgs):
        if self.structured:
            return MockMonitorDecision(
                reasoning="I detect high uncertainty and potential for conflict in this logical puzzle. The intuitive '10 cents' answer is common but incorrect.",
                decision="INTERVENE"
            )
        
        # Determine based on system message what node this is
        is_sys1 = False
        is_tot = False
        is_sc = False
        
        for msg in input_msgs:
            if isinstance(msg, SystemMessage):
                if "first-glance" in msg.content:
                    is_sys1 = True
                elif "Tree of Thoughts" in msg.content and "Self-Correction" not in msg.content:
                    is_tot = True
                elif "Self-Correction" in msg.content:
                    is_sc = True
                    
        class ResponseStub:
            def __init__(self, content):
                self.content = content
                
        if is_sys1:
            time.sleep(0.5)
            # The bait answer
            return ResponseStub("The ball costs $0.10.")
        if is_tot:
            time.sleep(1.5)
            return ResponseStub("Branch 1: Suppose the ball is $0.10. Then the bat is $1.00 more, so $1.10. Total = $1.20. Incorrect.\nBranch 2: Suppose the ball is $0.05. The bat is $1.00 more, so $1.05. Total = $1.10. Correct.")
        if is_sc:
            time.sleep(1.0)
            return ResponseStub("Reviewing the branches, Branch 2 holds mathematically. The fast intuitive heuristic was indeed wrong. Final Answer: $0.05.")
            
        return ResponseStub("Unknown")

import langchain_openai
langchain_openai.ChatOpenAI = MockChatOpenAI

# Post patching, import agent
from graph import dual_process_agent

def run_demo():
    query = "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?"
    
    print(f"\n==================================================")
    print(f"🧠 DUAL-PROCESS COGNITIVE AGENT EXECUTION")
    print(f"==================================================")
    print(f"📥 USER INPUT   : {query}\n")
    
    initial_state = {
        "query": query,
        "cognitive_trace": []
    }
    
    result = dual_process_agent.invoke(initial_state)
    
    print("\n--- 🧩 COGNITIVE TRACE (Default Interventionism Model) ---")
    for step in result["cognitive_trace"]:
        print(f"\n[{step['node']}] -> {step['action']}")
        print(f"Data: {step['content']}")
        print("-" * 50)
        time.sleep(0.5)
    
    print(f"\n✅ VERIFIED OUTPUT:")
    print(result.get("final_answer", ""))
    print(f"==================================================\n")

if __name__ == "__main__":
    run_demo()
