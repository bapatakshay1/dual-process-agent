from graph import dual_process_agent
import time
import json
from dotenv import load_dotenv

load_dotenv()

def run_test(query: str):
    print(f"\n{'='*50}\nTESTING ROUTINE\n{'='*50}")
    print(f"QUERY: {query}\n")
    
    initial_state = {
        "query": query,
        "cognitive_trace": []
    }
    
    start_time = time.time()
    result = dual_process_agent.invoke(initial_state)
    end_time = time.time()
    
    print(f"LATENCY: {end_time - start_time:.2f} seconds")
    print("\n--- COGNITIVE TRACE ---")
    for step in result["cognitive_trace"]:
        print(f"[{step['node']}] -> {step['action']}")
        print(f"Data: {step['content']}")
        print("-" * 30)
    
    print("\nFINAL ANSWER:")
    print(result.get("final_answer", ""))
    print(f"{'='*50}\n")


if __name__ == "__main__":
    test_cases = [
        # Trick question 1 (Bat and Ball)
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        
        # Trick question 2 (Lily pad)
        "In a lake, there is a patch of lily pads. Every day, the patch doubles in size. If it takes 48 days for the patch to cover the entire lake, how long would it take for the patch to cover half of the lake?",
        
        # Simple factual question
        "What is the capital city of France?"
    ]
    
    for tc in test_cases:
        run_test(tc)
