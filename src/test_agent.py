import unittest
from unittest.mock import patch, MagicMock

# Setting a dummy API key so ChatOpenAI doesn't raise error on init
import os
os.environ["OPENAI_API_KEY"] = "dummy-key-for-testing"

from graph import dual_process_agent
from state import MonitorDecision

class TestDualProcessAgent(unittest.TestCase):



    def test_accept_draft_route(self):
        # We need to mock the LLM instances created inside the nodes.
        # So we patch agent.ChatOpenAI
        with patch('nodes.ChatOpenAI') as MockChat:
            # mock for System 1
            sys1_instance = MagicMock()
            sys1_instance.invoke.return_value = MagicMock(content="It costs $0.10.")
            
            # mock for Monitor
            monitor_instance = MagicMock()
            monitor_structured = MagicMock()
            monitor_structured.invoke.return_value = MonitorDecision(
                reasoning="This is simple.", decision="ACCEPT_DRAFT"
            )
            monitor_instance.with_structured_output.return_value = monitor_structured
            
            # mock for System 2
            sys2_instance = MagicMock()
            sys2_instance.invoke.return_value = MagicMock(content="Calculated to be $0.05.")
            
            # The order of instantiation is system 1, monitor, system 2 in the graph
            # However, they are instantiated per node call. We can just configure the mock
            # to return different instances based on whether with_structured_output was called.
            
            def side_effect(*args, **kwargs):
                if "temperature" in kwargs and kwargs["temperature"] == 0.0:
                    # It's either monitor or system 2.
                    instance = MagicMock()
                    # If with_structured_output is called, it's monitor.
                    instance.with_structured_output.return_value.invoke.return_value = MonitorDecision(
                        reasoning="No trick.", decision="ACCEPT_DRAFT"
                    )
                    instance.invoke.return_value = MagicMock(content="Sys 2")
                    return instance
                else:
                    return sys1_instance
            
            MockChat.side_effect = side_effect
            
            initial_state = {"query": "What is 2+2?", "cognitive_trace": []}
            result = dual_process_agent.invoke(initial_state)
            
            self.assertEqual(result["final_answer"], "It costs $0.10.")
            self.assertEqual(result["monitor_evaluation"], "ACCEPT_DRAFT")

    def test_intervene_route(self):
        with patch('nodes.ChatOpenAI') as MockChat:
            sys1_instance = MagicMock()
            sys1_instance.invoke.return_value = MagicMock(content="It costs $0.10.")
            
            def side_effect(*args, **kwargs):
                instance = MagicMock()
                instance.invoke.return_value = MagicMock(content="Calculated to be $0.05.")
                instance.with_structured_output.return_value.invoke.return_value = MonitorDecision(
                    reasoning="This is the bat and ball trick.", decision="INTERVENE"
                )
                if kwargs.get("model") == "gpt-4o-mini":
                    return sys1_instance
                return instance
            
            MockChat.side_effect = side_effect
            
            initial_state = {"query": "Bat and ball problem", "cognitive_trace": []}
            result = dual_process_agent.invoke(initial_state)
            
            self.assertEqual(result["final_answer"], "Calculated to be $0.05.")
            self.assertEqual(result["monitor_evaluation"], "INTERVENE")
            # Should have step in trace from system 2
            nodes_traced = [x["node"] for x in result["cognitive_trace"]]
            self.assertIn("System 2: Analytic Agent", nodes_traced)

if __name__ == '__main__':
    unittest.main()
