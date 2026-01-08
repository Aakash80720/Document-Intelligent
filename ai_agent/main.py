"""
Main entry point for Document Intelligence AI Agent.
Coordinates perception, decision, and action modules.
"""

from perception.perception import Perception
from decision.decision_maker import DecisionMaker
from action.action_executor import ActionExecutor

class AIAgent:
    def __init__(self):
        self.perception = Perception()
        self.decision_maker = DecisionMaker()
        self.action_executor = ActionExecutor()

    def step(self, document):
        observation = self.perception.observe(document)
        decision = self.decision_maker.decide(observation)
        self.action_executor.act(decision)

if __name__ == "__main__":
    agent = AIAgent()
    document = {}  # Replace with your document object
    agent.step(document)
