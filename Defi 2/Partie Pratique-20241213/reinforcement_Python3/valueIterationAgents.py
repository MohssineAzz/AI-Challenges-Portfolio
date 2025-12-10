
import mdp, util

from learningAgents import ValueEstimationAgent

class ValueIterationAgent(ValueEstimationAgent):
    def __init__(self, mdp, discount=0.9, iterations=100):
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter()  # A dict-like object with default value 0

        # Perform value iteration
        for _ in range(iterations):
            new_values = util.Counter()
            for state in mdp.getStates():
                if not mdp.getPossibleActions(state):  # No actions available
                    new_values[state] = 0
                else:
                    new_values[state] = max(
                        sum(prob * (mdp.getReward(state, action, next_state) +
                                    self.discount * self.values[next_state])
                            for next_state, prob in mdp.getTransitionStatesAndProbs(state, action))
                        for action in mdp.getPossibleActions(state)
                    )
            self.values = new_values

    def getValue(self, state):
        return self.values[state]

    def getQValue(self, state, action):
        return sum(prob * (self.mdp.getReward(state, action, next_state) +
                           self.discount * self.values[next_state])
                   for next_state, prob in self.mdp.getTransitionStatesAndProbs(state, action))

    def getPolicy(self, state):
        if not self.mdp.getPossibleActions(state):  # Terminal state
            return None
        return max(self.mdp.getPossibleActions(state),
                   key=lambda action: self.getQValue(state, action))

    def getAction(self, state):
        return self.getPolicy(state)
