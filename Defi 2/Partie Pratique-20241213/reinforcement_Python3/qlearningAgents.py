
from game import *
from learningAgents import ReinforcementAgent
from featureExtractors import *

import random, util, math

class QLearningAgent(ReinforcementAgent):
    def __init__(self, **args):
        ReinforcementAgent.__init__(self, **args)
        self.q_values = util.Counter()  # Nested dict with default value 0

    def getQValue(self, state, action):
        return self.q_values[(state, action)]

    def getValue(self, state):
        legalActions = self.getLegalActions(state)
        if not legalActions:
            return 0.0
        return max(self.getQValue(state, action) for action in legalActions)

    def getPolicy(self, state):
        legalActions = self.getLegalActions(state)
        if not legalActions:
            return None
        return max(legalActions, key=lambda action: self.getQValue(state, action))

    def getAction(self, state):
        legalActions = self.getLegalActions(state)
        if not legalActions:
            return None
        if util.flipCoin(self.epsilon):
            return random.choice(legalActions)
        return self.getPolicy(state)

    def update(self, state, action, nextState, reward):
        sample = reward + self.discount * self.getValue(nextState)
        self.q_values[(state, action)] = (1 - self.alpha) * self.getQValue(state, action) + self.alpha * sample

class ApproximateQAgent(QLearningAgent):
    def __init__(self, extractor='IdentityExtractor', **args):
        self.featExtractor = util.lookup(extractor, globals())()
        QLearningAgent.__init__(self, **args)
        self.weights = util.Counter()  # Weights for features

    def getQValue(self, state, action):
        features = self.featExtractor.getFeatures(state, action)
        return sum(self.weights[feature] * value for feature, value in features.items())

    def update(self, state, action, nextState, reward):
        features = self.featExtractor.getFeatures(state, action)
        difference = (reward + self.discount * self.getValue(nextState)) - self.getQValue(state, action)
        for feature, value in features.items():
            self.weights[feature] += self.alpha * difference * value

    def final(self, state):
        if self.episodesSoFar == self.numTraining:
            pass
