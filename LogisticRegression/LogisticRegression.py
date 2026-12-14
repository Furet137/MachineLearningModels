import numpy as np


class LogisticRegression:
    def __init__(self, features):
        self.w = [0.0] * len(features)
        self.b = 0
        self.steps = 1000
        self.learning_rate = 0.01
        self.minStepSize = 1e-5
        self.boolThreshold = 0.5
        self.completedTraining = False
    def predict(self, x):
        logsOdds = self.w * x + self.b
        p = np.exp(logsOdds) / (1 + np.exp(logsOdds))
        return p > self.boolThreshold
    def train(self, X, Y):
        logsOdds = self.w * X + self.b
        p = np.exp(logsOdds) / (1 + np.exp(logsOdds))

        dw = np.sum((p - Y) * X) / len(Y)
        db = np.sum(p - Y) / len(Y)

        wStep = (self.learning_rate * dw)
        bStep = (self.learning_rate * db)
        if(wStep < self.minStepSize and bStep < self.minStepSize):
            self.completedTraining = True
        self.w = self.w - wStep
        self.b = self.b - bStep
    def startTraining(self, X, Y):
        while(not self.completedTraining):
              self.train(X, Y)
        print("Final w value : " + str(self.w))
        print("Final b value : " + str(self.b))


        

    