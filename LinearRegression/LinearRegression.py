import numpy as np


class LinearRegression:
    def __init__(self, features):
        self.w = [0.0] * features
        self.b  = 0
        self.steps = 1000
        self.learningRate = 0.1
        self.minStepSize = 1e-5

    def predict(self, X):
        return X @ self.w + self.b

    def cost(self, X, y):
        error = self.predict(X) - y
        return np.mean(error ** 2)
    def gradient(self, X, y):
        error = self.predict(X) - y
        dw = 2 * (X.T @ error) / len(y)
        db = 2  * np.mean(error)
        return dw, db

    def train(self, X, y):
        for i in range(self.steps):
            dw, db = self.gradient(X, y)
            self.w -= self.learningRate * dw
            self.b -= self.learningRate * db
            print(np.sqrt(self.cost(X, y)))

    
    