# AUTHOR : Muhammad Waleed Akram (2023-EE-165)

import numpy as np

"""
LogisticRegression: binary classifier using gradient descent.
The model learns weights and bias by minimizing the binary cross-
entropy loss (log loss) via batch gradient descent.
"""

class LogisticRegression:
    def __init__(self, learning_rate=0.01, num_iterations=1000):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.weights = None
        self.bias = None

    def sigmoid(self, z):
        """
        Sigmoid activation function:
        sigma(z) = 1 / (1 + exp(-z))   [Eq. 1]
        Maps any real number to the (0, 1) interval, interpreted as a probability.
        """
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        """
        Train the logistic regression model using full-batch gradient descent.
        Parameters are updated to minimize the binary cross-entropy loss:
        J(w,b) = -(1/m) * sum[ y log(y_hat) + (1-y) log(1-y_hat) ]   [Eq. 3]
        The gradients used in the update are derived from this loss.
        """
        num_samples, num_features = X.shape # returns num of passengers and num of features(like embarkes,age etc there are 12) so (891,12)
        self.weights = np.zeros(num_features)
        self.bias = 0          

        for _ in range(self.num_iterations):
            # Forward pass: compute linear combination and then sigmoid
            linear_model = np.dot(X, self.weights) + self.bias   # [Eq. 2] => z = w^T x + b 
            y_predicted = self.sigmoid(linear_model)             # [Eq. 1] => it gives y_hat 

            # Gradients of the loss with respect to weights and bias
            # dw = (1/m) * X^T (y_predicted - y)   [Eq. 4]
            dw = (1 / num_samples) * np.dot(X.T, (y_predicted - y))
            # db = (1/m) * sum(y_predicted - y)    [Eq. 5]
            db = (1 / num_samples) * np.sum(y_predicted - y)

            # Update parameters using the gradient descent rule [Eq. 6]
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict_proba(self, X):
        """
        Computed as sigmoid(w^T x + b).
        """
        linear_model = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_model)

    def predict(self, X, threshold=0.5):
        """
        Return binary class predictions (0 or 1) by thresholding
        the predicted probabilities at 0.5.
        """
        y_predicted_proba = self.predict_proba(X)
        return (y_predicted_proba >= threshold).astype(int)
    

"""
predict_proba returns the probabilites actually after solving wTx+b lets says are 
[0.92 , 0.45 , 0.77 , 0.8] but we need in 1--> survived and 0--> not survived so 
we will set threshold at 0.5 so if the value is greater than or equal to 0.5 then 
we will say that the passenger survived (1) otherwise not survived (0).

"""