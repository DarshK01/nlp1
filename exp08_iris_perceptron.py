import sys
import subprocess
import numpy as np

try:
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    from sklearn.linear_model import Perceptron
except ImportError:
    print("Installing scikit-learn...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "scikit-learn"
    ])
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    from sklearn.linear_model import Perceptron


class ScratchPerceptron:
    def __init__(self, learning_rate=0.1, epochs=100):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        num_samples, num_features = X.shape
        self.weights = np.zeros(num_features)
        self.bias = 0.0

        for epoch in range(self.epochs):
            for idx, x_i in enumerate(X):
                net_input = np.dot(x_i, self.weights) + self.bias
                y_predicted = 1 if net_input >= 0 else 0

                update = self.lr * (y[idx] - y_predicted)

                if update != 0.0:
                    self.weights += update * x_i
                    self.bias += update

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return np.where(linear_output >= 0, 1, 0)


# Dataset preparation
iris = load_iris()
X = iris.data[:100]
y = iris.target[:100]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("--- Training Single Layer Perceptron Variants ---")

# Approach A: Scratch implementation
custom_model = ScratchPerceptron(learning_rate=0.1, epochs=100)
custom_model.fit(X_train, y_train)

custom_preds = custom_model.predict(X_test)
custom_acc = accuracy_score(y_test, custom_preds)

print(f"Scratch Implementation Accuracy : {custom_acc * 100:.1f}%")
print(f"Scratch Final Weights Vector    : {custom_model.weights}")
print(f"Scratch Final Bias Scalar      : {custom_model.bias}\n")

# Approach B: Scikit-learn implementation
sklearn_model = Perceptron(
    max_iter=100, eta0=0.1, random_state=42
)
sklearn_model.fit(X_train, y_train)

sklearn_preds = sklearn_model.predict(X_test)
sklearn_acc = accuracy_score(y_test, sklearn_preds)

print(f"Scikit-Learn Model Accuracy     : {sklearn_acc * 100:.1f}%")
print(f"Scikit-Learn Final Weights      : {sklearn_model.coef_[0]}")
print(f"Scikit-Learn Final Bias         : {sklearn_model.intercept_[0]}")
