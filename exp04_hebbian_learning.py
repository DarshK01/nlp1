import numpy as np
def step_function(x):
    """Step Activation Function (Discrete Hebbian Learning)."""
    return np.where(x >= 0, 1, -1)

def sigmoid(x):
    """Sigmoid Activation Function (Continuous Hebbian Learning)."""
    return 1 / (1 + np.exp(-x))

def hebbian_learning(X, activation="discrete"):
    """Hebbian Learning Rule: Updates the associative weight matrix."""
    W = np.zeros((X.shape[1], X.shape[1]))

    for i in range(X.shape[0]):
        xi = X[i].reshape(-1, 1)

        if activation == "discrete":
            yi = step_function(np.dot(W, xi))
        elif activation == "continuous":
            yi = sigmoid(np.dot(W, xi))
        else:
            raise ValueError("Invalid activation function selected")

        W += xi @ yi.T

    return W

# Input patterns (3 samples, 3 features each)
X = np.array([
    [1, -1, 1],
    [-1, 1, -1],
    [1, 1, -1]
])


# Discrete Hebbian Learning
W_discrete = hebbian_learning(X, activation="discrete")

# Continuous Hebbian Learning
W_continuous = hebbian_learning(X, activation="continuous")


print("Updated Weight Matrix (Discrete Hebbian Learning):")
print(W_discrete)

print("\nUpdated Weight Matrix (Continuous Hebbian Learning):")
print(W_continuous)
