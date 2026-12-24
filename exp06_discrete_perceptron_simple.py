import numpy as np
import pandas as pd

# Initialize weight vector W and input data Xi
W = np.array([1.0, -1.0, 0.0, 0.5])
Xi = np.array([
    [1.0, -2.0, -1.0, 0.0],
    [0.0, 1.5, 0.5, -1.0]
])

d = np.array([-1.0, -1.0])  # Desired outputs
Error = 1.0
error = 0.0
j = 0  # Epoch counter
learning_rate = 0.5

# Training loop
while Error != 0.0:
    error = 0.0

    for i in range(len(Xi)):
        # Calculate weighted sum
        net = np.dot(W, Xi[i])

        # Threshold activation function
        if net > 0:
            o = 1.0
        else:
            o = -1.0

        # Calculate squared error
        error += learning_rate * ((d[i] - o) ** 2)

        # Update weights using the delta rule
        dw = learning_rate * (d[i] - o) * Xi[i]
        W = W + dw

        print(f"Error after sample {i + 1}: {round(error, 1)}")

    Error = round(error, 1)
    print(f"Error after epoch {j + 1}: {Error}")

    j += 1

    # Stop when converged or after 3 epochs
    if j >= 3 or Error == 0.0:
        break

print("\nFinal weights:", W)
print("Training completed.")
