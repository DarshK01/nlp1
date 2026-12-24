import numpy as np

# Initial weights and training data
W = np.array([1.0, -1.0, 0.0, 0.5])

Xi = [
    np.array([1.0, -2.0, 0.0, -1.0]),
    np.array([0.0, 1.5, 0.5, -1.0])
]

d = [-1.0, 1.0]
C = 1.0

Error = 1.0
iteration = 0
epoch = 0
i = 0
error = 0.0
max_iterations = 1000

while Error != 0.0 and iteration < max_iterations:
    # Calculate net input
    net = np.dot(W, Xi[i])

    # Bipolar continuous activation
    O = 2.0 / (1.0 + np.exp(-np.clip(net, -500, 500))) - 1.0

    # Calculate error
    error += 0.5 * ((d[i] - O) ** 2)
    Error = round(error, 1)

    print(f"Error after sample {i + 1}: {Error:.1f}")

    # Weight update without derivative
    dw = C * (d[i] - O) * Xi[i]
    W = W + dw

    iteration += 1
    i += 1

    # End of one epoch
    if i == len(Xi):
        i = 0
        epoch += 1
        print(f"Error after epoch {epoch}: {Error:.1f}")
        error = 0.0

print("\nFinal Weight Matrix:", W)
print("Cycle epoch counter:", epoch)
print("Iteration:", iteration)

if iteration >= max_iterations:
    print("Maximum iteration limit reached.")
