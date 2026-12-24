import numpy as np

# Initial core parameters
W = np.array([[1.0, -1.0, 0.0, 0.5]]).T

Xi = np.array([
    [1.0, -2.0, -1.0, 0.0],
    [0.0, 1.5, 0.5, -1.0]
])

d = np.array([-1.0, -1.0])
learning_rate = 0.5
activation_type = "threshold"


def activate(net, act_type):
    if act_type == "threshold":
        return 1.0 if net > 0 else -1.0

    elif act_type == "sigmoid":
        return 1.0 / (1.0 + np.exp(-float(np.clip(net, -500, 500))))

    elif act_type == "relu":
        return max(0.0, float(net))

    return 0.0


def run_training(epochs):
    global W

    curr_W = W.copy()

    print(
        f"\n--- Training for {epochs} Epochs "
        f"(LR: {learning_rate}, Activation: {activation_type}) ---"
    )

    for epoch in range(1, epochs + 1):
        print(f"\n[Epoch {epoch}]")
        error = 0.0

        for i in range(len(Xi)):
            net = np.dot(curr_W.T, Xi[i]).item()
            output = activate(net, activation_type)

            error += learning_rate * ((d[i] - output) ** 2)

            # Delta rule weight update
            dw = (
                learning_rate * (d[i] - output) * Xi[i]
            ).reshape(-1, 1)

            curr_W += dw

            print(
                f"Sample {i + 1} -> Net: {net:.2f}, "
                f"Output: {output:.2f}, "
                f"Running Error: {error:.2f}"
            )

        epoch_error = round(error, 2)
        print(f"Error after epoch {epoch}: {epoch_error}")

        if epoch_error == 0.0:
            print("Convergence achieved early!")
            break

    W = curr_W.copy()
    print("\nUpdated Weight Matrix:")
    print(W)


def main():
    global learning_rate, activation_type, Xi, d

    while True:
        print("\n" + "=" * 45)
        print("       PERCEPTRON TRAINING MENU")
        print("=" * 45)
        print(f"1. Change Learning Rate (Current: {learning_rate})")
        print(f"2. Change Activation Function (Current: {activation_type})")
        print("3. Add Training Sample")
        print("4. Train Network")
        print("5. Exit")
        print("=" * 45)

        choice = input("Enter your choice (1-5): ").strip()

        if choice == '1':
            try:
                new_lr = float(input("Enter new learning rate: "))
                if new_lr <= 0:
                    print("Learning rate must be positive.")
                else:
                    learning_rate = new_lr
                    print("Learning rate updated.")
            except ValueError:
                print("Invalid learning rate.")

        elif choice == '2':
            print("1. Threshold")
            print("2. Sigmoid")
            print("3. ReLU")
            opt = input("Choose activation function: ").strip()

            activation_type = {
                "1": "threshold",
                "2": "sigmoid",
                "3": "relu"
            }.get(opt, activation_type)

            print("Current activation:", activation_type)

        elif choice == '3':
            try:
                feat = [
                    float(x)
                    for x in input(
                        "Enter 4 comma-separated numbers: "
                    ).split(",")
                ]
                target = float(input("Enter target value (-1 or 1): "))

                if len(feat) != 4:
                    print("Error: Exactly 4 features are required.")
                elif target not in (-1.0, 1.0):
                    print("Error: Target must be -1 or 1.")
                else:
                    Xi = np.vstack([Xi, feat])
                    d = np.append(d, target)
                    print("Sample added successfully.")

            except ValueError:
                print("Invalid input format.")

        elif choice == '4':
            try:
                ep = int(input("Number of epochs to run: "))

                if ep <= 0:
                    print("Enter a positive number of epochs.")
                else:
                    run_training(ep)

            except ValueError:
                print("Please enter a valid integer.")

        elif choice == '5':
            print("Exiting program. Goodbye!")
            break

        else:
            print("Invalid choice. Enter a number between 1 and 5.")


if __name__ == "__main__":
    main()
