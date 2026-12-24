import numpy as np

def initialize_network():
    """Initialize weights, training inputs, and target outputs."""
    weights = np.array([1.0, 1.0, 0.0, 0.5])

    inputs = np.array([
        [1.0, 2.0, 1.0, 0.0],
        [0.0, 1.5, 0.5, -1.0]
    ])

    targets = np.array([-1.0, 1.0])
    learning_rate = 0.5

    return weights, inputs, targets, learning_rate


def run_single_epoch(weights, inputs, targets, learning_rate, epoch_num):
    """Train the network on all samples once."""
    print(f"\n========== STARTING EPOCH {epoch_num} ==========")

    total_epoch_error = 0.0

    for i in range(len(inputs)):
        xi = inputs[i]
        target = targets[i]

        net = np.dot(weights, xi)
        output = 1.0 if net > 0 else -1.0

        sample_error = learning_rate * ((target - output) ** 2)
        total_epoch_error += sample_error

        weight_change = learning_rate * (target - output) * xi
        weights = weights + weight_change

        print(f"\nSample {i + 1}:")
        print(f" Inputs: {xi}")
        print(f" Weighted Sum: {net:.1f}")
        print(f" Predicted Output: {output:.0f} (Target: {target:.0f})")
        print(f" Sample Error: {sample_error:.1f}")
        print(f" Weight Change: {weight_change}")
        print(f" Updated Weights: {weights}")

    print(f"\nTotal Error for Epoch {epoch_num}: {total_epoch_error:.1f}")

    return weights, total_epoch_error


def main():
    weights, inputs, targets, learning_rate = initialize_network()
    epoch_counter = 0

    while True:
        print("\n" + "=" * 40)
        print("       PERCEPTRON TRAINING MENU")
        print("=" * 40)
        print("1. View Current Model Status (Weights & Data)")
        print("2. Run Next Training Epoch")
        print("3. Run Training Until Convergence (Max 5 Epochs)")
        print("4. Reset Model Weights & Epoch Counter")
        print("5. Exit Program")
        print("=" * 40)

        choice = input("Enter your choice (1-5): ").strip()

        if choice == '1':
            print("\nCURRENT STATUS:")
            print(f" Current Epoch: {epoch_counter}")
            print(f" Current Weights: {weights}")
            print(f" Learning Rate: {learning_rate}")
            print(f" Training Inputs:\n{inputs}")
            print(f" Target Outputs: {targets}")

        elif choice == '2':
            epoch_counter += 1
            weights, error = run_single_epoch(
                weights, inputs, targets, learning_rate, epoch_counter
            )

            if error == 0:
                print("\nSuccess! The network has perfectly learned the dataset.")

        elif choice == '3':
            print("\nRunning full training loop...")
            max_epochs = 5
            converged = False

            for _ in range(max_epochs):
                epoch_counter += 1
                weights, error = run_single_epoch(
                    weights, inputs, targets, learning_rate, epoch_counter
                )

                if error == 0:
                    print("\nConvergence reached! Error is 0. Training stopped.")
                    converged = True
                    break

            if not converged:
                print(
                    f"\nWarning: Reached maximum training limit of "
                    f"{max_epochs} epochs without fully solving."
                )

        elif choice == '4':
            weights, inputs, targets, learning_rate = initialize_network()
            epoch_counter = 0
            print("\nModel successfully reset to original starting weights!")

        elif choice == '5':
            print("\nGoodbye! Thanks for learning AI fundamentals.")
            break

        else:
            print("\nInvalid choice! Please enter a number between 1 and 5.")


if __name__ == "__main__":
    main()
