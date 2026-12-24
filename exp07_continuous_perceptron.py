import numpy as np

# Default hyperparameters
hyperparameters = {
    "C": 1.0,
    "W": np.array([1.0, -1.0, 0.0, 0.5])
}

# Default training data
Xi = [
    np.array([1.0, -2.0, 0.0, -1.0]),
    np.array([0.0, 1.5, 0.5, -1.0])
]

d = [-1.0, 1.0]


def bipolar_activation(net):
    net = np.clip(net, -500, 500)
    return 2.0 / (1.0 + np.exp(-net)) - 1.0


def draw_text_graph(error_history):
    if not error_history:
        return

    print("\nError over Iterations")
    max_error = max(error_history)

    for idx, err in enumerate(error_history):
        if max_error > 0:
            bar_length = int((err / max_error) * 30)
        else:
            bar_length = 0

        print(f"Iter {idx + 1:02d} ({err:.2f}) | "
              f"{'x' * bar_length}")


def save_results_to_file(mode_name, W_final, epoch, iteration, logs):
    filename = (
        f"lab_notes_{mode_name.lower().replace(' ', '_')}.txt"
    )

    try:
        with open(filename, "w", encoding="utf-8") as file:
            file.write(f"Lab Notes: {mode_name}\n")
            file.write(f"Learning rate C: {hyperparameters['C']}\n")
            file.write(
                f"Initial weights: "
                f"{hyperparameters['W'].tolist()}\n\n"
            )

            file.write("Step Log\n")
            for log in logs:
                file.write(log + "\n")

            file.write("\nFinal Results\n")
            file.write(f"Final weights: {W_final.tolist()}\n")
            file.write(f"Epoch count: {epoch}\n")
            file.write(f"Total steps: {iteration}\n")

        print(f"Results saved to {filename}")

    except OSError as exc:
        print(f"Could not save file: {exc}")


def configure_hyperparameters():
    print("\n--- Edit Setup Values ---")
    print("Current C:", hyperparameters["C"])
    print("Current weights:", hyperparameters["W"])

    try:
        c_input = input(
            "New learning rate (Enter to keep current): "
        ).strip()

        if c_input:
            new_c = float(c_input)
            if new_c <= 0:
                print("Learning rate must be positive.")
                return
            hyperparameters["C"] = new_c

        w_input = input(
            "Enter 4 initial weights separated by spaces "
            "(Enter to keep current): "
        ).strip()

        if w_input:
            parsed_w = [float(value) for value in w_input.split()]

            if len(parsed_w) != 4:
                print("Exactly 4 weights are required.")
                return

            hyperparameters["W"] = np.array(parsed_w)

        print("Setup values updated.")

    except ValueError:
        print("Invalid numeric input.")


def configure_dataset():
    global Xi, d

    print("\n--- Input Custom Dataset ---")

    try:
        num_patterns = int(input("Number of patterns: "))

        if num_patterns <= 0:
            print("Enter at least one pattern.")
            return

        feature_count = len(hyperparameters["W"])
        new_Xi = []
        new_d = []

        for idx in range(num_patterns):
            print(f"\nPattern {idx + 1}")

            values = [
                float(value)
                for value in input(
                    f"Enter {feature_count} input values: "
                ).split()
            ]

            if len(values) != feature_count:
                print("Incorrect number of features. Dataset unchanged.")
                return

            target = float(input("Desired output (-1 to 1): "))

            new_Xi.append(np.array(values))
            new_d.append(target)

        Xi = new_Xi
        d = new_d
        print("Dataset updated successfully.")

    except ValueError:
        print("Invalid numeric input. Dataset unchanged.")


def run_network(use_derivative=False):
    mode_name = (
        "Delta Rule with Derivative"
        if use_derivative
        else "Original Image Rule"
    )

    print(f"\n--- Running: {mode_name} ---")

    W = hyperparameters["W"].copy()
    C = hyperparameters["C"]

    iteration = 0
    epoch = 0
    sample_index = 0
    epoch_error = 0.0
    error_history = []
    logs = []

    max_iterations = 1000
    Error = 1.0

    while Error != 0.0 and iteration < max_iterations:
        x = Xi[sample_index]
        target = d[sample_index]

        # Forward pass
        net = np.dot(W, x)
        O = bipolar_activation(net)

        # Accumulate squared error for this epoch
        sample_error = 0.5 * (target - O) ** 2
        epoch_error += sample_error
        Error = round(epoch_error, 1)

        # Compute weight update
        if use_derivative:
            derivative = 0.5 * (1.0 - O ** 2)
            dw = C * (target - O) * derivative * x
        else:
            dw = C * (target - O) * x

        W += dw
        iteration += 1

        log = (
            f"Step {iteration:02d} | Sample {sample_index + 1} | "
            f"Output: {O:.4f} | Error: {Error:.1f}"
        )

        print(log)
        logs.append(log)
        error_history.append(sample_error)

        sample_index += 1

        # End of an epoch
        if sample_index == len(Xi):
            sample_index = 0
            epoch += 1
            print(f"Error after epoch {epoch}: {Error:.1f}")
            epoch_error = 0.0

    print("\nFinal Weights:",
          [round(value, 4) for value in W])
    print("Epoch Count:", epoch)
    print("Total Steps:", iteration)

    if iteration >= max_iterations and Error != 0.0:
        print("Maximum iteration limit reached.")

    draw_text_graph(error_history)

    save_choice = input(
        "\nSave results to a text file? (y/n): "
    ).strip().lower()

    if save_choice == "y":
        save_results_to_file(
            mode_name, W, epoch, iteration, logs
        )

def main_menu():
    while True:
        print("\n" + "=" * 44)
        print("       LAB EXPERIMENT 7: NEURAL NETS")
        print("=" * 44)
        print("Weights:", hyperparameters["W"].tolist())
        print("Dataset size:", len(Xi), "samples")
        print("-" * 44)
        print("1. Run original rule (without derivative)")
        print("2. Run delta rule with derivative")
        print("3. Change learning rate and initial weights")
        print("4. Enter custom training dataset")
        print("5. Exit")
        print("=" * 44)

        choice = input("Enter choice (1-5): ").strip()

        if choice == "1":
            run_network(use_derivative=False)

        elif choice == "2":
            run_network(use_derivative=True)

        elif choice == "3":
            configure_hyperparameters()

        elif choice == "4":
            configure_dataset()

        elif choice == "5":
            print("Program closed. Goodbye!")
            break

        else:
            print("Invalid choice. Select an option from 1 to 5.")

if __name__ == "__main__":
    main_menu()
