import numpy as np
from typing import Literal

class HebbianNetwork:
    """Single-layer Hebbian Learning Network."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        learning_rate: float = 1.0
    ):
        self.c = learning_rate
        self.weights = np.zeros((output_dim, input_dim))

    @staticmethod
    def _step_activation(x: np.ndarray) -> np.ndarray:
        """Bipolar step function with outputs -1 or 1."""
        return np.where(x >= 0, 1.0, -1.0)

    @staticmethod
    def _sigmoid_activation(x: np.ndarray) -> np.ndarray:
        """Sigmoid activation function."""
        x = np.clip(x, -500, 500)
        return 1.0 / (1.0 + np.exp(-x))

    def _activate(
        self,
        net_input: np.ndarray,
        mode: str
    ) -> np.ndarray:
        """Apply the selected activation function."""
        if mode == "discrete":
            return self._step_activation(net_input)
        elif mode == "continuous":
            return self._sigmoid_activation(net_input)
        else:
            raise ValueError(f"Unknown activation mode: {mode}")

    def train_pattern(
        self,
        x: np.ndarray,
        activation_mode: Literal["discrete", "continuous"] = "discrete"
    ) -> np.ndarray:
        """Train on a single input pattern using Hebbian learning."""
        x_col = x.reshape(-1, 1)
        net_input = np.dot(self.weights, x_col)
        y = self._activate(net_input, mode=activation_mode)

        delta_w = self.c * np.dot(y, x_col.T)
        self.weights += delta_w

        return self.weights

    def train_batch(
        self,
        X: np.ndarray,
        activation_mode: Literal["discrete", "continuous"] = "discrete"
    ) -> np.ndarray:
        """Train sequentially on multiple input patterns."""
        for pattern in X:
            self.train_pattern(pattern, activation_mode)
        return self.weights


def get_vector_input(dim: int, prompt: str) -> np.ndarray:
    """Read and validate a numeric input vector."""
    while True:
        user_input = input(
            f"{prompt} ({dim} space-separated numbers): "
        )
        try:
            arr = np.array([float(v) for v in user_input.split()])
            if len(arr) != dim:
                print(f"Error: Expected {dim} values, got {len(arr)}.")
                continue
            return arr
        except ValueError:
            print("Error: Invalid numeric input. Try again.")


def main_menu():
    """Interactive menu for Hebbian network training."""
    print("Welcome to the Hebbian Network Training Interface!")

    try:
        input_dim = int(input("Enter Input Dimension: "))
        output_dim = int(input("Enter Output Dimension: "))
        lr = float(input("Enter Learning Rate (default 1.0): ") or 1.0)

        if input_dim <= 0 or output_dim <= 0 or lr < 0:
            raise ValueError

    except ValueError:
        print("Invalid values. Using a 3x3 network, learning rate = 1.0.")
        input_dim, output_dim, lr = 3, 3, 1.0

    net = HebbianNetwork(input_dim, output_dim, lr)

    while True:
        print("\n" + "=" * 40)
        print("HEBBIAN NETWORK MENU")
        print("=" * 40)
        print("1. Train Single Pattern (Discrete Activation)")
        print("2. Train Single Pattern (Continuous Activation)")
        print("3. Train Multi-Pattern Batch (Discrete Activation)")
        print("4. Print Current Weights Matrix")
        print("5. Reset Weight Matrix to Zeros")
        print("6. Exit Program")
        print("=" * 40)

        choice = input("Select an option (1-6): ").strip()

        if choice == '1':
            pattern = get_vector_input(input_dim, "Enter training vector")
            w = net.train_pattern(pattern, "discrete")
            print("\nPattern trained successfully.\nUpdated Weights:\n", w)

        elif choice == '2':
            pattern = get_vector_input(input_dim, "Enter training vector")
            w = net.train_pattern(pattern, "continuous")
            print("\nPattern trained successfully.\nUpdated Weights:\n",
                  np.round(w, 4))

        elif choice == '3':
            try:
                num_patterns = int(input("How many patterns in this batch? "))
                if num_patterns <= 0:
                    raise ValueError("Batch size must be positive.")

                batch = []
                for i in range(num_patterns):
                    pattern = get_vector_input(
                        input_dim, f"Enter pattern {i + 1}/{num_patterns}"
                    )
                    batch.append(pattern)

                w = net.train_batch(
                    np.array(batch), activation_mode="discrete"
                )
                print("\nBatch completed successfully.\nFinal Weights:\n", w)

            except ValueError as e:
                print("Invalid batch entry:", e)

        elif choice == '4':
            print("\nCurrent Network Weights Matrix:\n",
                  np.round(net.weights, 4))

        elif choice == '5':
            net.weights = np.zeros((output_dim, input_dim))
            print("\nWeight matrix successfully reset to zeros.")

        elif choice == '6':
            print("\nShutting down the network simulation. Goodbye!")
            break
        else:
            print("Invalid menu choice. Please select a valid index (1-6).")
if __name__ == "__main__":
    main_menu()
