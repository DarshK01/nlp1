import numpy as np
import matplotlib.pyplot as plt
import sys

# 1. Global Setup Configuration
z_min, z_max, sample_steps = -4.0, 4.0, 400
z = np.linspace(z_min, z_max, sample_steps)


def update_global_range():
    """Reinitialize the input space vector."""
    global z
    z = np.linspace(z_min, z_max, sample_steps)


# 2. Activation Functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def bipolar_binary(x):
    return np.where(x >= 0, 1, -1)


def unipolar_binary(x):
    return np.where(x >= 0, 1, 0)


def tanh(x):
    return np.tanh(x)


def relu(x):
    return np.maximum(0, x)


def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


# 3. Custom Range Configuration
def configure_custom_range():
    global z_min, z_max, sample_steps

    print("\n--- [3] Configure Custom Input Space Bounds ---")
    print(f"Current: Min={z_min}, Max={z_max}, Samples={sample_steps}")

    try:
        new_min = float(input("Enter new minimum value: ").strip())
        new_max = float(input("Enter new maximum value: ").strip())

        if new_min >= new_max:
            print("Error: Minimum must be less than maximum.")
            return

        new_steps = int(input("Enter number of sample points: ").strip())

        if new_steps <= 1:
            print("Error: Sample count must exceed 1.")
            return

        z_min, z_max, sample_steps = new_min, new_max, new_steps
        update_global_range()
        print("Success: Evaluation domain updated.")

    except ValueError:
        print("Error: Please supply valid numerical values.")

# 4. Plot a Single Activation Function
def plot_single_function():
    print("\n--- [1] Choose Individual Activation Function ---")

    menu_options = {
        '1': ('Sigmoid', sigmoid, 'b'),
        '2': ('Bipolar Binary', bipolar_binary, 'r'),
        '3': ('Unipolar Binary', unipolar_binary, 'g'),
        '4': ('Tanh', tanh, 'm'),
        '5': ('ReLU', relu, 'c'),
        '6': ('Softmax', softmax, 'orange')
    }

    for key, value in menu_options.items():
        print(f"[{key}] {value[0]}")

    print("[B] Return to Main Menu")
    choice = input("Select function code: ").strip()

    if choice.upper() == 'B':
        return

    if choice in menu_options:
        title, func, color = menu_options[choice]
        vals = func(z)

        plt.figure(figsize=(8, 5))
        plt.plot(z, vals, label=title, color=color, linewidth=2)
        plt.title(
            f'{title} Function (Domain: [{z_min}, {z_max}])',
            fontsize=12,
            fontweight='bold'
        )
        plt.xlabel('Input Variable (z)')
        plt.ylabel('Output Value')
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.show()

    else:
        print("Selection error: Unknown function identifier.")


# 5. Plot All Activation Functions in a Grid
def plot_all_grid():
    print("\nGenerating 2x3 subplot matrix...")

    fig, axes  = plt.subplots(2, 3, figsize=(15, 10))

    # First row
    axes [0, 0].plot(z, sigmoid(z), label='Sigmoid', color='b')
    axes [0, 0].set_title('Sigmoid Activation Function')

    axes [0, 1].plot(z, bipolar_binary(z), label='Bipolar Binary', color='r')
    axes [0, 1].set_title('Bipolar Binary Activation Function')

    axes [0, 2].plot(z, unipolar_binary(z), label='Unipolar Binary', color='g')
    axes [0, 2].set_title('Unipolar Binary Activation Function')

    # Second row
    axes [1, 0].plot(z, tanh(z), label='Tanh', color='m')
    axes [1, 0].set_title('Tanh Activation Function')

    axes [1, 1].plot(z, relu(z), label='ReLU', color='c')
    axes [1, 1].set_title('ReLU Activation Function')

    axes [1, 2].plot(z, softmax(z), label='Softmax', color='orange')
    axes [1, 2].set_title('Softmax Activation Function')

    # Common settings
    for row in axes :
        for ax in row:
            ax.set_xlabel('Input Variable (z)')
            ax.set_ylabel('Output Value')
            ax.grid(True, linestyle=':', alpha=0.5)
            ax.legend(loc='upper left')

    plt.tight_layout()
    plt.show()


# 6. Main Application Loop
def run_engine():
    while True:
        print("\n" + "=" * 45)
        print("\tACTIVATION FUNCTION INTERACTIVE ENGINE")
        print("=" * 45)
        print(f"Range: [{z_min}, {z_max}] | Resolution: {sample_steps} Steps")
        print("-" * 45)
        print("[1] Select and plot a single activation function")
        print("[2] Display all 6 activations (2x3 Grid)")
        print("[3] Set custom user-defined range properties")
        print("[4] Exit Application")
        print("=" * 45)

        user_selection = input("Action selection index (1-4): ").strip()

        if user_selection == '1':
            plot_single_function()
        elif user_selection == '2':
            plot_all_grid()
        elif user_selection == '3':
            configure_custom_range()
        elif user_selection == '4':
            print("\nExiting. Goodbye!")
            sys.exit()
        else:
            print("Selection error: Enter a number between 1 and 4.")


if __name__ == "__main__":
    run_engine()
