def mcp_neuron(inputs, weights, threshold):
    """Generic McCulloch-Pitts neuron."""
    total = sum(x * w for x, w in zip(inputs, weights))
    return 1 if total >= threshold else 0

def AND_gate(x1, x2):
    return mcp_neuron([x1, x2], [1, 1], 2)

def OR_gate(x1, x2):
    return mcp_neuron([x1, x2], [1, 1], 1)

def NAND_gate(x1, x2):
    return mcp_neuron([x1, x2], [-1, -1], -1)

def NOR_gate(x1, x2):
    return mcp_neuron([x1, x2], [-1, -1], 0)

def NOT_gate(x1):
    return mcp_neuron([x1], [-1], 0)

if __name__ == "__main__":
    two_input_cases = [(0, 0), (0, 1), (1, 0), (1, 1)]

    print("AND Gate")
    for x1, x2 in two_input_cases:
        print(f"{x1} {x2} -> {AND_gate(x1, x2)}")

    print("\nOR Gate")
    for x1, x2 in two_input_cases:
        print(f"{x1} {x2} -> {OR_gate(x1, x2)}")

    print("\nNAND Gate")
    for x1, x2 in two_input_cases:
        print(f"{x1} {x2} -> {NAND_gate(x1, x2)}")

    print("\nNOR Gate")
    for x1, x2 in two_input_cases:
        print(f"{x1} {x2} -> {NOR_gate(x1, x2)}")

    print("\nNOT Gate")
    for x1 in [0, 1]:
        print(f"{x1} -> {NOT_gate(x1)}")
