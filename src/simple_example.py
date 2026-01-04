"""
Simple example showing how to use the solver programmatically.

This demonstrates the basic workflow without using the CLI interface.
"""

from potentials import HarmonicOscillator, InfiniteSquareWell, FiniteSquareWell
from solver_1d import SchrodingerSolver1D
from visualizer import visualize_1d
import matplotlib.pyplot as plt
import numpy as np


def example_1_basic_usage():
    print("Example 1: Basic Harmonic Oscillator")
    print("=" * 50)


    potential = HarmonicOscillator(omega=1.0)

    solver = SchrodingerSolver1D(
        potential=potential,
        x_min=-8.0,
        x_max=8.0,
        N=500,
        num_states=10
    )


    energies, wavefunctions = solver.solve()


    print("First 5 energy levels:")
    for i in range(5):
        print(f"  E_{i} = {energies[i]:.6f}")

    visualize_1d(solver)


def example_2_custom_plot():
    print("\nExample 2: Custom Plot - First 3 States of Infinite Well")
    print("=" * 50)

    potential = InfiniteSquareWell(L=1.0, x_center=0.5)


    solver = SchrodingerSolver1D(
        potential=potential,
        x_min=-0.5,
        x_max=1.5,
        N=500,
        num_states=5
    )
    energies, wavefunctions = solver.solve()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('First 3 States of Infinite Square Well', fontsize=14, fontweight='bold')

    for i in range(3):
        ax = axes[i]
        E, psi = solver.get_state(i)
        prob = solver.get_probability_density(i)

        # Plot wavefunction and probability
        ax.plot(solver.x, psi, 'b-', linewidth=2, label='ψ(x)')
        ax.plot(solver.x, prob, 'r--', linewidth=2, label='|ψ(x)|²')

        ax.set_xlabel('x', fontsize=11)
        ax.set_ylabel('Amplitude', fontsize=11)
        ax.set_title(f'n={i}, E={E:.4f}', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='k', linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    plt.show()


def example_3_parameter_sweep():
    print("\nExample 3: Parameter Sweep - How Energy Depends on Well Width")
    print("=" * 50)

    L_values = np.linspace(0.5, 2.0, 10)
    energies_vs_L = []

    for L in L_values:
        potential = InfiniteSquareWell(L=L, x_center=0.0)
        solver = SchrodingerSolver1D(
            potential=potential,
            x_min=-2.0,
            x_max=2.0,
            N=400,
            num_states=5
        )
        energies, _ = solver.solve()
        energies_vs_L.append(energies)

    energies_vs_L = np.array(energies_vs_L)

    # Plot
    plt.figure(figsize=(10, 6))
    for n in range(5):
        plt.plot(L_values, energies_vs_L[:, n], 'o-', linewidth=2, label=f'n={n}')

    plt.xlabel('Well Width L', fontsize=12)
    plt.ylabel('Energy', fontsize=12)
    plt.title('Energy Levels & Well Width in an Infinite Square Well ', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Add analytical curve of the ground state for comparison
    L_smooth = np.linspace(0.5, 2.0, 100)
    E0_analytical = np.pi**2 / (2 * L_smooth**2)
    plt.plot(L_smooth, E0_analytical, 'k--', linewidth=2, alpha=0.5, label='n=0 analytical plot')
    plt.legend()

    plt.tight_layout()
    plt.show()


def example_4_compare_potentials():
    print("\nExample 4: Comparing Different Potentials")
    print("=" * 50)

    potentials = [
        HarmonicOscillator(omega=1.0),
        InfiniteSquareWell(L=2.0, x_center=0.0),
        FiniteSquareWell(L=2.0, V0=10.0, x_center=0.0)
    ]

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle('Comparison of Different Potentials', fontsize=16, fontweight='bold')

    for i, potential in enumerate(potentials):
        # Create solver
        solver = SchrodingerSolver1D(
            potential=potential,
            x_min=-5.0,
            x_max=5.0,
            N=500,
            num_states=6
        )
        energies, wavefunctions = solver.solve()

        # Left column for potential and energy levels
        ax_left = axes[i, 0]
        V = potential(solver.x)
        V_plot = np.copy(V)
        V_plot[V_plot > 20] = 20  # Cap for plotting

        ax_left.plot(solver.x, V_plot, 'k-', linewidth=2, label='V(x)')

        # Plot first 5 energy levels
        for j in range(min(5, len(energies))):
            if energies[j] < 20:
                ax_left.axhline(energies[j], color=f'C{j}', linestyle='--', alpha=0.6)

        ax_left.set_ylabel('Energy', fontsize=11)
        ax_left.set_title(f'{potential.name}', fontsize=12, fontweight='bold')
        ax_left.set_ylim([-15, 20])
        ax_left.grid(True, alpha=0.3)
        ax_left.legend()

        # Right column for ground state wavefunction
        ax_right = axes[i, 1]
        E0, psi0 = solver.get_state(0)
        prob0 = solver.get_probability_density(0)

        ax_right.plot(solver.x, psi0, 'b-', linewidth=2, label='ψ₀(x)')
        ax_right.plot(solver.x, prob0, 'r--', linewidth=2, label='|ψ₀(x)|²')
        ax_right.axhline(0, color='k', linewidth=0.5, alpha=0.3)
        ax_right.set_ylabel('Amplitude', fontsize=11)
        ax_right.set_title(f'Ground State (E₀={E0:.4f})', fontsize=12)
        ax_right.legend()
        ax_right.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel('x', fontsize=11)
    axes[-1, 1].set_xlabel('x', fontsize=11)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    print("\nChoose an example to run:")
    print("  [1] Harmonic oscillator")
    print("  [2] First 3 states of infinite well")
    print("  [3] Energy & well width modifications")
    print("  [4] Potential side by side comparison")
    print("  [5] Run all examples")

    choice = input("\nEnter choice (1-5): ").strip()

    if choice == '1':
        example_1_basic_usage()
    elif choice == '2':
        example_2_custom_plot()
    elif choice == '3':
        example_3_parameter_sweep()
    elif choice == '4':
        example_4_compare_potentials()
    elif choice == '5':
        print("\n" + "=" * 50)
        example_2_custom_plot()
        print("\n" + "=" * 50)
        example_3_parameter_sweep()
        print("\n" + "=" * 50)
        example_4_compare_potentials()
        print("\n" + "=" * 50)
        example_1_basic_usage()  
    else:
        print("Invalid choice. Running Example 1 (harmonic osciallator)")
        example_1_basic_usage()
