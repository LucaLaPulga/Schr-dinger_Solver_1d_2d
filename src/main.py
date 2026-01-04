import argparse
import sys
from solver_1d import SchrodingerSolver1D
from solver_2d import SchrodingerSolver2D
from visualizer import visualize_1d, visualize_2d
from potentials import (
    POTENTIALS_1D, POTENTIALS_2D,
    HarmonicOscillator, InfiniteSquareWell, FiniteSquareWell,
    FreeParticle, DeltaFunctionPotential,
    HarmonicOscillator2D, InfiniteSquareWell2D
)


def print_header():
    """Header."""
    print(" " * 8 + "Time-Independent 1D and 2D Solver")
    print("=" * 60)
    print()


def select_dimension():
    """select dimension (1d or 2d)"""
    print("Select dimension:")
    print("  [1] 1D")
    print("  [2] 2D")

    while True:
        choice = input("\nEnter choice (1 or 2): ").strip()
        if choice == '1':
            return 1
        elif choice == '2':
            return 2
        else:
            print("Invalid choice. Please enter 1 or 2.")


def select_potential_1d():
    """Select 1d potential from selection."""
    print("\nSelect 1D potential:")
    print("  [1] Harmonic Oscillator")
    print("  [2] Infinite Square Well")
    print("  [3] Finite Square Well")
    print("  [4] Free Particle")
    print("  [5] Delta Function Potential")

    potentials = [
        ('harmonic', HarmonicOscillator()),
        ('infinite_well', InfiniteSquareWell()),
        ('finite_well', FiniteSquareWell()),
        ('free', FreeParticle()),
        ('delta', DeltaFunctionPotential())
    ]

    while True:
        choice = input("\nEnter choice (1-5): ").strip()
        if choice in ['1', '2', '3', '4', '5']:
            idx = int(choice) - 1
            return potentials[idx][1]
        else:
            print("Invalid choice. Please enter a number between 1 and 5.")


def select_potential_2d():
    """Select 2d potential from selection."""
    print("\nSelect 2D potential:")
    print("  [1] 2D Harmonic Oscillator")
    print("  [2] 2D Infinite Square Well (Particle in a Box)")

    potentials = [
        ('harmonic', HarmonicOscillator2D()),
        ('infinite_well', InfiniteSquareWell2D())
    ]

    while True:
        choice = input("\nEnter choice (1-2): ").strip()
        if choice in ['1', '2']:
            idx = int(choice) - 1
            return potentials[idx][1]
        else:
            print("Invalid choice. Please enter 1 or 2.")


def run_1d_solver(potential, num_states=10):
    """
    Run the 1d solver  with parameters the potential to use, and the number of energy states
    """
    print(f"\nInitializing 1D solver for {potential.name}:")
    print(f"Computing {num_states} lowest energy states:")

    # Create solver with appropriate grid adjusted depending on potential type
    if isinstance(potential, HarmonicOscillator):
        x_min, x_max = -8.0, 8.0
        N = 500
    elif isinstance(potential, (InfiniteSquareWell, FiniteSquareWell)):
        x_min, x_max = -3.0, 3.0
        N = 500
    elif isinstance(potential, DeltaFunctionPotential):
        x_min, x_max = -5.0, 5.0
        N = 600
    else:  # Free particle
        x_min, x_max = -5.0, 5.0
        N = 500

    solver = SchrodingerSolver1D(
        potential=potential,
        x_min=x_min,
        x_max=x_max,
        N=N,
        num_states=num_states
    )


    energies, wavefunctions = solver.solve()

    print(f"\nFirst energy levels:")
    for i in range(min(5, len(energies))):
        print(f"  E_{i} = {energies[i]:.6f}")

    print("Use sliders to:")
    print("  - Change quantum number n for different states viewing")
    print("  - Adjust potential parameters and see real-time updates")
    print()

    visualize_1d(solver)


def run_2d_solver(potential, num_states=10):
    """
    Run the 2D solver with interactive visualization with parameters the number of energy states and the potential
    """
    print(f"\nInitializing 2D solver for {potential.name}:")
    print(f"Computing {num_states} lowest energy states:")


    if isinstance(potential, HarmonicOscillator2D): # Harmonic oscillator
        x_min, x_max = -5.0, 5.0
        y_min, y_max = -5.0, 5.0
        Nx, Ny = 80, 80
    else:  # Infinite well
        x_min, x_max = -0.5, 2.5
        y_min, y_max = -0.5, 2.5
        Nx, Ny = 80, 80

    solver = SchrodingerSolver2D(
        potential=potential,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        Nx=Nx,
        Ny=Ny,
        num_states=num_states
    )

    energies, wavefunctions = solver.solve()

    print(f"\nFirst energy levels:")
    for i in range(min(5, len(energies))):
        print(f"  E_{i} = {energies[i]:.6f}")

    print("Use sliders to:")
    print("  - Change state index n to view different eigenstates")
    print("  - Adjust potential parameters")
    print()


    visualize_2d(solver)


def main_interactive():
    """Run interactive mode with user prompts."""
    print_header()

    # Select dimension
    dim = select_dimension()

    # Select potential
    if dim == 1:
        potential = select_potential_1d()

        # Ask for number of states
        while True:
            try:
                num_states = input("\nNumber of states to compute (default 10): ").strip()
                num_states = 10 if num_states == '' else int(num_states)
                if num_states > 0:
                    break
                else:
                    print("Please enter a positive number.")
            except ValueError:
                print("Invalid input. Please enter a number.")

        run_1d_solver(potential, num_states)

    else:  # 2D
        potential = select_potential_2d()

        while True:
            try:
                num_states = input("\nNumber of states to compute (default 10): ").strip()
                num_states = 10 if num_states == '' else int(num_states)
                if num_states > 0:
                    break
                else:
                    print("Please enter a positive number.")
            except ValueError:
                print("Invalid input. Please enter a number.")

        run_2d_solver(potential, num_states)


def main_cli():
    """Run command-line interface mode."""
    parser = argparse.ArgumentParser(
        description='Schrödinger Equation Solver - 1D and 2D solver',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --dim 1 --potential harmonic
  python main.py --dim 2 --potential infinite_well --states 15
  python main.py  (interactive mode)
        """
    )

    parser.add_argument('--dim', type=int, choices=[1, 2],
                       help='Dimension (1 or 2)')
    parser.add_argument('--potential', type=str,
                       help='Potential type (harmonic, infinite_well, finite_well, free, delta)')
    parser.add_argument('--states', type=int, default=10,
                       help='Number of states to compute (default: 10)')

    args = parser.parse_args()

    # If no arguments provided, run the interactive mode
    if args.dim is None:
        main_interactive()
        return

    # checks validity of the  arguments
    if args.potential is None:
        print("Error: --potential is required when --dim is specified")
        parser.print_help()
        sys.exit(1)

    # invokes the potential function accordingly
    if args.dim == 1:
        if args.potential not in POTENTIALS_1D:
            print(f"Error: Unknown 1D potential '{args.potential}'")
            print(f"Available: {', '.join(POTENTIALS_1D.keys())}")
            sys.exit(1)
        potential = POTENTIALS_1D[args.potential]()
        run_1d_solver(potential, args.states)

    else:  # 2D
        if args.potential not in POTENTIALS_2D:
            print(f"Error: Unknown 2D potential '{args.potential}'")
            print(f"Available: {', '.join(POTENTIALS_2D.keys())}")
            sys.exit(1)
        potential = POTENTIALS_2D[args.potential]()
        run_2d_solver(potential, args.states)


if __name__ == '__main__':
    try:
        main_cli()
    except KeyboardInterrupt:
        print("\n\nExiting...")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
