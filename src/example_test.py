"""
Simple test script to verify the solver works correctly.

This script tests the solver against analytical solutions for validation.
"""

import numpy as np
from potentials import HarmonicOscillator, InfiniteSquareWell
from solver_1d import SchrodingerSolver1D
from utils import (analytical_harmonic_oscillator_energies,
                   analytical_infinite_well_energies)


def test_harmonic_oscillator():
    """Test harmonic oscillator against analytical solution."""
    print("Testing Harmonic Oscillator...")
    print("-" * 50)

    omega = 1.0
    potential = HarmonicOscillator(omega=omega)

    solver = SchrodingerSolver1D(
        potential=potential,
        x_min=-10.0,
        x_max=10.0,
        N=600,
        num_states=5
    )

    energies, wavefunctions = solver.solve()

    print(f"{'n':<5} {'Numerical':<15} {'Analytical':<15} {'Error':<15}")
    print("-" * 50)

    max_error = 0.0
    for n in range(len(energies)):
        E_numerical = energies[n]
        E_analytical = analytical_harmonic_oscillator_energies(n, omega)
        error = abs(E_numerical - E_analytical)
        max_error = max(max_error, error)

        print(f"{n:<5} {E_numerical:<15.8f} {E_analytical:<15.8f} {error:<15.2e}")

    print("-" * 50)
    print(f"Maximum error: {max_error:.2e}")

    if max_error < 1e-4:
        print("[PASS] Test PASSED - Excellent agreement!")
    elif max_error < 1e-2:
        print("[PASS] Test PASSED - Good agreement")
    else:
        print("[FAIL] Test FAILED - Error too large")

    print()
    return max_error < 1e-2


def test_infinite_well():
    """Test infinite square well against analytical solution."""
    print("Testing Infinite Square Well...")
    print("-" * 50)

    L = 1.0
    potential = InfiniteSquareWell(L=L, x_center=0.5)

    solver = SchrodingerSolver1D(
        potential=potential,
        x_min=-1.0,
        x_max=2.0,
        N=1000,  # Increased grid resolution for better accuracy
        num_states=5
    )

    energies, wavefunctions = solver.solve()

    print(f"{'n':<5} {'Numerical':<15} {'Analytical':<15} {'Error':<15}")
    print("-" * 50)

    max_error = 0.0
    for n in range(len(energies)):
        E_numerical = energies[n]
        E_analytical = analytical_infinite_well_energies(n, L)
        error = abs(E_numerical - E_analytical)
        max_error = max(max_error, error)

        print(f"{n:<5} {E_numerical:<15.8f} {E_analytical:<15.8f} {error:<15.2e}")

    print("-" * 50)
    print(f"Maximum error: {max_error:.2e}")

    if max_error < 1e-3:
        print("[PASS] Test PASSED - Excellent agreement!")
    elif max_error < 1e-1:
        print("[PASS] Test PASSED - Good agreement")
    else:
        print("[FAIL] Test FAILED - Error too large")

    print()
    return max_error < 1e-1


def test_wavefunction_normalization():
    """Test that wavefunctions are properly normalized."""
    print("Testing Wavefunction Normalization...")
    print("-" * 50)

    potential = HarmonicOscillator(omega=1.0)
    solver = SchrodingerSolver1D(
        potential=potential,
        x_min=-10.0,
        x_max=10.0,
        N=500,
        num_states=5
    )

    energies, wavefunctions = solver.solve()

    print(f"{'n':<5} {'Norm':<15} {'Error from 1':<15}")
    print("-" * 50)

    max_error = 0.0
    for n in range(len(energies)):
        psi = wavefunctions[:, n]
        norm_squared = np.trapezoid(np.abs(psi)**2, dx=solver.dx)
        error = abs(norm_squared - 1.0)
        max_error = max(max_error, error)

        print(f"{n:<5} {norm_squared:<15.10f} {error:<15.2e}")

    print("-" * 50)
    print(f"Maximum normalization error: {max_error:.2e}")

    if max_error < 1e-6:
        print("[PASS] Test PASSED - Excellent normalization!")
    elif max_error < 1e-4:
        print("[PASS] Test PASSED - Good normalization")
    else:
        print("[FAIL] Test FAILED - Normalization error too large")

    print()
    return max_error < 1e-4


def main():
    """Run all tests."""
    print("=" * 50)
    print(" Schrödinger Solver Validation Tests")
    print("=" * 50)
    print()

    tests_passed = 0
    total_tests = 3

    if test_harmonic_oscillator():
        tests_passed += 1

    if test_infinite_well():
        tests_passed += 1

    if test_wavefunction_normalization():
        tests_passed += 1

    print("=" * 50)
    print(f"Tests passed: {tests_passed}/{total_tests}")
    print("=" * 50)

    if tests_passed == total_tests:
        print("\n*** All tests passed! The solver is working correctly. ***")
    else:
        print(f"\nWARNING: {total_tests - tests_passed} test(s) failed. Check the implementation.")


if __name__ == '__main__':
    main()
