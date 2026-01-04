import numpy as np
from scipy.linalg import eigh
from typing import Tuple
from potentials import Potential
from utils import (create_position_grid_1d,
                   create_finite_difference_laplacian_1d,
                   normalize_wavefunction_1d)


class SchrodingerSolver1D:
    """
    Solver for the 1D time-independent Schrödinger equation &
    uses  finite difference method to discretize the Hamiltonian
    """

    def __init__(self, potential: Potential,
                 x_min: float = -5.0,
                 x_max: float = 5.0,
                 N: int = 500,
                 num_states: int = 10):
        """
        Initialize the 1D Schrödinger solver with potential, 
        spatial domain of x, grid points and number of states
        """
        self.potential = potential
        self.x_min = x_min
        self.x_max = x_max
        self.N = N
        self.num_states = num_states

        # Create position grid
        self.x, self.dx = create_position_grid_1d(x_min, x_max, N)

        # Initialize arrays for results
        self.energies = None
        self.wavefunctions = None

    def solve(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve the Schrödinger equation and find energy eigenstates
        """
        # Build matrix for the Hamiltonian H
        H = self._build_hamiltonian()

        eigenvalues, eigenvectors = eigh(H) # eigh returns eigenvalues in increasing order

        # Extract the lowest states
        self.energies = eigenvalues[:self.num_states]
        self.wavefunctions = eigenvectors[:, :self.num_states]

        # Normalize the wavefunctions
        for i in range(self.num_states):
            self.wavefunctions[:, i] = normalize_wavefunction_1d(
                self.wavefunctions[:, i], self.dx
            )

        return self.energies, self.wavefunctions

    def _build_hamiltonian(self) -> np.ndarray:
        """
        Build the Hamiltonian matrix using finite differences.
        With atomic units (m=1) ==> 
        H = T + V = -1/2 d²/dx² + V(x)
        """
        # Kinetic energy using atomic units (m=1, h=1)
        laplacian = create_finite_difference_laplacian_1d(self.N, self.dx)
        T = -0.5 * laplacian

        # Potential energy operator as diagonal matrix
        V_values = self.potential(self.x)
        V = np.diag(V_values)

        # Hamiltonian
        H = T + V

        return H

    def get_state(self, n: int) -> Tuple[float, np.ndarray]:
        """
        Get the energy and wavefunction of the nth state with parameters the state index
        """
        if self.energies is None or self.wavefunctions is None:
            raise ValueError("Must call solve() first")

        if n < 0 or n >= self.num_states:
            raise ValueError(f"State index must be between 0 and {self.num_states - 1}")

        return self.energies[n], self.wavefunctions[:, n]

    def get_probability_density(self, n: int) -> np.ndarray:
        """
        Get the probability density |ψ(x)|² for the nth state.
        """
        _, psi = self.get_state(n)
        return np.abs(psi)**2

    def update_potential(self, potential: Potential) -> None:
        """
        Update the potential and re-solve.
        """
        self.potential = potential
        self.solve()

    def update_grid(self, x_min: float, x_max: float, N: int) -> None:
        """
        Update the spatial grid and re-solve.
        """
        self.x_min = x_min
        self.x_max = x_max
        self.N = N
        self.x, self.dx = create_position_grid_1d(x_min, x_max, N)
        self.solve()


def solve_schrodinger_1d(potential: Potential,
                         x_min: float = -5.0,
                         x_max: float = 5.0,
                         N: int = 500,
                         num_states: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    solve the 1D Schrodinger equation with parameters the grid, the potential, the states.
    """
    solver = SchrodingerSolver1D(potential, x_min, x_max, N, num_states)
    energies, wavefunctions = solver.solve()
    return solver.x, energies, wavefunctions
