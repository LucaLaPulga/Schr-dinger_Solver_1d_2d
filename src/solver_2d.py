import numpy as np
from scipy.sparse import diags, kron, eye
from scipy.sparse.linalg import eigsh
from typing import Tuple
from potentials import Potential
from utils import create_position_grid_2d, normalize_wavefunction_2d


class SchrodingerSolver2D:
    """
    Solver for the 2D time-independent Schrödinger equation that uses finite differences 
    to discretize the 2D Laplacian
    """

    def __init__(self, potential: Potential,
                 x_min: float = -5.0,
                 x_max: float = 5.0,
                 y_min: float = -5.0,
                 y_max: float = 5.0,
                 Nx: int = 100,
                 Ny: int = 100,
                 num_states: int = 10):
        """
        Initialize the 2D Schrödinger solver.
        """
        self.potential = potential
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.Nx = Nx
        self.Ny = Ny
        self.num_states = num_states

        # Create position grid
        self.X, self.Y, self.dx, self.dy = create_position_grid_2d(
            x_min, x_max, y_min, y_max, Nx, Ny
        )

        # Initialize results
        self.energies = None
        self.wavefunctions = None

    def solve(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve the 2D Schrödinger equation and find energy eigenstates
        """
        # Hamiltonian matrix using sparse to optimize efficiency
        H = self._build_hamiltonian_sparse()

        # Solve eigenvalue problem using sparse solver for more efficiency
        eigenvalues, eigenvectors = eigsh(H, k=self.num_states, which='SM')

        # Sort by energy (eigsh doesn't guarantee order)
        idx = np.argsort(eigenvalues)
        self.energies = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Reshape eigenvectors from 1D to 2D and normalize
        self.wavefunctions = np.zeros((self.Nx, self.Ny, self.num_states))
        for i in range(self.num_states):
            psi_2d = eigenvectors[:, i].reshape((self.Nx, self.Ny))
            self.wavefunctions[:, :, i] = normalize_wavefunction_2d(
                psi_2d, self.dx, self.dy
            )

        return self.energies, self.wavefunctions

    def _build_hamiltonian_sparse(self):
        """
        Build the 2D Hamiltonian using sparse matrices (using kronecker product)
        """
        # 1D Laplacian in x direction
        diag_x = -2.0 * np.ones(self.Nx)
        off_diag_x = np.ones(self.Nx - 1)
        D2x = diags([off_diag_x, diag_x, off_diag_x], [-1, 0, 1]) / self.dx**2

        # 1D Laplacian in y direction
        diag_y = -2.0 * np.ones(self.Ny)
        off_diag_y = np.ones(self.Ny - 1)
        D2y = diags([off_diag_y, diag_y, off_diag_y], [-1, 0, 1]) / self.dy**2

        # 2D Laplacian using Kronecker product
        Iy = eye(self.Ny)
        Ix = eye(self.Nx)
        Laplacian = kron(D2x, Iy) + kron(Ix, D2y)

        # Kinetic energy
        T = -0.5 * Laplacian

        # Potential energy (diagonal matrix)
        V_values = self.potential(self.X, self.Y).flatten()
        V = diags(V_values, 0)

        #  Hamiltonian
        H = T + V

        return H

    def get_state(self, n: int) -> Tuple[float, np.ndarray]:
        """
        Get the energy and wavefunction of the nth state.
        """
        if self.energies is None or self.wavefunctions is None:
            raise ValueError("Must call solve() first")

        if n < 0 or n >= self.num_states:
            raise ValueError(f"State index must be between 0 and {self.num_states - 1}")

        return self.energies[n], self.wavefunctions[:, :, n]

    def get_probability_density(self, n: int) -> np.ndarray:
        """
        Get the probability density |ψ(x,y)|² for the nth state.
        """
        _, psi = self.get_state(n)
        return np.abs(psi)**2

    def update_potential(self, potential: Potential) -> None:
        """
        Update the potential and re-solve.
        """
        self.potential = potential
        self.solve()


def solve_schrodinger_2d(potential: Potential,
                         x_min: float = -5.0,
                         x_max: float = 5.0,
                         y_min: float = -5.0,
                         y_max: float = 5.0,
                         Nx: int = 100,
                         Ny: int = 100,
                         num_states: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience function to solve the 2D Schrödinger equation using potential, range of x and y,
    Grid points and number of states as parameters
    """
    solver = SchrodingerSolver2D(potential, x_min, x_max, y_min, y_max, Nx, Ny, num_states)
    energies, wavefunctions = solver.solve()
    return solver.X, solver.Y, energies, wavefunctions
