import numpy as np
from typing import Tuple


def normalize_wavefunction_1d(psi: np.ndarray, dx: float) -> np.ndarray:
    """
    Normalize the 1D wavefunction using the trapezoidal rule instead of rectangles for better approximation
    """
    norm = np.sqrt(np.trapezoid(np.abs(psi)**2, dx=dx))
    return psi / norm


def normalize_wavefunction_2d(psi: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """
    Normalize the 2D wavefunction
    """
    norm_squared = np.sum(np.abs(psi)**2) * dx * dy
    return psi / np.sqrt(norm_squared)


def analytical_harmonic_oscillator_energies(n: int, omega: float = 1.0) -> float:
    """
    Calculate theoretical energy levels for the quantum harmonic oscillator with h=1, m=1 and default
    angular frequency at 1
    Formula : En = ω(n + 1/2)
    """
    return omega * (n + 0.5)


def analytical_infinite_well_energies(n: int, L: float = 1.0) -> float:
    """
    Calculate theoretical energy levels for infinite square well with m=1, h=1
    Formula : En = (n+1)²π²/(2L²)
    """
    return ((n + 1)**2 * np.pi**2) / (2 * L**2)


def analytical_infinite_well_wavefunction(x: np.ndarray, n: int, L: float = 1.0) -> np.ndarray:
    """
    Calculate theoretical wavefunction for infinite square well with default width set to 1.0
    Formula : ψ_n(x) = √(2/L) * sin((n+1)πx/L)
    """
    psi = np.sqrt(2/L) * np.sin((n + 1) * np.pi * x / L)
    # Set wavefunction to zero outside the well
    psi[x < 0] = 0
    psi[x > L] = 0
    return psi


def create_finite_difference_laplacian_1d(N: int, dx: float) -> np.ndarray:
    """
    Create the finite difference Laplacian matrix for 1D.
    Formula: d²ψ/dx² ≈ (ψ_{i-1} - 2ψ_i + ψ_{i+1})/dx² by using Taylor's expansion on xi-1 and 
    Implicitly implements Dirichlet conditions of bordure (ψ=0 on borders of the well)
    """
    # Create tridiagonal matrix
    diag = -2.0 * np.ones(N)
    off_diag = np.ones(N - 1)

    laplacian = (np.diag(diag) +
                 np.diag(off_diag, k=1) +
                 np.diag(off_diag, k=-1)) / dx**2

    return laplacian


def create_position_grid_1d(x_min: float, x_max: float, N: int) -> Tuple[np.ndarray, float]:
    """
    Create a 1D position grid.
    """
    x = np.linspace(x_min, x_max, N)
    dx = (x_max - x_min) / (N - 1)
    return x, dx


def create_position_grid_2d(x_min: float, x_max: float,
                            y_min: float, y_max: float,
                            Nx: int, Ny: int) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Create a 2D position grid.
    """
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    return X, Y, dx, dy
