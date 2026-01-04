"""
Potential energy functions for the Schrödinger equation solver.

This module defines various quantum potential wells and their parameters.
All potentials work in atomic units (ℏ=1, m=1).
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any


class Potential(ABC):
    """Base class for potential functions"""

    @abstractmethod
    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        Calculate the potential at given positions with parameters the dimension and the potential values
        """
        pass

    @abstractmethod
    def get_parameters(self) -> Dict[str, Any]:
        """Return dictionary of adjustable parameters"""
        pass

    @abstractmethod
    def set_parameter(self, name: str, value: float) -> None:
        """Set the value of a parameter"""
        pass


class HarmonicOscillator(Potential):
    """
    Quantum harmonic oscillator potential with parameter omega(angular frequency, default 1.0)
    """

    def __init__(self, omega: float = 1.0):
        self.omega = omega
        self.name = "Harmonic Oscillator"

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return 0.5 * self.omega**2 * x**2

    def get_parameters(self) -> Dict[str, Any]:
        return {
            'omega': {
                'value': self.omega,
                'min': 0.1,
                'max': 5.0,
                'label': 'ω (frequency)'
            }
        }

    def set_parameter(self, name: str, value: float) -> None:
        if name == 'omega':
            self.omega = value
        else:
            raise ValueError(f"Unknown parameter: {name}")


class InfiniteSquareWell(Potential):
    """
    Infinite square well potential (V(x) = 0 in [0,L], infinity elsewhere)
    L : width of well, default 1.0
    x_center : center position of the well, default 0.0
    """

    def __init__(self, L: float = 1.0, x_center: float = 0.0):
        self.L = L
        self.x_center = x_center
        self.name = "Infinite Square Well"
        self.V_infinity = 1e10

    def __call__(self, x: np.ndarray) -> np.ndarray:
        V = np.ones_like(x) * self.V_infinity
        left = self.x_center - self.L / 2
        right = self.x_center + self.L / 2
        mask = (x > left) & (x < right)
        V[mask] = 0.0
        return V

    def get_parameters(self) -> Dict[str, Any]:
        return {
            'L': {
                'value': self.L,
                'min': 0.2,
                'max': 3.0,
                'label': 'L (well width)'
            }
        }

    def set_parameter(self, name: str, value: float) -> None:
        if name == 'L':
            self.L = value
        else:
            raise ValueError(f"Unknown parameter: {name}")


class FiniteSquareWell(Potential):
    """
    Finite square well potential with potential -V0 in the width L of the well around x_center
    0 elsewhere
    """

    def __init__(self, L: float = 1.0, V0: float = 10.0, x_center: float = 0.0):
        self.L = L
        self.V0 = V0
        self.x_center = x_center
        self.name = "Finite Square Well"

    def __call__(self, x: np.ndarray) -> np.ndarray:
        V = np.zeros_like(x)
        left = self.x_center - self.L / 2
        right = self.x_center + self.L / 2
        mask = (x > left) & (x < right)
        V[mask] = -self.V0
        return V

    def get_parameters(self) -> Dict[str, Any]:
        return {
            'L': {
                'value': self.L,
                'min': 0.2,
                'max': 3.0,
                'label': 'L (well width)'
            },
            'V0': {
                'value': self.V0,
                'min': 1.0,
                'max': 50.0,
                'label': 'V₀ (well depth)'
            }
        }

    def set_parameter(self, name: str, value: float) -> None:
        if name == 'L':
            self.L = value
        elif name == 'V0':
            self.V0 = value
        else:
            raise ValueError(f"Unknown parameter: {name}")


class FreeParticle(Potential):
    """
    Free particle: V(x) = 0 everywhere.

    Nota bene: for a truly free particle, eigenstates are plane waves but
    in the case of a finite box,  states as particles in a box
    """

    def __init__(self):
        self.name = "Free Particle"

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.zeros_like(x)

    def get_parameters(self) -> Dict[str, Any]:
        return {}  # No adjustable parameters

    def set_parameter(self, name: str, value: float) -> None:
        raise ValueError("Free particle has no adjustable parameters")


class DeltaFunctionPotential(Potential):
    """
    Delta function potential: V(x) = -α·δ(x - x0)
    Modelized by a very narrow gaussian around the mean (x0) ie : (1/√(2πσ²)) exp(-(x-x0)²/(2σ²)
    With parameters alpha the strenght of delta function, x0 the position and sigma the width
    """

    def __init__(self, alpha: float = 5.0, x0: float = 0.0, sigma: float = 0.05):
        self.alpha = alpha
        self.x0 = x0
        self.sigma = sigma
        self.name = "Delta Function Potential"

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # Gaussian approximation of delta function
        gaussian = (1.0 / (np.sqrt(2 * np.pi) * self.sigma)) * \
                   np.exp(-((x - self.x0)**2) / (2 * self.sigma**2))
        return -self.alpha * gaussian

    def get_parameters(self) -> Dict[str, Any]:
        return {
            'alpha': {
                'value': self.alpha,
                'min': 0.5,
                'max': 20.0,
                'label': 'α'
            }
        }

    def set_parameter(self, name: str, value: float) -> None:
        if name == 'alpha':
            self.alpha = value
        else:
            raise ValueError(f"Unknown parameter: {name}")


# 2D Potentials

class HarmonicOscillator2D(Potential):
    """
    2D quantum harmonic oscillator with parameters omega_x angular frequency in x and omega_y angular
    frequency in y
    """

    def __init__(self, omega_x: float = 1.0, omega_y: float = 1.0):
        self.omega_x = omega_x
        self.omega_y = omega_y
        self.name = "2D Harmonic Oscillator"

    def __call__(self, X: np.ndarray, Y: np.ndarray = None) -> np.ndarray:
        """
        X and Y are meshgrid arrays.
        """
        if Y is None:
            # X becomes a tuple (X, Y)
            X, Y = X
        return 0.5 * self.omega_x**2 * X**2 + 0.5 * self.omega_y**2 * Y**2

    def get_parameters(self) -> Dict[str, Any]:
        return {
            'omega_x': {
                'value': self.omega_x,
                'min': 0.1,
                'max': 5.0,
                'label': 'ω_x (freq in x)'
            },
            'omega_y': {
                'value': self.omega_y,
                'min': 0.1,
                'max': 5.0,
                'label': 'ω_y (freq in y)'
            }
        }

    def set_parameter(self, name: str, value: float) -> None:
        if name == 'omega_x':
            self.omega_x = value
        elif name == 'omega_y':
            self.omega_y = value
        else:
            raise ValueError(f"Unknown parameter: {name}")


class InfiniteSquareWell2D(Potential):
    """
    2D infinite square well (particle in a 2D box), V(x,y) = 0 for x in [0, Lx] and y in [0,Ly]
    and infinity elsewhere
    With parameters Lx, Ly the width in x and y respectively
    """

    def __init__(self, Lx: float = 1.0, Ly: float = 1.0):
        self.Lx = Lx
        self.Ly = Ly
        self.name = "2D Infinite Square Well"
        self.V_infinity = 1e10

    def __call__(self, X: np.ndarray, Y: np.ndarray = None) -> np.ndarray:
        if Y is None:
            X, Y = X
        V = np.ones_like(X) * self.V_infinity
        mask = (X > 0) & (X < self.Lx) & (Y > 0) & (Y < self.Ly)
        V[mask] = 0.0
        return V

    def get_parameters(self) -> Dict[str, Any]:
        return {
            'Lx': {
                'value': self.Lx,
                'min': 0.2,
                'max': 3.0,
                'label': 'Lx (width)'
            },
            'Ly': {
                'value': self.Ly,
                'min': 0.2,
                'max': 3.0,
                'label': 'Ly (height)'
            }
        }

    def set_parameter(self, name: str, value: float) -> None:
        if name == 'Lx':
            self.Lx = value
        elif name == 'Ly':
            self.Ly = value
        else:
            raise ValueError(f"Unknown parameter: {name}")


# mapping  of potential names to classes
POTENTIALS_1D = {
    'harmonic': HarmonicOscillator,
    'infinite_well': InfiniteSquareWell,
    'finite_well': FiniteSquareWell,
    'free': FreeParticle,
    'delta': DeltaFunctionPotential
}

POTENTIALS_2D = {
    'harmonic': HarmonicOscillator2D,
    'infinite_well': InfiniteSquareWell2D
}
