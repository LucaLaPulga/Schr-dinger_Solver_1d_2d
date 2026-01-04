import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from typing import Optional
from solver_1d import SchrodingerSolver1D
from solver_2d import SchrodingerSolver2D
from potentials import Potential


class SchrodingerVisualizer1D:
    """
     visualization for 1D Schrödinger equation solutions (two plots):
     -Potential V(x)
     -Wave function and probability density function
    """

    def __init__(self, solver: SchrodingerSolver1D):
        """
        Initializes the visualizer
        """
        self.solver = solver
        self.current_n = 0 

        # Set up the figure
        self.fig = plt.figure(figsize=(14, 6))
        self.fig.suptitle(f'{solver.potential.name} - Interactive 1D Schrödinger Solver',
                         fontsize=14, fontweight='bold')

        # Create subplots
        self.ax1 = plt.subplot(121)  # Potential and energy levels
        self.ax2 = plt.subplot(122)  # Wavefunction

        
        plt.subplots_adjust(bottom=0.25, hspace=0.3)

        
        self.plot_lines_ax1 = []
        self.plot_lines_ax2 = []
        self.energy_lines = []

        # Create sliders
        self._create_sliders()

        # Initial plot
        self.update_plot()

    def _create_sliders(self):
        """Create  sliders for quantum number and potential parameters."""
        slider_y = 0.15
        slider_height = 0.03
        slider_spacing = 0.04

        # Quantum number slider
        ax_n = plt.axes([0.15, slider_y, 0.7, slider_height])
        self.slider_n = Slider(
            ax_n, 'n (quantum number)',
            0, self.solver.num_states - 1,
            valinit=0, valstep=1
        )
        self.slider_n.on_changed(self.update_n)

        # Get potential parameters
        params = self.solver.potential.get_parameters()
        self.param_sliders = {}

        # Create slider for each potential parameter
        for i, (param_name, param_info) in enumerate(params.items()):
            slider_y_pos = slider_y - (i + 1) * slider_spacing
            ax_param = plt.axes([0.15, slider_y_pos, 0.7, slider_height])

            slider = Slider(
                ax_param, param_info['label'],
                param_info['min'], param_info['max'],
                valinit=param_info['value']
            )
            slider.on_changed(lambda val, name=param_name: self.update_parameter(name, val))
            self.param_sliders[param_name] = slider

    def update_n(self, val):
        """Updates when quantum number slider changes"""
        self.current_n = int(val)
        self.update_wavefunction_plot()

    def update_parameter(self, param_name: str, val: float):
        """Updates when a potential parameter slider changes"""
        
        self.solver.potential.set_parameter(param_name, val)

        # Re solve with new potential
        self.solver.solve()

        # Reset to ground state if current n is too high
        if self.current_n >= self.solver.num_states:
            self.current_n = self.solver.num_states - 1
            self.slider_n.set_val(self.current_n)

        
        self.update_plot()

    def update_plot(self):
        """Update both plots (potential + wavefunction)."""
        self.update_potential_plot()
        self.update_wavefunction_plot()
        self.fig.canvas.draw_idle()

    def update_potential_plot(self):
        """Updates the potential and energy levels plot"""

        # Clear previous plot elements
        self.ax1.clear()

        for line in self.energy_lines:
            if line in self.ax1.lines:
                line.remove()
        self.energy_lines.clear()

        # Plot potential
        V = self.solver.potential(self.solver.x)
        self.ax1.plot(self.solver.x, V, 'k-', linewidth=2, label='V(x)')

        # Plot energy levels
        y_min = np.min(V)
        y_max = np.max(V[np.isfinite(V)])  # Ignore infinite values

        energy_max = self.solver.energies[-1]
        y_max = max(y_max, energy_max * 1.2)

        for i, E in enumerate(self.solver.energies):
            if E < y_max:
                color = 'red' if i == self.current_n else 'blue'
                alpha = 1.0 if i == self.current_n else 0.3
                linewidth = 2 if i == self.current_n else 1
                line = self.ax1.axhline(y=E, color=color, linestyle='--',
                               alpha=alpha, linewidth=linewidth,
                               label=f'E_{i} = {E:.3f}' if i == self.current_n else '')
                self.energy_lines.append(line)

        self.ax1.set_xlabel('x', fontsize=12)
        self.ax1.set_ylabel('Energy', fontsize=12)
        self.ax1.set_title('Potential and Energy Levels', fontsize=12)
        self.ax1.set_ylim([y_min, y_max])

        # new legend
        legend = self.ax1.legend(loc='upper right')
        if legend:
            legend.set_draggable(False)

        self.ax1.grid(True, alpha=0.3)

    def update_wavefunction_plot(self):
        """Updates the wavefunction plot"""
        # Clear previous plot elements
        self.ax2.clear()

        E, psi = self.solver.get_state(self.current_n)
        prob_density = self.solver.get_probability_density(self.current_n)

        # Plot wavefunction
        scale = np.max(prob_density)
        if scale > 0:
            psi_scaled = psi / np.sqrt(scale) * 0.5
        else:
            psi_scaled = psi

        self.ax2.plot(self.solver.x, psi_scaled, 'b-', linewidth=2, label='ψ(x) [scaled]')
        self.ax2.plot(self.solver.x, prob_density, 'r-', linewidth=2, label='|ψ(x)|²')

        self.ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
        self.ax2.set_xlabel('x', fontsize=12)
        self.ax2.set_ylabel('Amplitude / Probability Density', fontsize=12)
        self.ax2.set_title(f'State n={self.current_n}, E={E:.4f}', fontsize=12)

        # new legend
        legend = self.ax2.legend(loc='upper right')
        if legend:
            legend.set_draggable(False)

        self.ax2.grid(True, alpha=0.3)

    def show(self):
        """Display the interactive plot."""
        plt.show()


class SchrodingerVisualizer2D:
    """
     visualization for 2d Schrödinger equation solutions
    Shows Potential as a heatmap, Wavefunction too or as contour
    """

    def __init__(self, solver: SchrodingerSolver2D):
        """
        Initialize the visualizer
        """
        self.solver = solver
        self.current_n = 0

        # Set up the figure
        self.fig = plt.figure(figsize=(14, 6))
        self.fig.suptitle(f'{solver.potential.name} - 2d Schrödinger Solver',
                         fontsize=14, fontweight='bold')

        # Create subplots
        self.ax1 = plt.subplot(121)  # Potential
        self.ax2 = plt.subplot(122)  # Wavefunction

        plt.subplots_adjust(bottom=0.2, hspace=0.3)

        self.cbar1 = None
        self.cbar2 = None

        self._create_sliders()

        # Initial plot
        self.update_plot()

    def _create_sliders(self):
        """Create interactive sliders."""
        slider_y = 0.1
        slider_height = 0.03
        slider_spacing = 0.04

        # Quantum number slider
        ax_n = plt.axes([0.15, slider_y, 0.7, slider_height])
        self.slider_n = Slider(
            ax_n, 'n (state index)',
            0, self.solver.num_states - 1,
            valinit=0, valstep=1
        )
        self.slider_n.on_changed(self.update_n)

        # Potential parameter sliders
        params = self.solver.potential.get_parameters()
        self.param_sliders = {}

        for i, (param_name, param_info) in enumerate(params.items()):
            slider_y_pos = slider_y - (i + 1) * slider_spacing
            ax_param = plt.axes([0.15, slider_y_pos, 0.7, slider_height])

            slider = Slider(
                ax_param, param_info['label'],
                param_info['min'], param_info['max'],
                valinit=param_info['value']
            )
            slider.on_changed(lambda val, name=param_name: self.update_parameter(name, val))
            self.param_sliders[param_name] = slider

    def update_n(self, val):
        """Updates when quantum number changess"""
        self.current_n = int(val)
        self.update_wavefunction_plot()

    def update_parameter(self, param_name: str, val: float):
        """Updates when a parameter changes"""
        self.solver.potential.set_parameter(param_name, val)
        self.solver.solve()

        if self.current_n >= self.solver.num_states:
            self.current_n = self.solver.num_states - 1
            self.slider_n.set_val(self.current_n)

        self.update_plot()

    def update_plot(self):
        """Updates both plots"""
        self.update_potential_plot()
        self.update_wavefunction_plot()
        self.fig.canvas.draw_idle()

    def update_potential_plot(self):
        """Updates the potential heatmap"""
        # clear axes
        if self.cbar1 is not None:
            try:
                self.cbar1.remove()
            except (KeyError, ValueError):
                pass  # Colorbar already removed
            self.cbar1 = None

        self.ax1.clear()

        V = self.solver.potential(self.solver.X, self.solver.Y)

        # Handle infinite values for plotting
        V_plot = np.copy(V)
        V_plot[np.isinf(V_plot)] = np.nan

        im1 = self.ax1.contourf(self.solver.X, self.solver.Y, V_plot,
                                levels=20, cmap='viridis')
        self.ax1.set_xlabel('x', fontsize=12)
        self.ax1.set_ylabel('y', fontsize=12)
        self.ax1.set_title('Potential V(x,y)', fontsize=12)
        self.ax1.set_aspect('equal')
        self.cbar1 = plt.colorbar(im1, ax=self.ax1, label='V(x,y)')

    def update_wavefunction_plot(self):
        """Update the wavefunction heatmap."""
        # clear axes
        if self.cbar2 is not None:
            try:
                self.cbar2.remove()
            except (KeyError, ValueError):
                pass  # Colorbar already removed
            self.cbar2 = None

        self.ax2.clear()

        E, psi = self.solver.get_state(self.current_n)
        prob_density = np.abs(psi)**2

        im2 = self.ax2.contourf(self.solver.X, self.solver.Y, prob_density,
                                levels=20, cmap='hot')
        self.ax2.set_xlabel('x', fontsize=12)
        self.ax2.set_ylabel('y', fontsize=12)
        self.ax2.set_title(f'|ψ(x,y)|² for n={self.current_n}, E={E:.4f}', fontsize=12)
        self.ax2.set_aspect('equal')
        self.cbar2 = plt.colorbar(im2, ax=self.ax2, label='|ψ|²')

    def show(self):
        """Displays the plot."""
        plt.show()


def visualize_1d(solver: SchrodingerSolver1D):
    """
    Create and show interactive 1D visualization
    """
    viz = SchrodingerVisualizer1D(solver)
    viz.show()


def visualize_2d(solver: SchrodingerSolver2D):
    """
    Create and show interactive 2D visualization
    """
    viz = SchrodingerVisualizer2D(solver)
    viz.show()
