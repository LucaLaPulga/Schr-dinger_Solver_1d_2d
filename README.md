# Schrödinger Equation Solver

An interactive Python solver for the time-independent Schrödinger equation in 1D and 2D, featuring multiple quantum potential wells and real-time visualization with adjustable parameters.


### 1D Solver

**Set of Potentials:**
- **Harmonic Oscillator**: V(x) = ½mω²x²
- **Infinite Square Well**: Particle in a box with infinite walls
- **Finite Square Well**: Particle in a finite potential well
- **Free Particle**: V(x) = 0
- **Delta Function Potential**: Attractive delta function spike

### 2D Solver

**Set of Potentials:**
- **2D Harmonic Oscillator**: V(x,y) = ½ω_x²x² + ½ω_y²y²
- **2D Infinite Square Well**: Particle in a 2D box

## Installation
   ```bash
   pip install numpy scipy matplotlib
   ```


### Interactive Mode
Simply run the main script:
```bash
cd src
python main.py
```

You'll be prompted to:
1. Choose dimension (1D or 2D)
2. Select a potential type
3. Specify how many energy states to compute

### Command-Line Mode
Run directly with arguments:

**1D Examples:**
```bash
# Harmonic oscillator
python main.py --dim 1 --potential harmonic --states 10

# Infinite square well
python main.py --dim 1 --potential infinite_well --states 15

# Finite square well
python main.py --dim 1 --potential finite_well

# Delta function potential
python main.py --dim 1 --potential delta
```

**2D Examples:**
```bash
# 2d harmonic oscillator
python main.py --dim 2 --potential harmonic --states 12

# 2d infinite well
python main.py --dim 2 --potential infinite_well
```


## Nota bene

This solver uses **atomic units** where ℏ = 1 and m = 1
- **Finite Difference Method**: Discretizes the spatial derivatives on a grid
- Converts the differential equation into a matrix eigenvalue problem: **H**ψ = Eψ


## Project Structure

```
Schrodinger_Solver/
├── src/
│   ├── main.py           # Main application entry point
│   ├── potentials.py     # Potential function definitions
│   ├── solver_1d.py      # 1D Schrödinger solver
│   ├── solver_2d.py      # 2D Schrödinger solver
│   ├── visualizer.py     # matplotlib visualization
│   └── utils.py          # Helper functions
└── README.md            # This file
```

## Examples & Tips

### Example 1: Harmonic Oscillator
```bash
python main.py --dim 1 --potential harmonic
```
- Ground state (n=0) has energy E₀ = ω/2

### Example 2: Infinite Square Well
```bash
python main.py --dim 1 --potential infinite_well
```
- Wavefunctions are zero at the walls

### Example 3: Finite Square Well
```bash
python main.py --dim 1 --potential finite_well
```
- Adjustable width L and depth V₀

### Example 4: 2D Harmonic Oscillator
```bash
python main.py --dim 2 --potential harmonic --states 20
```

## Requirements

- Python 3.7+
- NumPy 1.21+
- SciPy 1.7+
- Matplotlib 3.4+

## References

- Griffiths, D. J. (2018). *Introduction to Quantum Mechanics* (3rd ed.)
- Finite difference methods for the Schrödinger equation
- NumPy/SciPy documentation for eigenvalue solvers

