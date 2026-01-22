import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================

# Wavelength
WAVELENGTH = 1030e-9  # [m]

# Input beam configuration
COLLIMATED = False

# Collimated beam parameters (used if COLLIMATED = True)
W_IN = 1.3e-3  # [m] Input beam radius for collimated beam

# Focused beam parameters (used if COLLIMATED = False)
W0 = 237e-6  # [m] Input waist size
Z_WAIST_IN = 600e-3  # [m] Position of input waist relative to z=0

# Lens focal lengths
F1 = 20e-3  # [m] Focal length of lens 1
F2 = 200e-3  # [m] Focal length of lens 2

# Lens positions
Z1 = Z_WAIST_IN  # [m] Position of L1
Z2 = Z1 + 222e-3  # [m] Position of L2

# Propagation distance after L2
D3 = Z2 + 8  # [m] Distance to propagate after L2

# Visualization window margin
PLOT_MARGIN_START = 0.05  # [m] Extra space before z=0 for visualization

# Propagation step size
DZ = 1e-4  # [m] Step size for beam propagation

# ============================================================================
# ABCD MATRICES
# ============================================================================

def free_space(d):
    return np.array([[1, d],
                     [0, 1]])

def thin_lens(f):
    return np.array([[1, 0],
                     [-1/f, 1]])

def propagate_q(q_in, M):
    A, B, C, D = M[0,0], M[0,1], M[1,0], M[1,1]
    return (A*q_in + B) / (C*q_in + D)

# ============================================================================
# GAUSSIAN BEAM UTILITIES
# ============================================================================

def q_from_waist(w0, wavelength, z_waist):
    """
    q-parameter evaluated at z=0,
    given a waist located at z = z_waist
    """
    zR = np.pi * w0**2 / wavelength
    return -z_waist + 1j * zR


def q_collimated(wavelength, w):
    return 1j * np.pi * w**2 / wavelength

def beam_radius(q, wavelength):
    inv_q = 1 / q
    return np.sqrt(-wavelength / (np.pi * np.imag(inv_q)))

def waist_from_q(q, wavelength):
    """Return waist size and Rayleigh range from q"""
    zR = np.imag(q)
    w0 = np.sqrt(wavelength * zR / np.pi)
    return w0, zR

# ============================================================================
# BEAM PROPAGATION WITH PLOTTING
# ============================================================================

def propagate_and_plot(q_in, wavelength,
                       f1, f2,
                       z1, z2, d3,
                       plot_margin_start,
                       dz=1e-4):

    # Lens positions
    z_L1 = z1
    z_L2 = z2
    
    # Visualization window
    z_plot_start = -plot_margin_start  # Start slightly before z=0
    z_plot_end = z_L2 + d3  # End at L2 + D3

    z_vals = []
    w_vals = []

    # Initialize q at plot start
    z_current = z_plot_start
    q = propagate_q(q_in, free_space(z_plot_start))

    # Stepwise propagation
    while z_current <= z_plot_end:

        # Record beam
        z_vals.append(z_current)
        w_vals.append(beam_radius(q, wavelength))

        # Apply lenses
        if abs(z_current - z_L1) < dz/2:
            q = propagate_q(q, thin_lens(f1))

        if abs(z_current - z_L2) < dz/2:
            q = propagate_q(q, thin_lens(f2))

        # Free-space step
        q = propagate_q(q, free_space(dz))
        z_current += dz

    z_vals = np.array(z_vals)
    w_vals = np.array(w_vals)

    # Waist after lens 2
    q_after_L2 = propagate_q(
        propagate_q(q_in, free_space(z_L2)),  # Propagate to L2
        thin_lens(f2)  # Through L2
    )
    w0_2, zR_2 = waist_from_q(q_after_L2, wavelength)
    z_waist_global = z_L2 - np.real(q_after_L2)

    print("Input beam (at z=0):")
    print("  waist position =", -np.real(q_in)*1e3, "mm")
    print("  waist size =", np.sqrt(wavelength*np.imag(q_in)/np.pi)*1e6, "um")
    print(f"\nLens positions:")
    print(f"  L1 at z = {z_L1*1e3:.1f} mm")
    print(f"  L2 at z = {z_L2*1e3:.1f} mm")
    print(f"  Distance L1-L2 = {(z_L2-z_L1)*1e3:.1f} mm")
    print(f"\nPropagation:")
    print(f"  End position = {z_plot_end*1e3:.1f} mm (L2 + {d3*1e3:.1f} mm)")
    print(f"\nWaist after L2 at z = {z_waist_global*1e3:.1f} mm")

    # Plot
    plt.figure(figsize=(9, 4))
    plt.plot(z_vals,  w_vals * 1e3, 'b')
    plt.plot(z_vals, -w_vals * 1e3, 'b')

    plt.axvline(0, color='gray', linewidth=1, linestyle='--', alpha=0.5, label='z=0')
    plt.axvline(z_L1, color='red', linewidth=10, alpha=0.5, label='L1')
    plt.axvline(z_L2, color='green', linewidth=10, alpha=0.5, label='L2')

    # Plot waist only if visible
    if z_plot_start <= z_waist_global <= z_plot_end:
        plt.axvline(z_waist_global, color='black', linestyle=':', label='Waist')

    plt.xlim(z_plot_start, z_plot_end)

    plt.xlabel("z [m]")
    plt.ylabel("Beam radius w(z) [mm]")
    plt.title("Gaussian beam propagation through two-lens system")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":

    # Set up input beam based on configuration (q_in is evaluated at z=0)
    if COLLIMATED:
        q_in = q_collimated(WAVELENGTH, W_IN)
    else:
        q_in = q_from_waist(W0, WAVELENGTH, Z_WAIST_IN)

    # Run propagation
    propagate_and_plot(
        q_in, WAVELENGTH,
        F1, F2,
        Z1, Z2, D3,
        PLOT_MARGIN_START,
        dz=DZ
    )