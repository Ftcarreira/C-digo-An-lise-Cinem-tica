# C-digo-An-lise-Cinem-tica
"""
mechanism_sim.py

Refactored simulation and plotting for a pulley+lever mechanism.

Improvements:
- organized into functions with type hints
- clearer numerical integration for the braking case
- plotting function with optional image save
- small CLI (argparse) to run and save a figure

Author: ftcar (refactored)
"""

from typing import Dict, Tuple
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (register 3d projection)


# ========================
# DEFAULT PARAMETERS
# ========================
R_DEFAULT = 0.05  # pulley radius (m)
L_DEFAULT = 0.15  # lever length (m)
T_TOTAL_DEFAULT = 6.0
DT_DEFAULT = 0.02
T_ACCEL_DEFAULT = 1.0
T_DECEL_DEFAULT = 1.0
REV_PERIOD_DEFAULT = 3.0  # seconds per revolution for constant case


def simulate_mechanism(
    t_total: float = T_TOTAL_DEFAULT,
    dt: float = DT_DEFAULT,
    r: float = R_DEFAULT,
    L: float = L_DEFAULT,
    t_accel: float = T_ACCEL_DEFAULT,
    t_decel: float = T_DECEL_DEFAULT,
    rev_period: float = REV_PERIOD_DEFAULT,
) -> Dict[str, np.ndarray]:
    """Run the simulation for two cases and return time-series arrays.

    Returns a dict with keys: t, theta1, omega1, alpha1, x1, y1, theta2, omega2, alpha2, x2, y2
    """
    t = np.arange(0.0, t_total + dt, dt)

    omega_const = 2 * np.pi / rev_period

    # Case 1: constant angular velocity
    theta1 = omega_const * t
    omega1 = np.full_like(t, omega_const)
    alpha1 = np.zeros_like(t)
    x1 = L * np.sin(theta1)
    y1 = -L * np.cos(theta1)

    # Case 2: accelerate -> constant -> decelerate (brake)
    theta2 = np.zeros_like(t)
    omega2 = np.zeros_like(t)
    alpha2 = np.zeros_like(t)

    alpha_accel = omega_const / max(t_accel, 1e-9)

    # Use a simple explicit Euler: compute alpha at current time step (based on t[i-1]),
    # then update omega and theta consistently using that alpha and updated omega.
    for i in range(1, len(t)):
        ti = t[i - 1]
        if ti < t_accel:
            alpha = alpha_accel
        elif ti <= t_total - t_decel:
            alpha = 0.0
        else:
            # bring angular velocity smoothly to zero over t_decel
            if t_decel <= 0:
                alpha = -omega2[i - 1] / dt
            else:
                alpha = -omega2[i - 1] / t_decel

        alpha2[i] = alpha
        omega2[i] = omega2[i - 1] + alpha * dt
        # update theta using the newly computed omega2[i] for semi-implicit stability
        theta2[i] = theta2[i - 1] + omega2[i] * dt

    x2 = L * np.sin(theta2)
    y2 = -L * np.cos(theta2)

    return {
        "t": t,
        "theta1": theta1,
        "omega1": omega1,
        "alpha1": alpha1,
        "x1": x1,
        "y1": y1,
        "theta2": theta2,
        "omega2": omega2,
        "alpha2": alpha2,
        "x2": x2,
        "y2": y2,
        "r": r,
        "L": L,
    }


def plot_results(data: Dict[str, np.ndarray], save_path: str | None = None, show: bool = True) -> None:
    """Plot the 2x3 layout similar to the original, with improved labels/layout.

    If save_path is provided, the figure will be saved to that path.
    """
    t = data["t"]
    theta1 = data["theta1"]
    theta2 = data["theta2"]
    x1 = data["x1"]
    x2 = data["x2"]
    y1 = data["y1"]
    y2 = data["y2"]
    L = data.get("L", L_DEFAULT)

    fig, axs = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=False)

    # Top row: Case 1
    axs[0, 0].plot(t, np.rad2deg(theta1) % 360, "b-", linewidth=2)
    axs[0, 0].set_title("Caso 1: Ângulo da Polia (Sem Travagem)")
    axs[0, 0].set_ylabel("θ (°)")
    axs[0, 0].set_ylim(0, 360)
    axs[0, 0].grid(True)

    axs[0, 1].plot(t, x1, "b-", linewidth=2)
    axs[0, 1].set_title("Posição X da Alavanca")
    axs[0, 1].set_ylabel("x (m)")
    axs[0, 1].axhline(-L, color="r", linestyle="--", label="-L")
    axs[0, 1].axhline(L, color="r", linestyle="--", label="+L")
    axs[0, 1].legend()
    axs[0, 1].grid(True)

    axs[0, 2].plot(t, y1, "b-", linewidth=2)
    axs[0, 2].set_title("Posição Y da Alavanca")
    axs[0, 2].set_ylabel("y (m)")
    axs[0, 2].grid(True)

    # Bottom row: Case 2
    axs[1, 0].plot(t, np.rad2deg(theta2) % 360, "b-", linewidth=2)
    axs[1, 0].set_title("Caso 2: Ângulo da Polia (Com Travagem)")
    axs[1, 0].set_xlabel("Tempo (s)")
    axs[1, 0].set_ylabel("θ (°)")
    axs[1, 0].set_ylim(0, 360)
    axs[1, 0].grid(True)

    axs[1, 1].plot(t, x2, "b-", linewidth=2)
    axs[1, 1].set_title("X da Alavanca (Com Travagem)")
    axs[1, 1].set_xlabel("Tempo (s)")
    axs[1, 1].axhline(-L, color="r", linestyle="--")
    axs[1, 1].axhline(L, color="r", linestyle="--")
    axs[1, 1].grid(True)

    axs[1, 2].plot(t, y2, "b-", linewidth=2)
    axs[1, 2].set_title("Y da Alavanca")
    axs[1, 2].set_xlabel("Tempo (s)")
    axs[1, 2].grid(True)

    plt.suptitle("MECANISMO: POLIA + ALAVANCA (T.02 - Biela-Manivela)", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    if save_path:
        fig.savefig(save_path, dpi=300)
        print(f"Saved figure to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def animate_3d(
    data: Dict[str, np.ndarray],
    case: int = 2,
    save_path: str | None = None,
    show: bool = True,
    interval: int = 20,
) -> None:
    """Create a 3D animation of the lever rotating about the origin.

    case: 1 or 2 selects which theta series to animate (1=constant, 2=braking).
    save_path: if provided, attempt to save animation (mp4/gif) using available writers.
    interval: time (ms) between frames.
    """
    t = data["t"]
    if case == 1:
        theta = data["theta1"]
    else:
        theta = data["theta2"]

    L = data.get("L", L_DEFAULT)
    r = data.get("r", R_DEFAULT)

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="3d")

    # set equal aspect-ish limits
    lim = L * 1.2
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim * 0.2, lim * 0.2)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("3D: Alavanca + Polia")

    # draw pulley as a circle in the XY plane (z=0)
    phi = np.linspace(0, 2 * np.pi, 128)
    x_circ = r * np.cos(phi)
    y_circ = r * np.sin(phi)
    z_circ = np.zeros_like(phi)
    ax.plot(x_circ, y_circ, z_circ, color="k", linewidth=1)

    # initial lever line and endpoint marker and trace
    x0 = 0.0
    y0 = 0.0
    z0 = 0.0
    x_end = L * np.sin(theta[0])
    y_end = -L * np.cos(theta[0])

    lever_line, = ax.plot([x0, x_end], [y0, y_end], [z0, 0.0], linewidth=3, color="C0")
    end_point, = ax.plot([x_end], [y_end], [0.0], marker="o", color="C1", markersize=6)
    trace, = ax.plot([x_end], [y_end], [0.0], color="C2", linewidth=1, alpha=0.7)

    xs = [x_end]
    ys = [y_end]
    zs = [0.0]

    def _update(frame: int):
        th = theta[frame]
        xe = L * np.sin(th)
        ye = -L * np.cos(th)
        # update lever
        lever_line.set_data([x0, xe], [y0, ye])
        lever_line.set_3d_properties([z0, 0.0])
        end_point.set_data([xe], [ye])
        end_point.set_3d_properties([0.0])
        # update trace
        xs.append(xe)
        ys.append(ye)
        zs.append(0.0)
        trace.set_data(xs, ys)
        trace.set_3d_properties(zs)
        # rotate view slowly for nicer 3D perception
        ax.view_init(elev=25, azim=(frame * 360.0 / max(1, len(t))))
        return lever_line, end_point, trace

    anim = animation.FuncAnimation(fig, _update, frames=len(t), interval=interval, blit=False)

    if save_path:
        try:
            # choose writer by extension
            if save_path.lower().endswith(".mp4"):
                Writer = animation.FFMpegWriter
                fps = int(round(1000.0 / max(1, interval)))
                writer = Writer(fps=fps)
                anim.save(save_path, writer=writer)
            else:
                # try saving gif via pillow
                anim.save(save_path, writer="pillow", fps=int(round(1000.0 / max(1, interval))))
            print(f"Saved animation to: {save_path}")
        except Exception as e:
            print("Could not save animation:", e)
            print("Tip: to save mp4 ensure ffmpeg is installed and on PATH, or save gif with pillow installed.")

    if show:
        plt.show()
    else:
        plt.close(fig)


def quick_summary(data: Dict[str, np.ndarray]) -> None:
    """Prints a short human-friendly summary similar to the original prints."""
    r = data.get("r", R_DEFAULT)
    L = data.get("L", L_DEFAULT)
    print("=== IMPRESSÃO 3D EM ASA ===")
    print(f"• Polia: raio = {r*1000:.0f} mm → furo Ø6.3 mm")
    print(f"• Alavanca: comprimento = {L*1000:.0f} mm → furos Ø6.3 mm")
    print("• Gira livre, sem travar")
    print("• Material: ASA (resistente)")


def _basic_test() -> None:
    """A minimal smoke test for the simulation outputs.

    Checks that arrays have consistent lengths and that values are finite.
    """
    data = simulate_mechanism()
    t = data["t"]
    assert t.size > 0, "time array empty"
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            assert v.shape == t.shape, f"array '{k}' shape mismatch: {v.shape} vs {t.shape}"
            assert np.all(np.isfinite(v)), f"array '{k}' contains non-finite values"
    print("Basic tests passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate and plot a pulley+lever mechanism.")
    parser.add_argument("--save", "-s", help="Path to save the figure (png, pdf, ...)")
    parser.add_argument("--no-show", action="store_true", help="Do not display the figure interactively")
    parser.add_argument("--test", action="store_true", help="Run a quick internal test and exit")
    args = parser.parse_args()

    if args.test:
        _basic_test()
        return

    data = simulate_mechanism()
    quick_summary(data)
    plot_results(data, save_path=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
