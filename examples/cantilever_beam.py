"""Cantilever beam example — compare FEA vs analytical solution."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")

from src.mesh_generator import cantilever_beam
from src.materials import get_material
from src.sections import get_section_properties
from src.visualization import plot_beam_deflection, plot_beam_bmd_sfd

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_cantilever():
    mat = get_material("Structural Steel")
    sec = get_section_properties("Rectangular", b=0.05, h=0.10)

    E = mat["E"]        # 210 GPa
    I = sec["I"]        # 4.167e-6 m⁴
    A = sec["A"]        # 5e-3 m²

    L = 2.0   # m
    P = -10_000.0  # N (downward)
    n_elem = 10

    solver = cantilever_beam(L, n_elem, E, I, A)
    solver.add_load(n_elem, Fy=P)  # point load at free end

    U, R, _ = solver.solve()

    # Tip deflection (node n_elem, v DOF)
    v_tip = U[3 * n_elem + 1]

    # Analytical: δ = PL³ / (3EI)
    delta_analytical = P * L**3 / (3 * E * I)

    print("=" * 60)
    print("Cantilever Beam — 10-element FEA vs analytical")
    print("=" * 60)
    print(f"  E = {E/1e9:.0f} GPa,  I = {I:.4e} m⁴,  L = {L} m,  P = {P/1e3} kN")
    print(f"  FEA tip deflection  : {v_tip*1e3:+.6f} mm")
    print(f"  Analytical δ=PL³/3EI: {delta_analytical*1e3:+.6f} mm")
    error = abs(v_tip - delta_analytical) / abs(delta_analytical) * 100
    print(f"  Error: {error:.3f}%")

    fig1 = plot_beam_deflection(solver, U, scale=1)
    out1 = os.path.join(RESULTS_DIR, "cantilever_deflection.png")
    fig1.savefig(out1, dpi=150)

    fig2 = plot_beam_bmd_sfd(solver, U)
    out2 = os.path.join(RESULTS_DIR, "cantilever_bmd_sfd.png")
    fig2.savefig(out2, dpi=150)

    print(f"\nFigures saved → {out1}, {out2}")


if __name__ == "__main__":
    run_cantilever()
