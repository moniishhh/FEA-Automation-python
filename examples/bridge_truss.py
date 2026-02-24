"""Bridge truss example — Warren truss under multiple load cases."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")

from src.mesh_generator import warren_truss
from src.materials import get_material
from src.sections import get_section_properties
from src.visualization import plot_truss

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_bridge_truss():
    mat = get_material("Structural Steel")
    sec = get_section_properties("Circular", d=0.05)

    E = mat["E"]      # 210 GPa
    A = sec["A"]      # ~1.96e-3 m²

    span = 10.0       # m
    height = 2.0      # m
    n_panels = 6

    solver = warren_truss(span, height, n_panels, E, A)

    # Boundary conditions: pin at left, roller at right (bottom chord)
    solver.add_boundary_condition(0,        fix_x=True, fix_y=True)
    solver.add_boundary_condition(n_panels, fix_x=False, fix_y=True)

    # Load case 1: uniform distributed load approximated as nodal loads
    P = -50_000  # N per bottom chord node (downward)
    for i in range(1, n_panels):  # skip supports
        solver.add_load(i, Fx=0.0, Fy=P)

    U, R, stresses = solver.solve()

    print("=" * 60)
    print("Bridge Truss — Warren, 6 panels, 50 kN per internal node")
    print("=" * 60)
    ordered = sorted(solver.nodes.keys())
    for i, nid in enumerate(ordered):
        print(f"  Node {nid:3d}: ux={U[2*i]*1e3:+.4f} mm  uy={U[2*i+1]*1e3:+.4f} mm")

    print("\nElement Stresses (Pa):")
    for ei, s in enumerate(stresses):
        print(f"  Elem {ei:3d}: σ = {s/1e6:+.3f} MPa")

    fig = plot_truss(solver, U, stresses, scale=200)
    out = os.path.join(RESULTS_DIR, "bridge_truss.png")
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved → {out}")


if __name__ == "__main__":
    run_bridge_truss()
