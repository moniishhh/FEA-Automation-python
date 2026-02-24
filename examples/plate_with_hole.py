"""Plate with hole example — stress concentration under uniaxial tension."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import numpy as np

from src.mesh_generator import plate_with_hole
from src.plane_stress import PlaneStressSolver
from src.materials import get_material
from src.visualization import plot_mesh, plot_stress_contour

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_plate_with_hole():
    mat = get_material("Structural Steel")
    E = mat["E"]
    nu = mat["nu"]
    t = 0.01   # m  (10 mm thick plate)

    L = 1.0    # m  (plate length)
    H = 0.5    # m  (plate height)
    hole_center = (L / 2, H / 2)
    hole_radius = 0.08  # m

    nodes, elements = plate_with_hole(L, H, hole_center, hole_radius, mesh_density=12)

    print(f"Mesh: {len(nodes)} nodes, {len(elements)} elements")

    solver = PlaneStressSolver(nodes, elements, E, nu, t)

    # Fix left edge (x ≈ 0): pin nodes
    tol = L / 20
    for i, (x, y) in enumerate(nodes):
        if x < tol:
            solver.add_boundary_condition(i, fix_x=True, fix_y=(y < tol))

    # Apply tension on right edge (x ≈ L)
    sigma_applied = 10e6  # Pa
    F_total = sigma_applied * H * t
    right_nodes = [i for i, (x, y) in enumerate(nodes) if x > L - tol]
    F_node = F_total / len(right_nodes)
    for i in right_nodes:
        solver.add_load(i, Fx=F_node)

    U, stresses, von_mises = solver.solve()

    print(f"Max von Mises stress: {von_mises.max()/1e6:.2f} MPa")
    print(f"Applied stress: {sigma_applied/1e6:.1f} MPa")
    print(f"Stress concentration factor (approx): {von_mises.max()/sigma_applied:.2f}")

    fig1 = plot_mesh(nodes, elements)
    out1 = os.path.join(RESULTS_DIR, "plate_with_hole_mesh.png")
    fig1.savefig(out1, dpi=150)

    fig2 = plot_stress_contour(nodes, elements, von_mises, stress_type="von_mises")
    out2 = os.path.join(RESULTS_DIR, "plate_with_hole_stress.png")
    fig2.savefig(out2, dpi=150)

    print(f"\nFigures saved → {out1}, {out2}")


if __name__ == "__main__":
    run_plate_with_hole()
