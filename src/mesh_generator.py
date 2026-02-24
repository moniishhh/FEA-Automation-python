"""Geometry templates and Delaunay meshing helpers."""

import numpy as np
from scipy.spatial import Delaunay

from src.truss_solver import TrussSolver
from src.beam_solver import BeamSolver


# ======================================================================
# Truss templates
# ======================================================================

def warren_truss(span, height, n_panels, E, A):
    """Build a Warren truss and return a configured :class:`TrussSolver`.

    Parameters
    ----------
    span : float  — total horizontal span [m]
    height : float — truss height [m]
    n_panels : int — number of panels (must be ≥ 2)
    E : float — Young's modulus [Pa]
    A : float — cross-sectional area [m²]
    """
    solver = TrussSolver()
    panel_len = span / n_panels

    # Bottom chord nodes (even IDs 0..n_panels)
    for i in range(n_panels + 1):
        solver.add_node(i, i * panel_len, 0.0)

    # Top chord nodes (odd IDs starting at n_panels+1)
    n_top = n_panels - 1
    for i in range(n_top):
        node_id = n_panels + 1 + i
        solver.add_node(node_id, (i + 1) * panel_len, height)

    # Bottom chord elements
    for i in range(n_panels):
        solver.add_element(i, i + 1, E, A)

    # Top chord elements
    top_start = n_panels + 1
    for i in range(n_top - 1):
        solver.add_element(top_start + i, top_start + i + 1, E, A)

    # Diagonal elements
    for i in range(n_top):
        top_node = top_start + i
        solver.add_element(i, top_node, E, A)
        solver.add_element(i + 1, top_node, E, A)
    # Last diagonals to last bottom node
    if n_top > 0:
        solver.add_element(top_start + n_top - 1, n_panels, E, A)

    return solver


def pratt_truss(span, height, n_panels, E, A):
    """Build a Pratt truss and return a configured :class:`TrussSolver`.

    Parameters
    ----------
    span, height, n_panels, E, A — same as :func:`warren_truss`.
    """
    solver = TrussSolver()
    panel_len = span / n_panels

    # Bottom chord nodes 0..n_panels
    for i in range(n_panels + 1):
        solver.add_node(i, i * panel_len, 0.0)

    # Top chord nodes n_panels+1 .. 2*n_panels+1
    top_start = n_panels + 1
    for i in range(n_panels + 1):
        solver.add_node(top_start + i, i * panel_len, height)

    # Bottom chord
    for i in range(n_panels):
        solver.add_element(i, i + 1, E, A)

    # Top chord
    for i in range(n_panels):
        solver.add_element(top_start + i, top_start + i + 1, E, A)

    # Verticals
    for i in range(n_panels + 1):
        solver.add_element(i, top_start + i, E, A)

    # Diagonals (Pratt: tension diagonals point toward centre)
    mid = n_panels // 2
    for i in range(n_panels):
        if i < mid:
            solver.add_element(i + 1, top_start + i, E, A)
        else:
            solver.add_element(i, top_start + i + 1, E, A)

    return solver


# ======================================================================
# Beam templates
# ======================================================================

def _build_beam(length, n_elements, E, I, A, bc_func):
    """Internal helper that builds a BeamSolver with uniformly spaced nodes."""
    solver = BeamSolver()
    dx = length / n_elements
    for i in range(n_elements + 1):
        solver.add_node(i, i * dx)
    for i in range(n_elements):
        solver.add_element(i, i + 1, E, I, A)
    bc_func(solver, n_elements)
    return solver


def simply_supported_beam(length, n_elements, E, I, A):
    """Simply-supported beam: pin at left end, roller at right end."""
    def bc(solver, n):
        solver.add_boundary_condition(0, fix_u=True, fix_v=True, fix_theta=False)
        solver.add_boundary_condition(n, fix_u=False, fix_v=True, fix_theta=False)
    return _build_beam(length, n_elements, E, I, A, bc)


def cantilever_beam(length, n_elements, E, I, A):
    """Cantilever beam: fully fixed at left end."""
    def bc(solver, n):
        solver.add_boundary_condition(0, fix_u=True, fix_v=True, fix_theta=True)
    return _build_beam(length, n_elements, E, I, A, bc)


def fixed_fixed_beam(length, n_elements, E, I, A):
    """Fixed-fixed beam: both ends fully clamped."""
    def bc(solver, n):
        solver.add_boundary_condition(0, fix_u=True, fix_v=True, fix_theta=True)
        solver.add_boundary_condition(n, fix_u=True, fix_v=True, fix_theta=True)
    return _build_beam(length, n_elements, E, I, A, bc)


# ======================================================================
# Plate templates (Delaunay meshing)
# ======================================================================

def rectangular_plate(L, H, mesh_density):
    """Generate a rectangular plate mesh.

    Parameters
    ----------
    L : float — plate length [m]
    H : float — plate height [m]
    mesh_density : int — approximate number of points along each edge

    Returns
    -------
    nodes : ndarray, shape (n, 2)
    elements : ndarray, shape (m, 3) — 0-based node indices
    """
    nx = max(2, mesh_density)
    ny = max(2, mesh_density)
    xs = np.linspace(0, L, nx)
    ys = np.linspace(0, H, ny)
    xx, yy = np.meshgrid(xs, ys)
    nodes = np.column_stack([xx.ravel(), yy.ravel()])
    tri = Delaunay(nodes)
    return nodes, tri.simplices


def plate_with_hole(L, H, hole_center, hole_radius, mesh_density):
    """Generate a rectangular plate mesh with a circular hole.

    Nodes inside the hole are excluded and the mesh is retriangulated.

    Parameters
    ----------
    L, H : float — plate dimensions [m]
    hole_center : (float, float) — (cx, cy) centre of hole [m]
    hole_radius : float — hole radius [m]
    mesh_density : int — approximate number of points along each edge

    Returns
    -------
    nodes : ndarray, shape (n, 2)
    elements : ndarray, shape (m, 3)
    """
    nx = max(2, mesh_density)
    ny = max(2, mesh_density)
    xs = np.linspace(0, L, nx)
    ys = np.linspace(0, H, ny)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.column_stack([xx.ravel(), yy.ravel()])

    # Remove points inside hole
    cx, cy = hole_center
    dist = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    pts = pts[dist > hole_radius]

    if len(pts) < 3:
        raise ValueError("Hole too large — no nodes remain outside it.")

    tri = Delaunay(pts)

    # Remove elements whose centroid falls inside the hole
    centroids = pts[tri.simplices].mean(axis=1)
    d_centroids = np.hypot(centroids[:, 0] - cx, centroids[:, 1] - cy)
    valid = d_centroids > hole_radius
    elements = tri.simplices[valid]

    return pts, elements
