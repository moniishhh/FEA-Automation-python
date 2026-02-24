"""Matplotlib plotting utilities for FEA results."""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


# ======================================================================
# Truss plots
# ======================================================================

def plot_truss(solver, U, stresses, scale=100.0):
    """Plot original and deformed truss shapes side-by-side.

    Parameters
    ----------
    solver : TrussSolver
    U      : ndarray — nodal displacement vector
    stresses : list of float — element stresses [Pa]
    scale  : float — displacement magnification factor

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ordered = sorted(solver.nodes.keys())

    cmap = plt.cm.RdYlGn
    s_arr = np.array(stresses)
    if (s_arr.max() - s_arr.min()) > 0:
        norm = Normalize(vmin=s_arr.min(), vmax=s_arr.max())
    else:
        norm = Normalize(vmin=-1, vmax=1)
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    for ax, deformed in zip(axes, [False, True]):
        for ei, (ni, nj, *_) in enumerate(solver.elements):
            xi, yi = solver.nodes[ni]
            xj, yj = solver.nodes[nj]
            if deformed:
                di_x = 2 * ordered.index(ni)
                di_y = 2 * ordered.index(ni) + 1
                dj_x = 2 * ordered.index(nj)
                dj_y = 2 * ordered.index(nj) + 1
                xi += scale * U[di_x]
                yi += scale * U[di_y]
                xj += scale * U[dj_x]
                yj += scale * U[dj_y]
                color = cmap(norm(stresses[ei]))
            else:
                color = "steelblue"
            ax.plot([xi, xj], [yi, yj], color=color, lw=2)

        # Nodes
        for nid in ordered:
            x, y = solver.nodes[nid]
            if deformed:
                idx = 2 * ordered.index(nid)
                x += scale * U[idx]
                y += scale * U[idx + 1]
            ax.plot(x, y, "ko", ms=4)

        ax.set_aspect("equal")
        ax.set_title("Original" if not deformed else f"Deformed (×{scale})")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.grid(True, alpha=0.3)

    plt.colorbar(sm, ax=axes[1], label="Axial Stress [Pa]")
    plt.tight_layout()
    return fig


# ======================================================================
# Beam plots
# ======================================================================

def plot_beam_deflection(solver, U, scale=100.0):
    """Plot beam deflection curve.

    Returns
    -------
    matplotlib.figure.Figure
    """
    ordered = sorted(solver.nodes.keys())
    xs = np.array([solver.nodes[nid] for nid in ordered])
    vs = np.array([U[3 * i + 1] for i in range(len(ordered))])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(xs, np.zeros_like(xs), "k--", lw=1, label="Undeformed")
    ax.plot(xs, vs * scale, "b-o", ms=4, lw=2, label=f"Deflection ×{scale}")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("v [m]  (scaled)")
    ax.set_title("Beam Deflection")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_beam_bmd_sfd(solver, U):
    """Plot Bending Moment Diagram and Shear Force Diagram.

    Returns
    -------
    matplotlib.figure.Figure
    """
    ordered = sorted(solver.nodes.keys())

    xs_mid = []
    shear = []
    moment_left = []
    moment_right = []
    x_nodes = []

    for node_i, node_j, E, I, A in solver.elements:
        xi = solver.nodes[node_i]
        xj = solver.nodes[node_j]
        L = abs(xj - xi)
        EI_L3 = E * I / L**3
        EI_L2 = E * I / L**2
        EI_L = E * I / L
        EA_L = E * A / L

        dofs_i = list(solver._dof_index(node_i))
        dofs_j = list(solver._dof_index(node_j))
        dofs = dofs_i + dofs_j
        u = U[dofs]

        # Transverse DOFs: v_i = u[1], θ_i = u[2], v_j = u[4], θ_j = u[5]
        V = EI_L3 * (12 * u[1] + 6 * L * u[2] - 12 * u[4] + 6 * L * u[5])
        M_i = EI_L2 * (6 * u[1] + 4 * L * u[2] - 6 * u[4] + 2 * L * u[5])
        M_j = EI_L2 * (-6 * u[1] - 2 * L * u[2] + 6 * u[4] - 4 * L * u[5])

        xs_mid.append((xi + xj) / 2)
        shear.append(float(V))
        moment_left.append(float(M_i))
        moment_right.append(float(M_j))
        x_nodes.append(xi)

    x_nodes.append(solver.nodes[ordered[-1]])
    moments = [moment_left[0]] + [
        (moment_right[i] + moment_left[i + 1]) / 2
        for i in range(len(moment_left) - 1)
    ] + [moment_right[-1]]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.step(xs_mid, shear, where="mid", color="royalblue", lw=2)
    ax1.axhline(0, color="k", lw=0.8)
    ax1.fill_between(xs_mid, 0, shear, alpha=0.2, color="royalblue")
    ax1.set_ylabel("Shear Force [N]")
    ax1.set_title("Shear Force Diagram")
    ax1.grid(True, alpha=0.3)

    ax2.plot(x_nodes, moments, "r-o", ms=4, lw=2)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.fill_between(x_nodes, 0, moments, alpha=0.2, color="red")
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("Bending Moment [N·m]")
    ax2.set_title("Bending Moment Diagram")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# ======================================================================
# Mesh + stress plots
# ======================================================================

def plot_mesh(nodes, elements):
    """Plot a 2-D triangular mesh.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    nodes = np.asarray(nodes)
    elements = np.asarray(elements)
    ax.triplot(nodes[:, 0], nodes[:, 1], elements, "k-", lw=0.5)
    ax.plot(nodes[:, 0], nodes[:, 1], "r.", ms=2)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Mesh  ({len(nodes)} nodes, {len(elements)} elements)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_stress_contour(nodes, elements, stresses, stress_type="von_mises"):
    """Filled contour plot of element stresses.

    Parameters
    ----------
    nodes    : ndarray, shape (n, 2)
    elements : ndarray, shape (m, 3)
    stresses : ndarray
        If *stress_type* in ``{"sx", "sy", "txy"}``: shape (m, 3) array of
        [σx, σy, τxy] per element.  For ``"von_mises"``: shape (m,) array.
    stress_type : str
        One of ``"von_mises"``, ``"sx"``, ``"sy"``, ``"txy"``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    nodes = np.asarray(nodes)
    elements = np.asarray(elements)
    stresses = np.asarray(stresses)

    labels = {"von_mises": "Von Mises [Pa]", "sx": "σx [Pa]",
              "sy": "σy [Pa]", "txy": "τxy [Pa]"}
    idx_map = {"sx": 0, "sy": 1, "txy": 2}

    if stress_type == "von_mises":
        s_elem = stresses if stresses.ndim == 1 else np.sqrt(
            stresses[:, 0]**2 - stresses[:, 0]*stresses[:, 1]
            + stresses[:, 1]**2 + 3 * stresses[:, 2]**2
        )
    else:
        s_elem = stresses[:, idx_map[stress_type]]

    # Interpolate element values to nodes (simple average)
    n_nodes = len(nodes)
    node_stress = np.zeros(n_nodes)
    node_count = np.zeros(n_nodes)
    for ei, tri in enumerate(elements):
        for nid in tri:
            node_stress[nid] += s_elem[ei]
            node_count[nid] += 1
    mask = node_count > 0
    node_stress[mask] /= node_count[mask]

    fig, ax = plt.subplots(figsize=(9, 6))
    triang = mtri.Triangulation(nodes[:, 0], nodes[:, 1], elements)
    tcf = ax.tricontourf(triang, node_stress, levels=20, cmap="jet")
    ax.triplot(triang, "k-", lw=0.3, alpha=0.4)
    plt.colorbar(tcf, ax=ax, label=labels.get(stress_type, "Stress [Pa]"))
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Stress Contour — {labels.get(stress_type, stress_type)}")
    plt.tight_layout()
    return fig
