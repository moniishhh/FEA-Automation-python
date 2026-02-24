"""2D Plane Stress FEA solver using Constant Strain Triangle (CST) elements."""

import numpy as np


def cst_stiffness(nodes, E, nu, t):
    """Compute the 6×6 stiffness matrix for a CST element.

    Parameters
    ----------
    nodes : array-like, shape (3, 2)
        Global (x, y) coordinates of the three triangle vertices.
    E : float
        Young's modulus [Pa].
    nu : float
        Poisson's ratio.
    t : float
        Thickness [m].

    Returns
    -------
    K_e : ndarray, shape (6, 6)
    B   : ndarray, shape (3, 6)  — strain-displacement matrix
    D   : ndarray, shape (3, 3)  — constitutive matrix
    area : float                  — element area [m²]
    """
    nodes = np.asarray(nodes, dtype=float)
    x1, y1 = nodes[0]
    x2, y2 = nodes[1]
    x3, y3 = nodes[2]

    # Area via cross product
    area = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
    if area < 1e-20:
        raise ValueError("Degenerate triangle element (zero area).")

    # Strain-displacement matrix B
    b1 = y2 - y3
    b2 = y3 - y1
    b3 = y1 - y2
    c1 = x3 - x2
    c2 = x1 - x3
    c3 = x2 - x1

    B = (1 / (2 * area)) * np.array([
        [b1,  0, b2,  0, b3,  0],
        [ 0, c1,  0, c2,  0, c3],
        [c1, b1, c2, b2, c3, b3],
    ])

    # Constitutive matrix D (plane stress)
    D = (E / (1 - nu**2)) * np.array([
        [1,  nu,         0],
        [nu,  1,         0],
        [0,   0, (1-nu)/2],
    ])

    K_e = t * area * B.T @ D @ B
    return K_e, B, D, area


def compute_element_stress(B, D, u_element):
    """Compute stress vector [σx, σy, τxy] for a CST element.

    Parameters
    ----------
    B : ndarray, shape (3, 6)
    D : ndarray, shape (3, 3)
    u_element : ndarray, shape (6,)
        Element nodal displacement vector [u1, v1, u2, v2, u3, v3].

    Returns
    -------
    sigma : ndarray, shape (3,)  — [σx, σy, τxy]
    """
    return D @ B @ np.asarray(u_element, dtype=float)


def compute_von_mises(sigma_x, sigma_y, tau_xy):
    """Compute von Mises stress from 2-D plane stress components."""
    return float(np.sqrt(sigma_x**2 - sigma_x * sigma_y + sigma_y**2 + 3 * tau_xy**2))


class PlaneStressSolver:
    """Assemble and solve a 2-D plane stress problem.

    Parameters
    ----------
    nodes : array-like, shape (n_nodes, 2)
        Global node coordinates.
    elements : array-like, shape (n_elem, 3)
        Element connectivity (0-based node indices).
    E : float
    nu : float
    t : float
        Thickness [m].
    """

    def __init__(self, nodes, elements, E, nu, t):
        self.nodes = np.asarray(nodes, dtype=float)
        self.elements = np.asarray(elements, dtype=int)
        self.E = float(E)
        self.nu = float(nu)
        self.t = float(t)
        self.bcs = []    # list of (dof_index, prescribed_value)
        self.loads = {}  # dof_index -> force

    # ------------------------------------------------------------------
    # Model building
    # ------------------------------------------------------------------

    def add_boundary_condition(self, node_id, fix_x=False, fix_y=False):
        """Prescribe zero displacement at *node_id*."""
        if fix_x:
            self.bcs.append(2 * node_id)
        if fix_y:
            self.bcs.append(2 * node_id + 1)

    def add_load(self, node_id, Fx=0.0, Fy=0.0):
        """Apply nodal force at *node_id*."""
        self.loads[2 * node_id] = self.loads.get(2 * node_id, 0.0) + Fx
        self.loads[2 * node_id + 1] = self.loads.get(2 * node_id + 1, 0.0) + Fy

    # ------------------------------------------------------------------
    # Solver
    # ------------------------------------------------------------------

    def solve(self):
        """Assemble and solve the system.

        Returns
        -------
        U : ndarray, shape (2*n_nodes,)
            Nodal displacements [m].
        stresses : ndarray, shape (n_elem, 3)
            Element stresses [σx, σy, τxy] [Pa].
        von_mises : ndarray, shape (n_elem,)
            Von Mises stress per element [Pa].
        """
        n_nodes = len(self.nodes)
        ndof = 2 * n_nodes
        K = np.zeros((ndof, ndof))
        F = np.zeros(ndof)

        B_list, D_global = [], None

        for elem in self.elements:
            coords = self.nodes[elem]
            K_e, B, D, _ = cst_stiffness(coords, self.E, self.nu, self.t)
            D_global = D
            B_list.append(B)
            dofs = np.array([2*elem[0], 2*elem[0]+1,
                             2*elem[1], 2*elem[1]+1,
                             2*elem[2], 2*elem[2]+1])
            for r, gr in enumerate(dofs):
                for col, gc in enumerate(dofs):
                    K[gr, gc] += K_e[r, col]

        for dof_idx, force in self.loads.items():
            F[dof_idx] += force

        fixed_dofs = sorted(set(self.bcs))
        free_dofs = [d for d in range(ndof) if d not in fixed_dofs]

        K_ff = K[np.ix_(free_dofs, free_dofs)]
        F_f = F[free_dofs]

        try:
            U_f = np.linalg.solve(K_ff, F_f)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                "Stiffness matrix is singular. Check boundary conditions."
            ) from exc

        U = np.zeros(ndof)
        for i, d in enumerate(free_dofs):
            U[d] = U_f[i]

        stresses = []
        von_mises = []
        for i, elem in enumerate(self.elements):
            dofs = np.array([2*elem[0], 2*elem[0]+1,
                             2*elem[1], 2*elem[1]+1,
                             2*elem[2], 2*elem[2]+1])
            u_elem = U[dofs]
            sigma = compute_element_stress(B_list[i], D_global, u_elem)
            stresses.append(sigma)
            von_mises.append(compute_von_mises(*sigma))

        return U, np.array(stresses), np.array(von_mises)
