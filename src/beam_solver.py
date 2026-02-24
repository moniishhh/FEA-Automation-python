"""2D Euler-Bernoulli Beam/Frame FEA solver."""

import numpy as np


class BeamSolver:
    """Assemble and solve a 2-D Euler-Bernoulli beam/frame.

    Each node has 3 DOFs: axial (u), transverse (v), rotation (θ).

    Usage::

        solver = BeamSolver()
        solver.add_node(0, 0.0)
        solver.add_node(1, 5.0)
        solver.add_element(0, 1, E=210e9, I=1e-4, A=0.01)
        solver.add_boundary_condition(0, fix_u=True, fix_v=True, fix_theta=True)
        solver.add_boundary_condition(1, fix_v=True)
        solver.add_load(1, Fy=-10000.0)
        U, R, elem_forces = solver.solve()
    """

    def __init__(self):
        self.nodes = {}      # node_id -> x
        self.elements = []   # (node_i, node_j, E, I, A)
        self.bcs = {}        # node_id -> (fix_u, fix_v, fix_theta)
        self.loads = {}      # node_id -> (Fx, Fy, M)

    # ------------------------------------------------------------------
    # Model building
    # ------------------------------------------------------------------

    def add_node(self, node_id, x):
        """Register a node at position *x* along the beam."""
        self.nodes[node_id] = float(x)

    def add_element(self, node_i, node_j, E, I, A):
        """Add a beam element between two nodes."""
        self.elements.append((node_i, node_j, float(E), float(I), float(A)))

    def add_boundary_condition(self, node_id, fix_u=False, fix_v=False, fix_theta=False):
        """Apply displacement boundary conditions at a node."""
        self.bcs[node_id] = (bool(fix_u), bool(fix_v), bool(fix_theta))

    def add_load(self, node_id, Fx=0.0, Fy=0.0, M=0.0):
        """Apply nodal force (Fx, Fy) and moment M."""
        self.loads[node_id] = (float(Fx), float(Fy), float(M))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _dof_index(self, node_id):
        """Return (dof_u, dof_v, dof_theta) global indices."""
        ordered = sorted(self.nodes.keys())
        idx = ordered.index(node_id)
        base = 3 * idx
        return base, base + 1, base + 2

    @staticmethod
    def _element_stiffness(L, E, I, A):
        """6×6 Euler-Bernoulli beam element stiffness matrix."""
        EA_L = E * A / L
        EI_L3 = E * I / L**3
        EI_L2 = E * I / L**2
        EI_L = E * I / L
        k = np.array([
            [ EA_L,           0,          0, -EA_L,           0,          0],
            [    0,  12*EI_L3,  6*EI_L2,     0, -12*EI_L3,  6*EI_L2],
            [    0,   6*EI_L2,  4*EI_L,      0,  -6*EI_L2,  2*EI_L ],
            [-EA_L,          0,          0,  EA_L,           0,          0],
            [    0, -12*EI_L3, -6*EI_L2,     0,  12*EI_L3, -6*EI_L2],
            [    0,   6*EI_L2,  2*EI_L,      0,  -6*EI_L2,  4*EI_L ],
        ])
        return k

    # ------------------------------------------------------------------
    # Solver
    # ------------------------------------------------------------------

    def solve(self):
        """Assemble and solve K·U = F.

        Returns
        -------
        U : ndarray, shape (3*n_nodes,)
            Nodal DOF vector [m, m, rad].
        R : ndarray, shape (3*n_nodes,)
            Reaction forces/moments.
        elem_forces : list of ndarray
            Local element force vector for each element.
        """
        n = len(self.nodes)
        ndof = 3 * n
        K = np.zeros((ndof, ndof))
        F = np.zeros(ndof)

        # --- Assemble ---
        for node_i, node_j, E, I, A in self.elements:
            xi = self.nodes[node_i]
            xj = self.nodes[node_j]
            L = abs(xj - xi)
            if L < 1e-14:
                raise ValueError(f"Zero-length element between nodes {node_i} and {node_j}.")
            k_elem = self._element_stiffness(L, E, I, A)
            dofs_i = list(self._dof_index(node_i))
            dofs_j = list(self._dof_index(node_j))
            dofs = dofs_i + dofs_j
            for r, gr in enumerate(dofs):
                for col, gc in enumerate(dofs):
                    K[gr, gc] += k_elem[r, col]

        # --- Load vector ---
        for node_id, (Fx, Fy, M) in self.loads.items():
            du, dv, dt = self._dof_index(node_id)
            F[du] += Fx
            F[dv] += Fy
            F[dt] += M

        # --- Fixed DOFs ---
        fixed_dofs = []
        for node_id, (fix_u, fix_v, fix_theta) in self.bcs.items():
            du, dv, dt = self._dof_index(node_id)
            if fix_u:
                fixed_dofs.append(du)
            if fix_v:
                fixed_dofs.append(dv)
            if fix_theta:
                fixed_dofs.append(dt)
        fixed_dofs = sorted(set(fixed_dofs))
        free_dofs = [d for d in range(ndof) if d not in fixed_dofs]

        if not free_dofs:
            raise ValueError("All DOFs are constrained.")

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

        R = K @ U - F

        # --- Element forces ---
        elem_forces = []
        for node_i, node_j, E, I, A in self.elements:
            xi = self.nodes[node_i]
            xj = self.nodes[node_j]
            L = abs(xj - xi)
            k_elem = self._element_stiffness(L, E, I, A)
            dofs_i = list(self._dof_index(node_i))
            dofs_j = list(self._dof_index(node_j))
            dofs = dofs_i + dofs_j
            u_elem = U[dofs]
            f_elem = k_elem @ u_elem
            elem_forces.append(f_elem)

        return U, R, elem_forces
