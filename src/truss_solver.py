"""2D Truss FEA solver using the Direct Stiffness Method."""

import numpy as np


class TrussSolver:
    """Assemble and solve a 2-D pin-jointed truss.

    Usage::

        solver = TrussSolver()
        solver.add_node(0, 0.0, 0.0)
        solver.add_node(1, 1.0, 0.0)
        solver.add_element(0, 1, E=210e9, A=0.01)
        solver.add_boundary_condition(0, fix_x=True, fix_y=True)
        solver.add_load(1, Fx=1000.0, Fy=0.0)
        U, R, stresses = solver.solve()
    """

    def __init__(self):
        self.nodes = {}          # node_id -> (x, y)
        self.elements = []       # list of (node_i, node_j, E, A)
        self.bcs = {}            # node_id -> (fix_x, fix_y)
        self.loads = {}          # node_id -> (Fx, Fy)

    # ------------------------------------------------------------------
    # Model building
    # ------------------------------------------------------------------

    def add_node(self, node_id, x, y):
        """Register a node."""
        self.nodes[node_id] = (float(x), float(y))

    def add_element(self, node_i, node_j, E, A):
        """Add a truss element between two nodes."""
        self.elements.append((node_i, node_j, float(E), float(A)))

    def add_boundary_condition(self, node_id, fix_x=False, fix_y=False):
        """Apply displacement boundary conditions at a node."""
        self.bcs[node_id] = (bool(fix_x), bool(fix_y))

    def add_load(self, node_id, Fx=0.0, Fy=0.0):
        """Apply a nodal force."""
        self.loads[node_id] = (float(Fx), float(Fy))

    # ------------------------------------------------------------------
    # Solver
    # ------------------------------------------------------------------

    def _dof_index(self, node_id):
        """Return (dof_x, dof_y) global indices for a node."""
        ordered = sorted(self.nodes.keys())
        idx = ordered.index(node_id)
        return 2 * idx, 2 * idx + 1

    def solve(self):
        """Assemble and solve the linear system K·U = F.

        Returns
        -------
        U : ndarray, shape (2*n_nodes,)
            Nodal displacement vector [m].
        R : ndarray, shape (2*n_nodes,)
            Reaction force vector [N].
        stresses : list of float
            Axial stress in each element [Pa].
        """
        n = len(self.nodes)
        ndof = 2 * n
        K = np.zeros((ndof, ndof))
        F = np.zeros(ndof)

        # --- Assemble global stiffness matrix ---
        for node_i, node_j, E, A in self.elements:
            xi, yi = self.nodes[node_i]
            xj, yj = self.nodes[node_j]
            dx = xj - xi
            dy = yj - yi
            L = np.hypot(dx, dy)
            if L < 1e-14:
                raise ValueError(f"Zero-length element between nodes {node_i} and {node_j}.")
            c = dx / L
            s = dy / L
            k_local = (E * A / L) * np.array([
                [ c*c,  c*s, -c*c, -c*s],
                [ c*s,  s*s, -c*s, -s*s],
                [-c*c, -c*s,  c*c,  c*s],
                [-c*s, -s*s,  c*s,  s*s],
            ])
            dofs = [*self._dof_index(node_i), *self._dof_index(node_j)]
            for r, gr in enumerate(dofs):
                for col, gc in enumerate(dofs):
                    K[gr, gc] += k_local[r, col]

        # --- Assemble load vector ---
        for node_id, (Fx, Fy) in self.loads.items():
            di, dj = self._dof_index(node_id)
            F[di] += Fx
            F[dj] += Fy

        # --- Identify fixed DOFs ---
        fixed_dofs = []
        for node_id, (fix_x, fix_y) in self.bcs.items():
            di, dj = self._dof_index(node_id)
            if fix_x:
                fixed_dofs.append(di)
            if fix_y:
                fixed_dofs.append(dj)
        fixed_dofs = sorted(set(fixed_dofs))
        free_dofs = [d for d in range(ndof) if d not in fixed_dofs]

        if not free_dofs:
            raise ValueError("All DOFs are constrained — the structure is fully fixed.")

        K_ff = K[np.ix_(free_dofs, free_dofs)]
        F_f = F[free_dofs]

        try:
            U_f = np.linalg.solve(K_ff, F_f)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                "Stiffness matrix is singular. Check boundary conditions and connectivity."
            ) from exc

        U = np.zeros(ndof)
        for i, d in enumerate(free_dofs):
            U[d] = U_f[i]

        # --- Reactions ---
        R = K @ U - F

        # --- Element stresses ---
        stresses = []
        for node_i, node_j, E, A in self.elements:
            xi, yi = self.nodes[node_i]
            xj, yj = self.nodes[node_j]
            dx = xj - xi
            dy = yj - yi
            L = np.hypot(dx, dy)
            c = dx / L
            s = dy / L
            di_x, di_y = self._dof_index(node_i)
            dj_x, dj_y = self._dof_index(node_j)
            u_elem = np.array([U[di_x], U[di_y], U[dj_x], U[dj_y]])
            stress = (E / L) * np.dot([-c, -s, c, s], u_elem)
            stresses.append(float(stress))

        return U, R, stresses
