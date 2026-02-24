"""Pytest tests for the 2D Beam FEA solver."""

import pytest
import numpy as np

from src.beam_solver import BeamSolver


# ======================================================================
# Helpers
# ======================================================================

def make_simply_supported(L=5.0, n_elem=10, E=210e9, I=1e-4, A=0.01):
    s = BeamSolver()
    dx = L / n_elem
    for i in range(n_elem + 1):
        s.add_node(i, i * dx)
    for i in range(n_elem):
        s.add_element(i, i + 1, E, I, A)
    s.add_boundary_condition(0, fix_u=True, fix_v=True)
    s.add_boundary_condition(n_elem, fix_v=True)
    return s, n_elem


def make_cantilever(L=2.0, n_elem=10, E=210e9, I=1e-4, A=0.01):
    s = BeamSolver()
    dx = L / n_elem
    for i in range(n_elem + 1):
        s.add_node(i, i * dx)
    for i in range(n_elem):
        s.add_element(i, i + 1, E, I, A)
    s.add_boundary_condition(0, fix_u=True, fix_v=True, fix_theta=True)
    return s, n_elem


# ======================================================================
# Tests
# ======================================================================

class TestSimplySupportedBeam:
    """Simply supported beam with centre point load: δ_max = PL³/48EI."""

    def test_midspan_deflection(self):
        L = 4.0
        n_elem = 20
        E, I, A = 210e9, 1e-5, 0.01
        P = -10_000.0  # downward

        s, n = make_simply_supported(L, n_elem, E, I, A)
        mid = n_elem // 2
        s.add_load(mid, Fy=P)
        U, R, _ = s.solve()

        v_fea = U[3 * mid + 1]
        delta_analytical = P * L**3 / (48 * E * I)
        assert v_fea == pytest.approx(delta_analytical, rel=0.01)

    def test_reactions_sum_to_load(self):
        L = 6.0
        n_elem = 12
        E, I, A = 210e9, 1e-4, 0.01
        P = -20_000.0

        s, n = make_simply_supported(L, n_elem, E, I, A)
        mid = n_elem // 2
        s.add_load(mid, Fy=P)
        U, R, _ = s.solve()

        n_nodes = n_elem + 1
        Fy_reactions = sum(R[3 * i + 1] for i in range(n_nodes))
        assert Fy_reactions + P == pytest.approx(0.0, abs=1.0)  # within 1 N

    def test_zero_displacement_at_supports(self):
        L = 5.0
        n_elem = 10
        s, n = make_simply_supported(L, n_elem)
        s.add_load(n_elem // 2, Fy=-5000.0)
        U, _, _ = s.solve()
        # v at node 0
        assert U[1] == pytest.approx(0.0, abs=1e-12)
        # v at node n
        assert U[3 * n + 1] == pytest.approx(0.0, abs=1e-12)


class TestCantileverBeam:
    """Cantilever with tip load: δ_tip = PL³/3EI."""

    def test_tip_deflection(self):
        L = 2.0
        n_elem = 10
        E, I, A = 210e9, 1e-4, 0.01
        P = -5_000.0

        s, n = make_cantilever(L, n_elem, E, I, A)
        s.add_load(n, Fy=P)
        U, _, _ = s.solve()

        v_tip = U[3 * n + 1]
        delta_analytical = P * L**3 / (3 * E * I)
        assert v_tip == pytest.approx(delta_analytical, rel=0.01)

    def test_root_clamped(self):
        s, n = make_cantilever()
        s.add_load(n, Fy=-1000.0)
        U, _, _ = s.solve()
        # u, v, θ at root should all be zero
        assert U[0] == pytest.approx(0.0, abs=1e-12)
        assert U[1] == pytest.approx(0.0, abs=1e-12)
        assert U[2] == pytest.approx(0.0, abs=1e-12)

    def test_reactions_equilibrium(self):
        L = 3.0
        n_elem = 8
        E, I, A = 200e9, 2e-5, 0.008
        P = -8_000.0

        s, n = make_cantilever(L, n_elem, E, I, A)
        s.add_load(n, Fy=P)
        U, R, _ = s.solve()

        n_nodes = n_elem + 1
        Fy_total = sum(R[3 * i + 1] for i in range(n_nodes))
        assert Fy_total + P == pytest.approx(0.0, abs=1.0)
