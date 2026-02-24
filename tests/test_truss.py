"""Pytest tests for the 2D Truss FEA solver."""

import math
import pytest
import numpy as np

from src.truss_solver import TrussSolver


# ======================================================================
# Helper
# ======================================================================

def single_bar_solver(L=1.0, E=210e9, A=1e-3):
    """Horizontal single bar: node 0 pinned, node 1 loaded in x."""
    s = TrussSolver()
    s.add_node(0, 0.0, 0.0)
    s.add_node(1, L, 0.0)
    s.add_element(0, 1, E, A)
    s.add_boundary_condition(0, fix_x=True, fix_y=True)
    s.add_boundary_condition(1, fix_y=True)
    return s


# ======================================================================
# Tests
# ======================================================================

class TestSingleAxialBar:
    """Single bar under axial tension: δ = PL / (AE)."""

    def test_displacement(self):
        L, E, A, P = 1.0, 210e9, 1e-3, 10_000.0
        s = single_bar_solver(L, E, A)
        s.add_load(1, Fx=P)
        U, R, stresses = s.solve()
        delta_analytical = P * L / (A * E)
        # Node 1 x-displacement should equal δ
        assert U[2] == pytest.approx(delta_analytical, rel=1e-6)

    def test_stress(self):
        L, E, A, P = 2.0, 200e9, 5e-4, 5_000.0
        s = single_bar_solver(L, E, A)
        s.add_load(1, Fx=P)
        _, _, stresses = s.solve()
        sigma_analytical = P / A
        assert stresses[0] == pytest.approx(sigma_analytical, rel=1e-6)

    def test_reaction_equilibrium(self):
        L, E, A, P = 1.5, 210e9, 2e-3, 20_000.0
        s = single_bar_solver(L, E, A)
        s.add_load(1, Fx=P)
        U, R, _ = s.solve()
        # Sum of x-reactions + applied load = 0
        n = len(s.nodes)
        Rx_sum = sum(R[2 * i] for i in range(n))
        assert Rx_sum + P == pytest.approx(0.0, abs=1e-6)


class TestTwoBarTruss:
    """Classic 2-bar symmetric truss under a vertical load."""

    def _build(self, h=1.0, b=0.5, E=210e9, A=1e-3, P=-5000.0):
        s = TrussSolver()
        s.add_node(0, -b, 0.0)
        s.add_node(1, b, 0.0)
        s.add_node(2, 0.0, h)
        s.add_element(0, 2, E, A)
        s.add_element(1, 2, E, A)
        s.add_boundary_condition(0, fix_x=True, fix_y=True)
        s.add_boundary_condition(1, fix_x=True, fix_y=True)
        s.add_load(2, Fy=P)
        return s

    def test_symmetry(self):
        s = self._build()
        U, R, stresses = s.solve()
        # x-displacement of apex should be near zero (symmetric)
        assert U[4] == pytest.approx(0.0, abs=1e-10)

    def test_equal_stresses(self):
        s = self._build()
        _, _, stresses = s.solve()
        assert abs(stresses[0]) == pytest.approx(abs(stresses[1]), rel=1e-6)

    def test_reaction_sum(self):
        h, b = 1.0, 0.5
        P = -5000.0
        s = self._build(h=h, b=b, P=P)
        U, R, _ = s.solve()
        n = len(s.nodes)
        Fy_sum = sum(R[2 * i + 1] for i in range(n))
        # Sum of y reactions + applied vertical load = 0
        assert Fy_sum + P == pytest.approx(0.0, abs=1e-4)


class TestSingularSystem:
    """Insufficient BCs should raise RuntimeError."""

    def test_singular_raises(self):
        s = TrussSolver()
        s.add_node(0, 0.0, 0.0)
        s.add_node(1, 1.0, 0.0)
        s.add_element(0, 1, 210e9, 1e-3)
        # No boundary conditions at all — singular
        s.add_load(1, Fx=1000.0)
        with pytest.raises((RuntimeError, np.linalg.LinAlgError)):
            s.solve()
