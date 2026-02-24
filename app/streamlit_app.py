"""Interactive Streamlit FEA dashboard."""

import sys
import os

# Make src importable when running via `streamlit run app/streamlit_app.py`
ROOT = os.path.join(os.path.dirname(__file__), "..")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")

from src.materials import MATERIAL_LIBRARY, get_material
from src.sections import get_section_properties
from src.truss_solver import TrussSolver
from src.beam_solver import BeamSolver
from src.plane_stress import PlaneStressSolver
from src.mesh_generator import (
    warren_truss, pratt_truss,
    simply_supported_beam, cantilever_beam, fixed_fixed_beam,
    rectangular_plate, plate_with_hole,
)
from src.visualization import (
    plot_truss, plot_beam_deflection, plot_beam_bmd_sfd,
    plot_mesh, plot_stress_contour,
)

# ======================================================================
# Page config
# ======================================================================

st.set_page_config(
    page_title="PyFEA — Finite Element Analysis",
    page_icon="🔧",
    layout="wide",
)

st.title("🔧 PyFEA — Finite Element Analysis Automation")
st.caption("Truss · Beam · Plane Stress | Direct Stiffness Method")

# ======================================================================
# Sidebar
# ======================================================================

with st.sidebar:
    st.header("⚙️ Analysis Setup")

    # --- Analysis type ---
    analysis_type = st.selectbox(
        "Analysis Type",
        ["2D Truss", "2D Beam/Frame", "2D Plane Stress"],
    )

    st.divider()

    # ---- Geometry ----
    st.subheader("📐 Geometry")

    if analysis_type == "2D Truss":
        template = st.selectbox("Template", ["Warren Truss", "Pratt Truss"])
        span   = st.number_input("Span [m]",   min_value=1.0, value=10.0, step=0.5)
        height = st.number_input("Height [m]", min_value=0.5, value=2.0,  step=0.25)
        n_panels = st.slider("Panels", min_value=2, max_value=16, value=6)

    elif analysis_type == "2D Beam/Frame":
        template = st.selectbox(
            "Template",
            ["Simply Supported", "Cantilever", "Fixed-Fixed"],
        )
        length  = st.number_input("Length [m]",     min_value=0.5, value=5.0, step=0.5)
        n_elem  = st.slider("Number of Elements", min_value=2, max_value=40, value=10)

    else:  # Plane Stress
        template = st.selectbox("Template", ["Rectangular Plate", "Plate with Hole"])
        L_plate = st.number_input("Plate Length [m]",  min_value=0.1, value=1.0, step=0.1)
        H_plate = st.number_input("Plate Height [m]",  min_value=0.1, value=0.5, step=0.1)
        mesh_density = st.slider("Mesh Density", min_value=4, max_value=24, value=10)
        t_plate = st.number_input("Thickness [m]", min_value=0.001, value=0.01, step=0.001,
                                  format="%.3f")
        if template == "Plate with Hole":
            hole_cx = st.number_input("Hole Centre x [m]", value=L_plate / 2, step=0.05)
            hole_cy = st.number_input("Hole Centre y [m]", value=H_plate / 2, step=0.05)
            hole_r  = st.number_input("Hole Radius [m]",   min_value=0.01,
                                      max_value=min(L_plate, H_plate) * 0.4,
                                      value=min(0.08, min(L_plate, H_plate) * 0.15),
                                      step=0.01)

    st.divider()

    # ---- Material ----
    st.subheader("🧱 Material")
    mat_names = list(MATERIAL_LIBRARY.keys()) + ["Custom"]
    mat_choice = st.selectbox("Material", mat_names)

    if mat_choice == "Custom":
        E_custom  = st.number_input("E [GPa]", min_value=1.0, value=210.0) * 1e9
        nu_custom = st.number_input("ν (Poisson)", min_value=0.0, max_value=0.49,
                                    value=0.30, step=0.01)
        mat = get_material("Custom", E=E_custom, nu=nu_custom)
    else:
        mat = get_material(mat_choice)
        st.info(
            f"E = {mat['E']/1e9:.0f} GPa | ν = {mat['nu']} | "
            f"ρ = {mat['rho']} kg/m³ | σ_y = {mat['sigma_y']/1e6:.0f} MPa"
        )

    E  = mat["E"]
    nu = mat["nu"]

    # ---- Cross-section (Truss / Beam) ----
    if analysis_type != "2D Plane Stress":
        st.divider()
        st.subheader("📏 Cross-Section")
        sec_type = st.selectbox(
            "Section Type",
            ["Rectangular", "Circular", "I-Beam", "Hollow Circular", "Custom"],
        )
        if sec_type == "Rectangular":
            b_s = st.number_input("Width b [m]",  min_value=0.001, value=0.05, step=0.005, format="%.3f")
            h_s = st.number_input("Height h [m]", min_value=0.001, value=0.10, step=0.005, format="%.3f")
            sec = get_section_properties("Rectangular", b=b_s, h=h_s)
        elif sec_type == "Circular":
            d_s = st.number_input("Diameter d [m]", min_value=0.001, value=0.05, step=0.005, format="%.3f")
            sec = get_section_properties("Circular", d=d_s)
        elif sec_type == "I-Beam":
            bf = st.number_input("Flange Width [m]",     min_value=0.01, value=0.10, step=0.01)
            tf = st.number_input("Flange Thickness [m]", min_value=0.001, value=0.01, step=0.001, format="%.3f")
            hw = st.number_input("Web Height [m]",       min_value=0.01, value=0.15, step=0.01)
            tw = st.number_input("Web Thickness [m]",    min_value=0.001, value=0.008, step=0.001, format="%.3f")
            sec = get_section_properties("I-Beam", flange_width=bf, flange_thickness=tf,
                                         web_height=hw, web_thickness=tw)
        elif sec_type == "Hollow Circular":
            D_s = st.number_input("Outer Diameter D [m]", min_value=0.01, value=0.10, step=0.01)
            d_s = st.number_input("Inner Diameter d [m]", min_value=0.001,
                                  max_value=D_s - 0.001, value=0.08, step=0.001, format="%.3f")
            sec = get_section_properties("Hollow Circular", D=D_s, d=d_s)
        else:
            A_custom = st.number_input("Area A [m²]",           min_value=1e-6, value=5e-3, format="%.6f")
            I_custom = st.number_input("Moment of Inertia I [m⁴]", min_value=1e-12,
                                       value=4.167e-6, format="%.4e")
            sec = {"A": A_custom, "I": I_custom}

        A_sec = sec["A"]
        I_sec = sec["I"]
        st.info(f"A = {A_sec:.4e} m²  |  I = {I_sec:.4e} m⁴")

    # ---- Loads ----
    st.divider()
    st.subheader("🔩 Loads")

    if analysis_type == "2D Truss":
        load_node = st.number_input("Load Node ID", min_value=0, value=3, step=1)
        Fx_kN = st.number_input("Fx [kN]", value=0.0, step=1.0)
        Fy_kN = st.number_input("Fy [kN]", value=-50.0, step=1.0)
        Fx_N  = Fx_kN * 1e3
        Fy_N  = Fy_kN * 1e3

    elif analysis_type == "2D Beam/Frame":
        load_node = st.number_input("Load Node ID", min_value=0, value=n_elem, step=1)
        Fx_kN = st.number_input("Fx [kN]", value=0.0, step=1.0)
        Fy_kN = st.number_input("Fy [kN]", value=-10.0, step=1.0)
        M_kNm = st.number_input("Moment [kN·m]", value=0.0, step=1.0)
        Fx_N  = Fx_kN * 1e3
        Fy_N  = Fy_kN * 1e3
        M_Nm  = M_kNm * 1e3

    else:  # Plane Stress
        ps_node = st.number_input("Load Node ID", min_value=0, value=0, step=1)
        ps_Fx   = st.number_input("Fx [kN]", value=1.0, step=0.5) * 1e3
        ps_Fy   = st.number_input("Fy [kN]", value=0.0, step=0.5) * 1e3

    # ---- Solve button ----
    st.divider()
    solve = st.button("🚀 SOLVE", type="primary", use_container_width=True)

# ======================================================================
# Main area
# ======================================================================

col_left, col_right = st.columns(2)

# ---- 2D Truss ----
if analysis_type == "2D Truss":

    # Build solver
    if template == "Warren Truss":
        solver = warren_truss(span, height, n_panels, E, A_sec)
    else:
        solver = pratt_truss(span, height, n_panels, E, A_sec)

    # Supports
    solver.add_boundary_condition(0,        fix_x=True, fix_y=True)
    solver.add_boundary_condition(n_panels, fix_x=False, fix_y=True)

    with col_left:
        st.subheader("📊 Mesh Preview")
        # Quick geometry sketch (no solve needed)
        import matplotlib.pyplot as plt
        fig_pre, ax_pre = plt.subplots(figsize=(7, 4))
        ordered = sorted(solver.nodes.keys())
        for ni, nj, *_ in solver.elements:
            xi, yi = solver.nodes[ni]
            xj, yj = solver.nodes[nj]
            ax_pre.plot([xi, xj], [yi, yj], "b-", lw=1.5)
        for nid in ordered:
            x, y = solver.nodes[nid]
            ax_pre.plot(x, y, "ko", ms=5)
        ax_pre.set_aspect("equal")
        ax_pre.set_title(f"{template} — {n_panels} panels")
        ax_pre.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_pre)
        plt.close(fig_pre)

    if solve:
        valid_nodes = sorted(solver.nodes.keys())
        if load_node not in valid_nodes:
            st.error(f"Node {load_node} does not exist. Valid IDs: {valid_nodes}")
        else:
            solver.add_load(load_node, Fx=Fx_N, Fy=Fy_N)
            try:
                U, R, stresses = solver.solve()

                with col_left:
                    st.subheader("🔵 Deformed Shape")
                    fig_d = plot_truss(solver, U, stresses, scale=200)
                    st.pyplot(fig_d)
                    import matplotlib.pyplot as plt; plt.close(fig_d)

                with col_right:
                    st.subheader("📈 Results")
                    u_max = np.abs(U).max()
                    s_max = max(abs(s) for s in stresses)
                    st.metric("Max Displacement", f"{u_max*1e3:.4f} mm")
                    st.metric("Max |Stress|",     f"{s_max/1e6:.3f} MPa")
                    if mat.get("sigma_y"):
                        sf = mat["sigma_y"] / s_max if s_max > 0 else float("inf")
                        st.metric("Safety Factor (yield)", f"{sf:.2f}")

                    # Nodal displacements table
                    st.subheader("🗂 Nodal Displacements")
                    rows = []
                    for i, nid in enumerate(sorted(solver.nodes.keys())):
                        rows.append({
                            "Node": nid,
                            "ux [mm]": round(U[2*i]*1e3, 5),
                            "uy [mm]": round(U[2*i+1]*1e3, 5),
                        })
                    st.dataframe(rows, use_container_width=True)

                    st.subheader("🗂 Element Stresses")
                    s_rows = [{"Element": i, "σ [MPa]": round(s/1e6, 4)}
                              for i, s in enumerate(stresses)]
                    st.dataframe(s_rows, use_container_width=True)

            except (RuntimeError, ValueError) as exc:
                st.error(f"Solver error: {exc}")

# ---- 2D Beam/Frame ----
elif analysis_type == "2D Beam/Frame":

    if template == "Simply Supported":
        solver = simply_supported_beam(length, n_elem, E, I_sec, A_sec)
    elif template == "Cantilever":
        solver = cantilever_beam(length, n_elem, E, I_sec, A_sec)
    else:
        solver = fixed_fixed_beam(length, n_elem, E, I_sec, A_sec)

    with col_left:
        st.subheader("📊 Beam Preview")
        import matplotlib.pyplot as plt
        fig_pre, ax_pre = plt.subplots(figsize=(8, 2))
        ax_pre.plot([0, length], [0, 0], "b-", lw=3)
        for i in range(n_elem + 1):
            ax_pre.plot(i * length / n_elem, 0, "ko", ms=5)
        ax_pre.set_xlim(-0.2, length + 0.2)
        ax_pre.set_ylim(-0.5, 0.5)
        ax_pre.set_title(f"{template} Beam — {n_elem} elements")
        ax_pre.axis("off")
        plt.tight_layout()
        st.pyplot(fig_pre)
        plt.close(fig_pre)

    if solve:
        valid_nodes = sorted(solver.nodes.keys())
        if load_node not in valid_nodes:
            st.error(f"Node {load_node} does not exist. Valid IDs: {valid_nodes}")
        else:
            solver.add_load(load_node, Fx=Fx_N, Fy=Fy_N, M=M_Nm)
            try:
                U, R, elem_forces = solver.solve()

                with col_left:
                    st.subheader("🔵 Deflection")
                    fig_d = plot_beam_deflection(solver, U, scale=1)
                    st.pyplot(fig_d)
                    import matplotlib.pyplot as plt; plt.close(fig_d)

                    st.subheader("📉 BMD & SFD")
                    fig_bmd = plot_beam_bmd_sfd(solver, U)
                    st.pyplot(fig_bmd)
                    plt.close(fig_bmd)

                with col_right:
                    st.subheader("📈 Results")
                    v_all = [U[3*i+1] for i in range(n_elem + 1)]
                    v_max = max(abs(v) for v in v_all)
                    st.metric("Max |Deflection|", f"{v_max*1e3:.4f} mm")

                    st.subheader("🗂 Nodal Displacements")
                    rows = []
                    ordered = sorted(solver.nodes.keys())
                    for i, nid in enumerate(ordered):
                        rows.append({
                            "Node": nid,
                            "x [m]":    round(solver.nodes[nid], 3),
                            "u [mm]":   round(U[3*i]*1e3, 5),
                            "v [mm]":   round(U[3*i+1]*1e3, 5),
                            "θ [mrad]": round(U[3*i+2]*1e3, 5),
                        })
                    st.dataframe(rows, use_container_width=True)

            except (RuntimeError, ValueError) as exc:
                st.error(f"Solver error: {exc}")

# ---- 2D Plane Stress ----
else:
    try:
        if template == "Rectangular Plate":
            nodes, elements = rectangular_plate(L_plate, H_plate, mesh_density)
        else:
            nodes, elements = plate_with_hole(
                L_plate, H_plate,
                hole_center=(hole_cx, hole_cy),
                hole_radius=hole_r,
                mesh_density=mesh_density,
            )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    with col_left:
        st.subheader("📊 Mesh Preview")
        fig_mesh = plot_mesh(nodes, elements)
        st.pyplot(fig_mesh)
        import matplotlib.pyplot as plt; plt.close(fig_mesh)
        st.caption(f"{len(nodes)} nodes · {len(elements)} elements")

    if solve:
        solver = PlaneStressSolver(nodes, elements, E, nu, t_plate)

        # Fix left edge
        tol = L_plate / (mesh_density * 2)
        for i, (x, y) in enumerate(nodes):
            if x < tol:
                solver.add_boundary_condition(i, fix_x=True, fix_y=(y < tol))

        # Apply load
        if ps_node < len(nodes):
            solver.add_load(int(ps_node), Fx=ps_Fx, Fy=ps_Fy)
        else:
            st.error(f"Node {ps_node} does not exist (max {len(nodes)-1}).")
            st.stop()

        try:
            U_ps, stresses_ps, vm_ps = solver.solve()

            with col_right:
                st.subheader("📈 Results")
                st.metric("Max Von Mises Stress", f"{vm_ps.max()/1e6:.3f} MPa")
                if mat.get("sigma_y"):
                    sf = mat["sigma_y"] / vm_ps.max() if vm_ps.max() > 0 else float("inf")
                    st.metric("Safety Factor (yield)", f"{sf:.2f}")
                st.metric("Max |Displacement|", f"{np.abs(U_ps).max()*1e3:.5f} mm")

            with col_left:
                st.subheader("🎨 Von Mises Stress Contour")
                fig_vm = plot_stress_contour(nodes, elements, vm_ps, "von_mises")
                st.pyplot(fig_vm)
                plt.close(fig_vm)

            with col_right:
                stress_view = st.selectbox("Stress Component", ["sx", "sy", "txy"])
                fig_s = plot_stress_contour(nodes, elements, stresses_ps, stress_view)
                st.pyplot(fig_s)
                plt.close(fig_s)

        except (RuntimeError, ValueError) as exc:
            st.error(f"Solver error: {exc}")
