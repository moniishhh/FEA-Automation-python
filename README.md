# 🔧 PyFEA — Finite Element Analysis Automation with Python

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

A complete Python-based Finite Element Analysis tool that automates structural analysis
(trusses, beams, 2D plane stress) with an interactive **Streamlit** web app.

---

## 🏗 Problem Statement

Commercial FEA packages (ANSYS, ABAQUS) are expensive and require steep learning curves.
PyFEA provides an open-source, script-friendly alternative for quick structural checks using
well-established numerical methods — entirely in Python.

---

## ✨ Features

| Category | Details |
|---|---|
| **Solvers** | 2D Truss (Direct Stiffness), Euler-Bernoulli Beam/Frame, 2D Plane Stress (CST) |
| **Materials** | Structural Steel, Aluminum 6061, Copper, Titanium Ti-6Al-4V, Cast Iron, Custom |
| **Sections** | Rectangular, Circular, I-Beam, Hollow Circular, Custom |
| **Templates** | Warren Truss, Pratt Truss, Simply Supported / Cantilever / Fixed-Fixed Beam, Rectangular Plate, Plate with Hole |
| **Visualisation** | Deformed shape, stress colouring, deflection curve, BMD/SFD, stress contours |

---

## 🖥 Screenshots / Demo

> Run the Streamlit app (see [Installation](#installation)) and open `http://localhost:8501`.

---

## 📐 How It Works

All solvers implement the **Direct Stiffness Method**:

```
K · U = F
```

1. Build element stiffness matrices (local → global coordinate transform).
2. Assemble the global stiffness matrix **K**.
3. Apply boundary conditions (partition free/fixed DOFs).
4. Solve the reduced linear system with `numpy.linalg.solve`.
5. Back-calculate reactions and element stresses/forces.

---

## 🚀 Installation

```bash
# Clone and install dependencies
pip install -r requirements.txt

# Launch the Streamlit app
streamlit run app/streamlit_app.py
```

---

## 💡 Usage

```python
from src.truss_solver import TrussSolver

s = TrussSolver()
s.add_node(0, 0.0, 0.0)
s.add_node(1, 1.0, 0.0)
s.add_element(0, 1, E=210e9, A=1e-3)
s.add_boundary_condition(0, fix_x=True, fix_y=True)
s.add_boundary_condition(1, fix_y=True)
s.add_load(1, Fx=10_000)
U, R, stresses = s.solve()
print(f"Tip displacement: {U[2]*1e3:.4f} mm")
```

```python
from src.mesh_generator import cantilever_beam

solver = cantilever_beam(length=2.0, n_elements=10, E=210e9, I=1e-4, A=0.01)
solver.add_load(10, Fy=-5000)
U, R, _ = solver.solve()
```

---

## 📁 Project Structure

```
fea-automation-python/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── truss_solver.py
│   ├── beam_solver.py
│   ├── plane_stress.py
│   ├── materials.py
│   ├── sections.py
│   ├── mesh_generator.py
│   └── visualization.py
├── app/
│   └── streamlit_app.py
├── examples/
│   ├── bridge_truss.py
│   ├── cantilever_beam.py
│   └── plate_with_hole.py
├── tests/
│   ├── test_truss.py
│   └── test_beam.py
└── results/
```

---

## ✅ Validation

| Test Case | FEA Result | Analytical | Error |
|---|---|---|---|
| Single bar δ = PL/AE | matches | exact | < 0.001% |
| Cantilever δ = PL³/3EI | matches | exact | 0.000% |
| Simply supported δ = PL³/48EI | matches | exact | < 1% |

Run validation tests:

```bash
pytest tests/ -v
```

---

## 🔮 Future Scope

- 3D truss & frame elements
- Dynamic / modal analysis
- Thermal stress coupling
- Topology optimisation
- Export to VTK / ParaView

---

## 🛠 Tech Stack

`numpy` · `scipy` · `matplotlib` · `seaborn` · `streamlit` · `pytest`

---

## 📄 License

MIT — free to use, modify and distribute.
