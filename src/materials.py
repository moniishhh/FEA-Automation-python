"""Material library for FEA solvers."""

MATERIAL_LIBRARY = {
    "Structural Steel":   {"E": 210e9, "nu": 0.30, "rho": 7850, "sigma_y": 250e6},
    "Aluminum 6061":      {"E": 69e9,  "nu": 0.33, "rho": 2700, "sigma_y": 276e6},
    "Copper":             {"E": 120e9, "nu": 0.34, "rho": 8960, "sigma_y": 210e6},
    "Titanium Ti-6Al-4V": {"E": 114e9, "nu": 0.34, "rho": 4430, "sigma_y": 880e6},
    "Cast Iron":          {"E": 170e9, "nu": 0.26, "rho": 7200, "sigma_y": 200e6},
}


def get_material(name, E=None, nu=None):
    """Return material property dict for *name*.

    Parameters
    ----------
    name : str
        Key in :data:`MATERIAL_LIBRARY` or ``"Custom"``.
    E : float, optional
        Young's modulus [Pa] — required when *name* is ``"Custom"``.
    nu : float, optional
        Poisson's ratio — required when *name* is ``"Custom"``.

    Returns
    -------
    dict
        ``{"E": float, "nu": float, "rho": float | None, "sigma_y": float | None}``
    """
    if name == "Custom":
        if E is None or nu is None:
            raise ValueError("E and nu must be provided for Custom material.")
        return {"E": float(E), "nu": float(nu), "rho": None, "sigma_y": None}
    if name not in MATERIAL_LIBRARY:
        raise KeyError(f"Material '{name}' not found. Available: {list(MATERIAL_LIBRARY)}")
    return dict(MATERIAL_LIBRARY[name])
