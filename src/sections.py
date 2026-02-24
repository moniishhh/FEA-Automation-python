"""Cross-section property calculator."""

import math


def get_section_properties(section_type, **kwargs):
    """Calculate cross-section area *A* and second moment of area *I*.

    Parameters
    ----------
    section_type : str
        One of ``"Rectangular"``, ``"Circular"``, ``"I-Beam"``,
        ``"Hollow Circular"``, ``"Custom"``.
    **kwargs
        Section-specific dimensions (see below).

    Rectangular
        ``b`` (width), ``h`` (height)
    Circular
        ``d`` (diameter)
    I-Beam
        ``flange_width``, ``flange_thickness``, ``web_height``, ``web_thickness``
    Hollow Circular
        ``D`` (outer diameter), ``d`` (inner diameter)
    Custom
        ``A`` (area), ``I`` (second moment of area)

    Returns
    -------
    dict
        ``{"A": float, "I": float}``
    """
    if section_type == "Rectangular":
        b = float(kwargs["b"])
        h = float(kwargs["h"])
        A = b * h
        I = b * h**3 / 12
    elif section_type == "Circular":
        d = float(kwargs["d"])
        r = d / 2
        A = math.pi * r**2
        I = math.pi * d**4 / 64
    elif section_type == "I-Beam":
        bf = float(kwargs["flange_width"])
        tf = float(kwargs["flange_thickness"])
        hw = float(kwargs["web_height"])
        tw = float(kwargs["web_thickness"])
        A = 2 * bf * tf + hw * tw
        # Full height including flanges
        H = hw + 2 * tf
        I_outer = bf * H**3 / 12
        I_web_void = (bf - tw) * hw**3 / 12
        I = I_outer - I_web_void
    elif section_type == "Hollow Circular":
        D = float(kwargs["D"])
        d = float(kwargs["d"])
        A = math.pi * (D**2 - d**2) / 4
        I = math.pi * (D**4 - d**4) / 64
    elif section_type == "Custom":
        A = float(kwargs["A"])
        I = float(kwargs["I"])
    else:
        raise ValueError(
            f"Unknown section type '{section_type}'. "
            "Choose from: Rectangular, Circular, I-Beam, Hollow Circular, Custom."
        )
    return {"A": A, "I": I}
