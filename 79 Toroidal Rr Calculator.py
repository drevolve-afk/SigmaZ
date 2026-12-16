import math


def calculate_torus_properties(d_in: float, d_out: float):
    """Calculates toroidal geometric parameters and physical metrics from outer and inner diameters.

    :param d_in: Innermost diameter
    :param d_out: Outermost diameter
    :return: Dictionary containing key geometric and volume parameters
    """
    if d_in <= 0 or d_out <= d_in:
        raise ValueError("Outermost diameter must be strictly greater than innermost diameter.")

    # Convert diameters to radii
    r_in = d_in / 2.0
    r_out = d_out / 2.0

    # Primary Radii
    R = (r_out + r_in) / 2.0  # Major Radius
    r = (r_out - r_in) / 2.0  # Minor Radius

    # Geometric Derived Quantities
    aspect_ratio = R / r  # Aspect Ratio A
    focal_radius_a = math.sqrt(R**2 - r**2)  # Focal parameter 'a'
    eta_0 = math.acosh(aspect_ratio)  # Surface Toroidal Boundary Coordinate

    # Surface Area and Volume (Pappus's Centroid Theorems)
    cross_sectional_area = math.pi * (r**2)
    surface_area = 4.0 * (math.pi**2) * R * r
    volume = 2.0 * (math.pi**2) * R * (r**2)

    return {
        "Major Radius (R)": R,
        "Minor Radius (r)": r,
        "Focal Radius (a)": focal_radius_a,
        "Aspect Ratio (A=R/r)": aspect_ratio,
        "Surface Boundary (eta_0)": eta_0,
        "Cross-Sectional Area": cross_sectional_area,
        "Surface Area": surface_area,
        "Volume": volume,
    }


# Example Calculation for standard geometry (d_in = 2.0, d_out = 10.0)
if __name__ == "__main__":
    d_in = 2.0
    d_out = 10.0
    results = calculate_torus_properties(d_in, d_out)

    print("=== Toroidal Geometry & Volume Metrics ===")
    for key, value in results.items():
        print(f"{key:25s}: {value:10.5f}")