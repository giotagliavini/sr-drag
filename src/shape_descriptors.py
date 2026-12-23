#!/usr/bin/env python3
"""
Compute the 3D shape descriptors (Table S2) of STL meshes, one JSON each.

HP_004.stl gives HP_004.json. The projected area ("shadow") is the
shapely union of all face triangles projected onto the viewing plane,
exact for concave and branched shapes, where the convex hull of the
projected vertices would overestimate it.

Conventions:
- d_eq = (6V/pi)^(1/3), the volume-equivalent diameter.
- A plate falls stably with its maximum-moment axis vertical, so the
  projection along that eigenvector is the frontal area in steady fall
  (A_p_max); the minimum-moment eigenvector gives A_p_min.
- I* = I_a/(rho_s d_eq^5) (Stout). trimesh returns inertia for density
  1, so rho_s cancels and I* = eig_min(I_trimesh)/d_eq^5, a purely
  geometric quantity.
- Ga (Stout, Tinklenberg) = Ug D_max/nu, Ug = sqrt(2|rho_s/rho_f - 1| g
  h_eff), h_eff = V/A_p.
- aspect_ratio (thickness/diameter) and area_ratio (projected over
  circumscribing-circle area) are different quantities.

    python src/shape_descriptors.py STL_DIR OUTPUT_DIR [--rho_s] [--scale]
"""

import json
import os

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from shapely.geometry import Polygon
from shapely.ops import unary_union

G = 9.81  # gravitational acceleration [m/s^2]


def projected_shadow(mesh, direction):
    """Project the mesh along `direction` and return (area, perimeter).

    The mesh vertices are expressed in an orthonormal basis whose third
    axis is `direction`; each face becomes a 2D triangle in the first two
    basis vectors, and the union of all triangles is the exact silhouette.

    Area is in the mesh units squared; the perimeter counts outer and
    inner boundaries.
    """
    d = np.asarray(direction, dtype=float)
    d /= np.linalg.norm(d)

    # orthonormal basis (u, v, d); the helper must not be parallel to d
    helper = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(helper, d)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)

    verts_2d = mesh.vertices @ np.column_stack([u, v])  # (n_verts, 2)

    polygons = []
    for face in mesh.faces:
        tri = Polygon(verts_2d[face])
        if tri.is_valid and tri.area > 0:
            polygons.append(tri)
    if not polygons:
        return 0.0, 0.0

    shadow = unary_union(polygons)
    return shadow.area, shadow.length


def load_and_repair(stl_path, scale=0.001, save_repaired_to=None):
    """Load an STL, repair to a single watertight solid.

    TRAIL meshes are often unions of overlapping closed primitives
    (rosette columns crossing at the center, aggregate crystals). Two
    problems follow: (a) shared/intersecting faces make the combined
    mesh non-manifold → not watertight; (b) even when watertight,
    volume double-counts the overlap and surface area includes buried
    internal faces. A boolean union of the bodies fixes both, giving
    the true solid volume and the wetted (exterior) surface.

    Steps: split into bodies → pymeshfix any non-watertight body →
    boolean union (manifold3d) → verify. Falls back to the merged
    original (with a warning) if the union fails.
    """
    mesh = trimesh.load(stl_path)          # process=True merges vertices
    if scale != 1.0:
        mesh.apply_scale(scale)

    if mesh.is_watertight and mesh.body_count == 1:
        return mesh

    bodies = mesh.split(only_watertight=False)
    if len(bodies) == 0:
        bodies = [mesh]
    # Drop degenerate sliver "bodies" (back-to-back triangle debris): a
    # closed solid needs >= 4 faces and nonzero volume.
    bodies = [b for b in bodies
              if len(b.faces) >= 4 and abs(b.volume) > 0.0]
    fixed = []
    for b in bodies:
        if not b.is_watertight:
            trimesh.repair.fix_normals(b)
            trimesh.repair.fill_holes(b)
        if not b.is_watertight:
            import pymeshfix
            mf = pymeshfix.MeshFix(b.vertices, b.faces)
            mf.repair()
            b = trimesh.Trimesh(mf.points, mf.faces)
        # manifold3d unions only strict volumes: consistent outward winding
        if not b.is_volume:
            trimesh.repair.fix_normals(b)
        if b.volume < 0:
            b.invert()
        fixed.append(b)

    union_ok = True
    try:
        if len(fixed) > 1:
            merged = trimesh.boolean.union(fixed, engine='manifold')
        else:
            merged = fixed[0]
    except Exception as exc:
        print(f"  WARNING: boolean union failed for "
              f"{os.path.basename(stl_path)} ({exc}); using raw mesh.")
        merged = mesh
        union_ok = False

    if not merged.is_watertight:
        print(f"  WARNING: {os.path.basename(stl_path)} still not "
              f"watertight after repair — volume/inertia may be off.")
    elif save_repaired_to:
        out = trimesh.Trimesh(merged.vertices / scale, merged.faces)
        out.export(save_repaired_to)
    # repair quality, kept in the metadata so compute_all_descriptors
    # can store it per geometry
    merged.metadata['repair_ok'] = union_ok
    merged.metadata['watertight'] = bool(merged.is_watertight)
    return merged


def compute_all_descriptors(stl_path, rho_s=1174.0, scale=0.001,
                            save_repaired_to=None):
    """Compute all shape descriptors from an STL file.

    rho_s: particle density in kg/m^3 (1174 for the 3D-printed analogs).
    scale: vertex scale factor; TRAIL STLs are in mm, so the default
    0.001 gives metres.

    Returns a dict of descriptors, lengths in m and areas in m^2.
    """
    mesh = load_and_repair(stl_path, scale, save_repaired_to)

    volume = abs(mesh.volume)
    surface_area = mesh.area
    d_eq = (6.0 * volume / np.pi) ** (1.0 / 3.0)

    # D_max: exact max pairwise distance over convex-hull vertices
    hull = ConvexHull(mesh.vertices)
    D_max = float(np.max(pdist(mesh.vertices[hull.vertices])))

    # oriented bounding box: S <= I_dim <= L
    S, I_dim, L = np.sort(mesh.bounding_box_oriented.primitive.extents)

    # trimesh assumes density = 1; rho_s cancels in every ratio below
    eigvals, eigvecs = np.linalg.eigh(mesh.moment_inertia)
    I_a, I_b, I_c = eigvals  # ascending
    I_star = I_a / d_eq ** 5  # = (rho_s*I_a) / (rho_s*d_eq^5), Stout
    I_ratio_ab = I_a / I_b
    I_ratio_ac = I_a / I_c

    # falling along the eigenvector of the largest moment shows the
    # largest shadow
    A_p_max, perim_max = projected_shadow(mesh, eigvecs[:, 2])
    A_p_min, _ = projected_shadow(mesh, eigvecs[:, 0])
    A_p_mean = 0.5 * (A_p_min + A_p_max)

    # Two area_ratio variants: the mean-attitude one (A_p_mean) and the
    # frontal one (A_p_max), which matches the "Area ratio" column of
    # the TRAIL measurements. The merge step picks per row: steady ->
    # frontal, unsteady -> mean.
    area_ratio = A_p_mean / (np.pi / 4.0 * D_max ** 2)
    epsilon = 1.0 - area_ratio
    area_ratio_frontal = A_p_max / (np.pi / 4.0 * D_max ** 2)
    epsilon_frontal = 1.0 - area_ratio_frontal
    CSF = S / np.sqrt(L * I_dim)
    sphericity = (np.pi * d_eq ** 2) / surface_area
    crosswise_sph = (np.pi / 4.0 * d_eq ** 2) / A_p_mean
    flatness = S / I_dim
    elongation = I_dim / L
    convex_hull_ratio = volume / mesh.convex_hull.volume
    compactness = d_eq / D_max
    d_n = np.sqrt(4.0 * A_p_mean / np.pi)
    # Circularity: silhouette perimeter vs. perimeter of the circle with
    # the same area as the max projection (chi >= 1; ragged edges raise it)
    d_n_max = np.sqrt(4.0 * A_p_max / np.pi)
    circularity = perim_max / (np.pi * d_n_max)

    return {
        "scale_applied": float(scale),
        "repair_ok": bool(mesh.metadata.get('repair_ok', True)),
        "watertight": bool(mesh.metadata.get('watertight', True)),
        "Volume": float(volume),
        "Surface_area": float(surface_area),
        "D_max": float(D_max),
        "d_eq": float(d_eq),
        "A_p_min": float(A_p_min),
        "A_p_max": float(A_p_max),
        "A_p_mean": float(A_p_mean),
        "S": float(S),
        "I_dim": float(I_dim),
        "L": float(L),
        "epsilon": float(epsilon),
        "area_ratio": float(area_ratio),
        "epsilon_frontal": float(epsilon_frontal),
        "area_ratio_frontal": float(area_ratio_frontal),
        "CSF": float(CSF),
        "sphericity": float(sphericity),
        "crosswise_sph": float(crosswise_sph),
        "flatness": float(flatness),
        "elongation": float(elongation),
        "convex_hull_ratio": float(convex_hull_ratio),
        "compactness": float(compactness),
        "I_star": float(I_star),
        "I_ratio_ab": float(I_ratio_ab),
        "I_ratio_ac": float(I_ratio_ac),
        "d_n": float(d_n),
        "circularity": float(circularity),
    }


def compute_galileo(volume, projected_area, D_max, rho_s, rho_f, nu):
    """Galileo number Ga = Ug D_max/nu (Stout, Tinklenberg).

    Ug = sqrt(2|rho_s/rho_f - 1| g h_eff) is the speed a particle of
    effective thickness h_eff = V/A_p reaches by converting potential
    into kinetic energy, so Ga plays the role of Re without the fall
    speed.

    volume in m^3 and projected_area (A_p_mean) in m^2, from the STL;
    D_max in m, the measured value rather than the mesh one; densities
    in kg/m^3; nu in m^2/s.
    """
    rho_tilde = rho_s / rho_f
    h_eff = volume / projected_area
    Ug = np.sqrt(2.0 * np.abs(rho_tilde - 1.0) * G * h_eff)
    return Ug * D_max / nu


def process_all_stls(stl_dir, output_dir, rho_s=1174.0, scale=0.001):
    """Write one JSON per *.stl found under stl_dir (recursively, so the
    category subfolders are included) to output_dir, with the parent
    folder name as "category". Repaired meshes go to a sibling
    stl_repaired/ folder.
    """
    os.makedirs(output_dir, exist_ok=True)
    repaired_dir = os.path.join(os.path.dirname(output_dir.rstrip('/')),
                                'stl_repaired')
    os.makedirs(repaired_dir, exist_ok=True)
    n = 0
    for root, _dirs, files in os.walk(stl_dir):
        for stl_file in sorted(files):
            if not stl_file.lower().endswith(".stl"):
                continue
            name = stl_file[:-4]
            path = os.path.join(root, stl_file)
            try:
                descriptors = compute_all_descriptors(
                    path, rho_s, scale,
                    save_repaired_to=os.path.join(repaired_dir, stl_file))
            except Exception as exc:
                print(f"  {name}: FAILED ({exc})")
                continue
            descriptors["category"] = os.path.basename(root)
            with open(os.path.join(output_dir, name + ".json"), "w") as f:
                json.dump(descriptors, f, indent=4)
            n += 1
            print(f"  {name}: done")
    print(f"Processed {n} STL files → {output_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("stl_dir", help="Directory with STL files (recursed)")
    parser.add_argument("output_dir", help="Directory for JSON output")
    parser.add_argument("--rho_s", type=float, default=1174.0)
    parser.add_argument("--scale", type=float, default=0.001,
                        help="STL unit scale (default 0.001 = mm→m)")
    args = parser.parse_args()
    process_all_stls(args.stl_dir, args.output_dir, args.rho_s, args.scale)
