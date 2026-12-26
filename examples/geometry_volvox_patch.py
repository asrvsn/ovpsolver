"""Twenty real Volvox cell inclusions inside their Voronoi patch boundary.

The cell centres, radii, and surrounding Voronoi tessellation are extracted from
Panel C of ``volvox_panels_intro.pdf``. Fifteen are the cells whose Voronoi
polygons intersect the schematic viewport of the PIPS figure, i.e. the minimal
disk set reproducing every interstitial wall visible inside that viewport. The
other five are the adjacent cells that fill the concave bays those fifteen leave
along the top, left, bottom-left, and right edges, which keeps every point of
:data:`SCHEMATIC_VIEWPORT` at least ``0.42`` away from ``Sigma``.

The outer boundary ``Sigma`` is the 31-vertex outer perimeter of the union of the
20 Voronoi polygons, which approximates the convex hull of the patch.

The fifteen viewport cells set the coordinates. The area centroid of the union of
their polygons is translated to the origin ``(0, 0)``, then everything is
rescaled uniformly about it so the mean nearest-neighbour surface-to-surface gap
across the 31 Panel C Delaunay edges connecting them (``57.4207 pt``) matches the
mean surface-to-surface gap of ``geometry_disks_triplet.py`` at ``rng_seed = 0``,
``domain_eps = 0.03`` (``1.152947 - 0.4 = 0.752947``).
"""

import math

import ufl
from ufl.core.expr import Expr

from ovpsolver.diffuse_domain import sphere
from ovpsolver.mesh import OuterDomain, polygon

#: Target mean nearest-neighbour surface-to-surface gap matched to
#: ``geometry_disks_triplet.py`` (``rng_seed = 0``, ``domain_eps = 0.03``:
#: centre-to-centre mean ``1.152947`` minus ``2 * RADIUS = 0.4``).
TARGET_SURFACE_GAP = 0.7529469730

#: Uniform scale factor ``TARGET_SURFACE_GAP / 57.42068860 pt`` applied about
#: the area centroid ``(1181.223724, -613.662605)`` of the 15 viewport cells'
#: polygons in Panel C math coordinates.
SCALE_FACTOR = 0.0131128168

#: Minimum clearance kept from ``Sigma``, and twice that between inclusion
#: surfaces, in interface widths ``2 eps`` (same resolution criterion as
#: ``geometry_disks_triplet.py``). Because this patch is fixed rather than
#: resampled per ``eps``, ``signed_distance_functions`` refuses specs whose
#: smearing exceeds what the narrowest gap can resolve (``eps > 0.0547``, set
#: by the closest pair of disks; ``Sigma`` alone would allow ``0.0581``).
GAP_IN_INTERFACE_WIDTHS = 2.0

#: Schematic viewport ``(xmin, xmax, ymin, ymax)`` in these centred, rescaled
#: coordinates, for cropping simulation frames to the schematic patch window.
SCHEMATIC_VIEWPORT = (-2.22197254, 2.18393392, -1.46492436, 2.07553619)

#: Counter-clockwise vertices of ``Sigma``, the outer boundary of the union of
#: the 20 Panel C Voronoi polygons from ``volvox_panels_intro.pdf``.
OUTER_BOUNDARY_VERTICES: tuple[tuple[float, float], ...] = (
    (+0.15705648, -2.82930222),
    (+0.71270729, -2.33993340),
    (+1.72597492, -2.74913268),
    (+2.39759540, -1.91215576),
    (+2.77237033, -1.87867182),
    (+3.18445725, -1.27423451),
    (+2.92192880, -0.31520372),
    (+3.26471243, +0.00551686),
    (+3.17099548, +1.01092352),
    (+3.62261613, +1.34193811),
    (+3.49656854, +2.36649977),
    (+2.46491384, +2.38813664),
    (+2.22466373, +2.64993758),
    (+1.36930214, +2.57628723),
    (+0.93308329, +3.51333061),
    (-0.08019395, +3.23943209),
    (-0.56504483, +3.66770314),
    (-1.62787609, +2.91239720),
    (-2.18439927, +3.22880073),
    (-3.04773227, +2.82125617),
    (-3.09241221, +1.89993432),
    (-3.89350736, +1.53122719),
    (-3.82053690, +0.38352118),
    (-3.09015925, +0.08326456),
    (-3.06734548, -0.95859211),
    (-3.82807053, -1.40450472),
    (-3.55986524, -2.59823284),
    (-2.85279277, -2.77348071),
    (-2.28761788, -2.39588777),
    (-1.26049952, -2.78854476),
    (-0.83876528, -2.51771595),
)

#: Cell disks as ``(cx, cy, radius)``: the 15 viewport cells first, followed by
#: the 5 buffer cells filling the concave bays.
DISKS: tuple[tuple[float, float, float], ...] = (
    (+0.05965760, +0.31841873, 0.36176812),  # central
    (-0.88115861, -0.58310899, 0.36569890),  # interior
    (+0.70092236, +1.48507706, 0.37314163),  # interior
    (+0.69116356, -0.87881725, 0.35993956),  # interior
    (+1.47405275, +0.18698154, 0.36358766),  # interior
    (-0.64713193, +1.57680642, 0.37373064),  # interior
    (-1.68781838, +0.82478840, 0.35625400),  # interior
    (-0.10133963, -1.96729133, 0.36207214),  # exterior wall-defining
    (+1.80168985, +1.91832481, 0.36358770),  # interior
    (-2.34909712, -0.46209949, 0.36719956),  # boundary-clipped
    (+2.62090160, +0.48076529, 0.34939632),  # exterior wall-defining
    (+1.49815298, -1.91026972, 0.37431878),  # exterior wall-defining
    (-1.51068832, -1.88900031, 0.38759850),  # exterior wall-defining
    (+2.43556756, -1.01351435, 0.35625403),  # boundary-clipped
    (-2.29540847, +2.33500391, 0.37196082),  # boundary-clipped
    (-0.75639027, +2.77277156, 0.37402484),  # top-left buffer
    (+0.61481288, +2.80127703, 0.35002534),  # top-right buffer
    (+2.96334956, +1.74614689, 0.37255175),  # right buffer
    (-3.19345557, +0.99755328, 0.36929017),  # left buffer
    (-3.02316425, -1.83062064, 0.37782807),  # bottom-left buffer
)


def outer_domain(rng_seed: int) -> OuterDomain:
    """The buffered polygonal Voronoi patch the mixture occupies, bounded by Sigma."""

    return polygon(OUTER_BOUNDARY_VERTICES)


def signed_distance_functions(
    rng_seed: int, x: ufl.SpatialCoordinate, eps: float
) -> list[Expr]:
    """One exact signed distance per Volvox cell disk, negative inside it.

    Refuses ``eps`` too large to leave :data:`GAP_IN_INTERFACE_WIDTHS` interface
    widths ``2 eps`` between every inclusion and ``Sigma`` (and twice that
    between any pair of inclusion surfaces).
    """

    boundary_clearance = _min_boundary_clearance()
    required_boundary = GAP_IN_INTERFACE_WIDTHS * 2.0 * eps
    if boundary_clearance < required_boundary:
        raise ValueError(
            f"domain_eps={eps} requires {required_boundary:.4f} clearance from "
            f"Sigma ({GAP_IN_INTERFACE_WIDTHS} interface widths), but the "
            f"tightest disk clears Sigma by only {boundary_clearance:.4f}"
        )

    pair_clearance = _min_pair_clearance()
    required_pair = 2.0 * required_boundary
    if pair_clearance < required_pair:
        raise ValueError(
            f"domain_eps={eps} requires {required_pair:.4f} surface-to-surface "
            f"clearance between disks, but the closest pair clears by only "
            f"{pair_clearance:.4f}"
        )

    return [sphere((cx, cy), radius)(x) for cx, cy, radius in DISKS]


def _min_boundary_clearance() -> float:
    """Smallest distance from any inclusion surface to an edge of ``Sigma``."""

    n = len(OUTER_BOUNDARY_VERTICES)
    best = math.inf
    for cx, cy, radius in DISKS:
        for i in range(n):
            ax, ay = OUTER_BOUNDARY_VERTICES[i]
            bx, by = OUTER_BOUNDARY_VERTICES[(i + 1) % n]
            abx, aby = bx - ax, by - ay
            t = max(
                0.0,
                min(1.0, ((cx - ax) * abx + (cy - ay) * aby) / (abx * abx + aby * aby)),
            )
            dist = math.hypot(cx - (ax + t * abx), cy - (ay + t * aby))
            best = min(best, dist - radius)
    return best


def _min_pair_clearance() -> float:
    """Smallest surface-to-surface distance between any two inclusions."""

    best = math.inf
    for i, (xi, yi, ri) in enumerate(DISKS):
        for xj, yj, rj in DISKS[i + 1 :]:
            best = min(best, math.hypot(xi - xj, yi - yj) - ri - rj)
    return best
