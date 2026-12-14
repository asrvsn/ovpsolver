"""Fifteen real Volvox cell inclusions inside their Voronoi patch boundary.

The cell centres, radii, and surrounding Voronoi tessellation are extracted from
Panel C of ``volvox_panels_intro.pdf`` (the 15 cells whose Voronoi polygons
intersect the schematic viewport of the PIPS figure, i.e. the minimal disk set
reproducing every interstitial wall visible inside that viewport).

The outer boundary ``Sigma`` is the 29-vertex outer perimeter of the union of
those 15 Voronoi polygons from the full 122-cell Panel C tessellation. All
coordinates are translated so the polygon's area centroid (shoelace centre of
mass) sits at the origin ``(0, 0)``, then rescaled uniformly about the origin so
the mean nearest-neighbour surface-to-surface gap across the 31 Panel C Delaunay
edges connecting these 15 cells (``57.4207 pt``) matches the mean surface-to-
surface gap of ``geometry_disks_triplet.py`` at ``rng_seed = 0``,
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
#: the polygon's area centroid ``(1181.223724, -613.662605)`` in Panel C math
#: coordinates.
SCALE_FACTOR = 0.0131128168

#: Minimum clearance kept from ``Sigma``, and twice that between inclusion
#: surfaces, in interface widths ``2 eps`` (same resolution criterion as
#: ``geometry_disks_triplet.py``). Because this patch is fixed rather than
#: resampled per ``eps``, ``signed_distance_functions`` refuses specs whose
#: smearing exceeds what the narrowest gap can resolve (``eps > 0.0558``, set
#: by the closest pair of disks; ``Sigma`` alone would allow ``0.0559``).
GAP_IN_INTERFACE_WIDTHS = 2.0

#: Schematic viewport ``(xmin, xmax, ymin, ymax)`` in these centred, rescaled
#: coordinates, for cropping simulation frames to the schematic patch window.
SCHEMATIC_VIEWPORT = (-2.22197254, 2.18393392, -1.46492436, 2.07553619)

#: Counter-clockwise vertices of ``Sigma``, the outer boundary of the union of
#: the 15 Panel C Voronoi polygons, centred at its shoelace centre of mass.
OUTER_BOUNDARY_VERTICES: tuple[tuple[float, float], ...] = (
    (+0.15706011, -2.82929875),
    (+0.71270758, -2.33993017),
    (+1.72597716, -2.74913027),
    (+2.39759456, -1.91215597),
    (+2.77236961, -1.87867207),
    (+3.18445616, -1.27423430),
    (+2.92192938, -0.31520411),
    (+3.26471257, +0.00551704),
    (+3.17099510, +1.01092331),
    (+2.29588912, +1.24775168),
    (+2.46491380, +2.38813696),
    (+2.22466285, +2.64993756),
    (+1.36930153, +2.57628686),
    (+1.06701158, +2.16994439),
    (+0.06592002, +2.10445018),
    (-0.05928133, +2.23348324),
    (-1.39992393, +2.11100778),
    (-1.62787594, +2.91239706),
    (-2.18439930, +3.22880090),
    (-3.04772839, +2.82125814),
    (-3.09240882, +1.89993174),
    (-2.38192222, +1.42286708),
    (-2.49621143, +0.42684241),
    (-3.09015480, +0.08326679),
    (-3.06734030, -0.95859471),
    (-2.24772296, -1.36229845),
    (-2.28761801, -2.39588265),
    (-1.26050500, -2.78854102),
    (-0.83876480, -2.51770673),
)

#: Cell disks as ``(cx, cy, radius)``, ordered by distance from the central cell.
DISKS: tuple[tuple[float, float, float], ...] = (
    (+0.05965759, +0.31841873, 0.36176812),  # central
    (-0.88115862, -0.58310899, 0.36569890),  # interior
    (+0.70092236, +1.48507706, 0.37314163),  # interior
    (+0.69116355, -0.87881726, 0.35993956),  # interior
    (+1.47405275, +0.18698154, 0.36358766),  # interior
    (-0.64713194, +1.57680642, 0.37373065),  # interior
    (-1.68781839, +0.82478840, 0.35625400),  # interior
    (-0.10133964, -1.96729133, 0.36207214),  # exterior wall-defining
    (+1.80168985, +1.91832481, 0.36358770),  # interior
    (-2.34909713, -0.46209949, 0.36719956),  # boundary-clipped
    (+2.62090160, +0.48076529, 0.34939632),  # exterior wall-defining
    (+1.49815298, -1.91026972, 0.37431878),  # exterior wall-defining
    (-1.51068833, -1.88900032, 0.38759850),  # exterior wall-defining
    (+2.43556756, -1.01351436, 0.35625403),  # boundary-clipped
    (-2.29540849, +2.33500392, 0.37196082),  # boundary-clipped
)


def outer_domain(rng_seed: int) -> OuterDomain:
    """The polygonal Voronoi patch the mixture occupies, whose boundary is Sigma."""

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
