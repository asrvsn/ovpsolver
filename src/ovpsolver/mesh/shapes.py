"""The outer domain a geometry file declares, and how gmsh builds it.

The inclusions are signed distances, because an arbitrary shape has no other
description and the diffuse-domain method needs none (see
:mod:`ovpsolver.diffuse_domain.sdf`). The *outer* boundary is the opposite case:
it is a real boundary with real conditions on it, ``Sigma``, and the mesh has
to end exactly there, which an implicit function cannot give without marching
it first. So it is one of a closed set of shapes, each an :class:`OuterDomain`
that adds itself to a live gmsh model::

    from ovpsolver.mesh import OuterDomain, disk

    def outer_domain(rng_seed: int) -> OuterDomain:
        return disk(radius=1.0)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from itertools import combinations
from dataclasses import dataclass, field
from types import ModuleType

#: The physical groups a built shape registers, which are what the mesh is read
#: out of gmsh by. The second is ``Sigma``: the curves bounding the domain, not
#: the domain itself.
DOMAIN_TAG = 1
OUTER_BOUNDARY_TAG = 2


class OuterDomain(ABC):
    """A shape gmsh can mesh, whose boundary is ``Sigma``.

    What a geometry file's ``outer_domain()`` returns. Subclass to add a shape;
    the constructors below build the ones this package ships.
    """

    #: Geometric dimension of the shape, which gmsh meshes to and dolfinx reads
    #: back as ``gdim``. Every shape here is planar.
    dimension: int = 2

    @abstractmethod
    def build(self, gmsh: ModuleType) -> int:
        """Add this shape to gmsh's current model, under the physical groups.

        Returns the tag of the domain entity added -- the region gmsh will mesh,
        whose boundary carries :data:`OUTER_BOUNDARY_TAG`.
        """


def _tag_groups(gmsh: ModuleType, domain: int) -> int:
    """Register a built domain entity and its boundary as physical groups."""

    gmsh.model.occ.synchronize()
    curves = [edge for _, edge in gmsh.model.getBoundary([(2, domain)])]
    gmsh.model.addPhysicalGroup(2, [domain], DOMAIN_TAG, name="domain")
    gmsh.model.addPhysicalGroup(
        1, [abs(curve) for curve in curves], OUTER_BOUNDARY_TAG, name="outer_boundary"
    )
    return domain


@dataclass(frozen=True)
class Disk(OuterDomain):
    """A disk of the given radius about its centre."""

    radius: float
    center: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if float(self.radius) <= 0.0:
            raise ValueError(f"a disk's radius must be positive, not {self.radius}")

    def build(self, gmsh: ModuleType) -> int:
        x, y = self.center
        return _tag_groups(
            gmsh, gmsh.model.occ.addDisk(x, y, 0.0, self.radius, self.radius)
        )


@dataclass(frozen=True)
class Rectangle(OuterDomain):
    """An axis-aligned rectangle, given by its extents about its centre."""

    width: float
    height: float
    center: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        for name, value in (("width", self.width), ("height", self.height)):
            if float(value) <= 0.0:
                raise ValueError(f"a rectangle's {name} must be positive, not {value}")

    def build(self, gmsh: ModuleType) -> int:
        x, y = self.center
        return _tag_groups(
            gmsh,
            gmsh.model.occ.addRectangle(
                x - 0.5 * self.width, y - 0.5 * self.height, 0.0,
                self.width, self.height,
            ),
        )


@dataclass(frozen=True)
class RoundedRectangle(Rectangle):
    """A rectangle whose corners are arcs of the given radius.

    Each arc is tangent to the two sides it joins, so the extents and the centre
    mean what they do on a :class:`Rectangle`. OpenCASCADE fillets the corners
    itself, as exact arcs, and the outline comes out as eight curves, all of
    which :func:`_tag_groups` registers as ``Sigma``.
    """

    #: Keyword-only so that it can be required after the defaulted ``center``.
    corner_radius: float = field(kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        radius = float(self.corner_radius)
        limit = 0.5 * min(float(self.width), float(self.height))
        if radius <= 0.0:
            raise ValueError(
                f"a rounded rectangle's corner_radius must be positive, not "
                f"{self.corner_radius}; a square-cornered rectangle is a "
                f"Rectangle"
            )
        if radius >= limit:
            raise ValueError(
                f"a rounded rectangle's corner_radius must be less than half "
                f"its shorter side ({limit}), not {self.corner_radius}. At half "
                f"the shorter side the two corners along it meet and the side "
                f"vanishes, and beyond it the arcs would have to overlap"
            )

    def build(self, gmsh: ModuleType) -> int:
        x, y = self.center
        return _tag_groups(
            gmsh,
            gmsh.model.occ.addRectangle(
                x - 0.5 * self.width, y - 0.5 * self.height, 0.0,
                self.width, self.height,
                roundedRadius=self.corner_radius,
            ),
        )


@dataclass(frozen=True)
class Polygon(OuterDomain):
    """A simple polygon, given by its vertices in order around it.

    One straight edge per consecutive pair of vertices, the last closing back to
    the first, so the outline is ``len(vertices)`` curves, all of which
    :func:`_tag_groups` registers as ``Sigma``. Either orientation, and
    non-convex is fine. An outline that is not simple is refused before gmsh
    sees it: a repeated vertex, an edge turning straight back along the one
    before it, or two edges that meet anywhere but at the vertex they share.
    Between them these also rule out zero area.
    """

    vertices: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        n = len(self.vertices)
        if n < 3:
            raise ValueError(f"a polygon needs at least three vertices, not {n}")
        edges = self.edges()
        # Consecutive edges a-b, b-c share b. They meet nowhere else unless c
        # lies back along a-b, which crossing tests cannot see: those count the
        # shared vertex as a meeting, so adjacent edges are left out of them.
        for i, ((a, b), (_, c)) in enumerate(zip(edges, edges[1:] + edges[:1])):
            if a == b:
                raise ValueError(
                    f"a polygon cannot repeat a vertex: {i} and {(i + 1) % n} are "
                    f"both {a}"
                )
            along = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1])
            if orientation(a, b, c) == 0.0 and along < 0.0:
                raise ValueError(
                    f"a polygon cannot turn straight back on itself at vertex "
                    f"{(i + 1) % n} {b}"
                )
        for i, j in combinations(range(n), 2):
            if (j - i) % n in (1, n - 1):
                continue
            if segments_intersect(*edges[i], *edges[j]):
                raise ValueError(
                    f"a polygon cannot cross itself: edges {i} and {j} meet"
                )

    def build(self, gmsh: ModuleType) -> int:
        points = [gmsh.model.occ.addPoint(x, y, 0.0) for x, y in self.vertices]
        lines = [
            gmsh.model.occ.addLine(start, end)
            for start, end in zip(points, points[1:] + points[:1])
        ]
        loop = gmsh.model.occ.addCurveLoop(lines)
        return _tag_groups(gmsh, gmsh.model.occ.addPlaneSurface([loop]))

    def edges(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """Each side as its two end vertices, the last closing back to the first."""

        return list(zip(self.vertices, self.vertices[1:] + self.vertices[:1]))


def orientation(
    p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]
) -> float:
    """Twice the signed area of triangle ``p q r``: positive when it turns left."""

    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    """Whether closed segments ``a b`` and ``c d`` share at least one point.

    They cross if each straddles the other's line. Failing that, they can only
    touch: an end of one lying on the other, which is collinear with it and
    inside its bounding box.
    """

    def within(p, q, r) -> bool:
        return all(min(p[k], q[k]) <= r[k] <= max(p[k], q[k]) for k in (0, 1))

    o1, o2 = orientation(a, b, c), orientation(a, b, d)
    o3, o4 = orientation(c, d, a), orientation(c, d, b)
    if o1 * o2 < 0.0 and o3 * o4 < 0.0:
        return True
    return (
        (o1 == 0.0 and within(a, b, c))
        or (o2 == 0.0 and within(a, b, d))
        or (o3 == 0.0 and within(c, d, a))
        or (o4 == 0.0 and within(c, d, b))
    )


def disk(radius: float, center: Sequence[float] = (0.0, 0.0)) -> Disk:
    """A disk of the given radius, centred at the origin unless told otherwise."""

    x, y = (float(one) for one in center)
    return Disk(radius=float(radius), center=(x, y))


def rectangle(
    width: float, height: float, center: Sequence[float] = (0.0, 0.0)
) -> Rectangle:
    """An axis-aligned rectangle of the given extents."""

    x, y = (float(one) for one in center)
    return Rectangle(width=float(width), height=float(height), center=(x, y))


def rounded_rectangle(
    width: float,
    height: float,
    corner_radius: float,
    center: Sequence[float] = (0.0, 0.0),
) -> RoundedRectangle:
    """An axis-aligned rectangle of the given extents, with rounded corners."""

    x, y = (float(one) for one in center)
    return RoundedRectangle(
        width=float(width),
        height=float(height),
        center=(x, y),
        corner_radius=float(corner_radius),
    )


def polygon(vertices: Sequence[Sequence[float]]) -> Polygon:
    """A simple polygon, given by its vertices in order around it."""

    return Polygon(vertices=tuple((float(x), float(y)) for x, y in vertices))


__all__ = [
    "DOMAIN_TAG",
    "Disk",
    "OUTER_BOUNDARY_TAG",
    "OuterDomain",
    "Polygon",
    "Rectangle",
    "RoundedRectangle",
    "disk",
    "polygon",
    "rectangle",
    "rounded_rectangle",
]
