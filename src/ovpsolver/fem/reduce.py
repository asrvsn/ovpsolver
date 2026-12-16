"""Collapsing distributed objects to numbers every rank agrees on, and reading
the numbers a rank owns."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import ufl
from dolfinx import fem, la
from mpi4py import MPI

if TYPE_CHECKING:
    from dolfinx.mesh import Mesh

    from .types import Function, FunctionSpace


def assemble_nodal_values(form: "ufl.Form | fem.Form") -> np.ndarray:
    """A linear form's assembled vector, as a detached array.

    A rank assembles only its own cells' share of each row, so a row is only
    complete once the shared entries are summed (``scatter_reverse``); every
    caller wants the complete row, so the two steps are one.
    """

    vector = fem.assemble_vector(form if isinstance(form, fem.Form) else fem.form(form))
    vector.scatter_reverse(la.InsertMode.add)
    return np.asarray(vector.array, dtype=np.float64).copy()


def assemble_scalar(form: "ufl.Form | fem.Form") -> float:
    """A scalar form's value over the whole mesh, summed across ranks.

    dolfinx assembles a rank's own cells and no more, so an integral is only an
    integral once the ranks have been added up.
    """

    compiled = form if isinstance(form, fem.Form) else fem.form(form)
    return global_sum(compiled.mesh.comm, fem.assemble_scalar(compiled))


def global_min(comm: MPI.Comm, value: float) -> float:
    """Minimum scalar value over all MPI ranks."""

    return float(comm.allreduce(float(value), op=MPI.MIN))


def global_max(comm: MPI.Comm, value: float) -> float:
    """Maximum scalar value over all MPI ranks."""

    return float(comm.allreduce(float(value), op=MPI.MAX))


def global_sum(comm: MPI.Comm, value: float) -> float:
    """Sum scalar value over all MPI ranks."""

    return float(comm.allreduce(float(value), op=MPI.SUM))


def global_all(comm: MPI.Comm, value: bool) -> bool:
    """Whether a statement holds on every MPI rank.

    What a check that raises has to agree on first: a rank that raised alone
    would leave the others waiting in the next collective.
    """

    return bool(comm.allreduce(bool(value), op=MPI.LAND))


def owned_cells(mesh: "Mesh") -> int:
    """Cells this rank owns, ghosts excluded."""

    return int(mesh.topology.index_map(mesh.topology.dim).size_local)


def owned_dofs(space: "FunctionSpace") -> int:
    """Degrees of freedom this rank owns, ghosts excluded and blocks counted."""

    index_map = space.dofmap.index_map
    return int(index_map.size_local * space.dofmap.index_map_bs)


def owned_function_values(function: "Function") -> np.ndarray:
    """A view of a function's owned, flattened coefficient values."""

    return function.x.array[: owned_dofs(function.function_space)]


def value_packing(space: "FunctionSpace") -> np.ndarray:
    """Where each component of a value sits in its dof block, shaped like the value.

    Row-major for an unsymmetric element, and read directly from the element's
    UFL pullback (:meth:`ufl.pullback.AbstractPullback.apply`) for a symmetric
    one (``symmetry=True``), verifying that the pullback is a pure unweighted
    slot map covering every stored dof rather than assuming basix's packing
    convention.
    """

    element = space.ufl_element()
    shape = tuple(space.value_shape)
    bs = space.dofmap.bs
    if not element.pullback.is_identity:
        raise NotImplementedError(
            "cannot read raw dof blocks for an element with non-identity "
            f"pullback {element.pullback!r}"
        )
    if not element.is_symmetric:
        expected = int(np.prod(shape, dtype=int))
        if bs != expected:
            raise ValueError(
                f"element with value shape {shape} has dof block size {bs}, "
                f"expected {expected}"
            )
        return np.arange(bs, dtype=int).reshape(shape)
    # Probe the exact pullback FFCx compiles, using 1-based slot tags so any
    # unexpected scaling (even on slot 0) fails the integer check.
    tags = ufl.as_vector([ufl.as_ufl(float(i + 1)) for i in range(bs)])
    mapped = element.pullback.apply(tags, domain=space.mesh)
    if mapped.ufl_shape != shape:
        raise ValueError(
            f"element pullback produced shape {mapped.ufl_shape}, expected {shape}"
        )
    packing = np.empty(shape, dtype=int)
    for index in np.ndindex(shape):
        try:
            value = float(mapped[index])
        except TypeError as exc:
            raise ValueError(
                f"element pullback is not a pure slot map at {index}: "
                f"{mapped[index]!r}"
            ) from exc
        slot = int(round(value)) - 1
        if value != float(slot + 1) or not (0 <= slot < bs):
            raise ValueError(
                f"unexpected pullback entry {value!r} at {index} for block size {bs}"
            )
        packing[index] = slot
    if len(np.unique(packing)) != bs:
        raise ValueError(
            f"element pullback covers {len(np.unique(packing))} of {bs} dof slots"
        )
    return packing


def owned_values_per_cell(function: "Function") -> np.ndarray:
    """Every owned cell's values, ``(cells, dofs per cell, *value shape)``.

    Read through the dofmap straight from the coefficients, a symmetric
    element's triangle written out in full by :func:`value_packing`: a cell's
    value for a cell-constant function, its point values for a quadrature one.
    A copy, in owned-cell order.
    """

    space = function.function_space
    packing = value_packing(space)
    blocks = function.x.array.reshape(-1, space.dofmap.bs)
    cell_blocks = blocks[space.dofmap.list[: owned_cells(space.mesh)]]
    if not space.ufl_element().is_symmetric:
        return cell_blocks.reshape(*cell_blocks.shape[:-1], *space.value_shape)
    return cell_blocks[..., packing]


def function_min_max(function: "Function") -> tuple[float, float]:
    """Global min and max over a function's owned coefficient values."""

    values = owned_function_values(function)
    local_min = float(values.min()) if values.size else np.inf
    local_max = float(values.max()) if values.size else -np.inf
    comm = function.function_space.mesh.comm
    return global_min(comm, local_min), global_max(comm, local_max)


def function_max(function: "Function") -> float:
    """Global max over a function's owned coefficient values."""

    values = owned_function_values(function)
    local_max = float(values.max()) if values.size else -np.inf
    return global_max(function.function_space.mesh.comm, local_max)
