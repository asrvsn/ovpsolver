"""The H1 facet-trace matrix against dolfinx's own (:mod:`ovpsolver.fem.h1_facet_traces`).

Every entry dolfinx stores and the facet-trace matrix does not has to be zero,
and every entry they both store has to be the same number: dolfinx's assembler
fills both from the same compiled forms. These tests check that with every kind
of argument a facet integral can have, on small meshes of every cell type and of
every gmsh algorithm a run can mesh with (amorphous ``delaunay``, crystalline
``frontal_delaunay``, ``mesh_adapt``); then on the rate Jacobian of a Model B
and a Polymerizing Model B mixture; and that a restriction that would drop a
nonzero is refused rather than applied. All but the mixtures also hold on
several MPI ranks (``mpiexec -n 3 python -m pytest``), on the meshes that have
shared-facet ghosts there.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import basix.ufl
import numpy as np
import pytest
import scipy.sparse as sparse
import ufl
import yaml
from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.common import list_timings
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
from petsc4py import PETSc

import ovpsolver.fem.h1_facet_traces as h1_facet_traces
from ovpsolver import mesh as ovp_mesh
from ovpsolver.fem.elements import StaticElement
from ovpsolver.model_b import ModelB
from ovpsolver.phase_field_system.run import read
from ovpsolver.polymerizing_b import PolymerizingB
from ovpsolver.solver import PhaseFieldSolver

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def gmsh_disk(algorithm: str):
    """A unit disk as a run meshes it, uniform at a size its band does not refine."""

    return lambda: ovp_mesh.graded_mesh(
        outer=ovp_mesh.disk(1.0),
        distances_of=lambda mesh: (),
        domain_eps=0.3,
        mesh_h=0.3,
        min_elements_across_interface_width=1,
        mesh_algorithm=algorithm,
    )


COMM = MPI.COMM_WORLD
MESHES = {
    "interval": lambda: dmesh.create_unit_interval(COMM, 9),
    "triangle": lambda: dmesh.create_unit_square(COMM, 7, 5, dmesh.CellType.triangle),
    "triangle_crossed": lambda: dmesh.create_unit_square(
        COMM, 4, 3, dmesh.CellType.triangle, diagonal=dmesh.DiagonalType.crossed
    ),
    "quadrilateral": lambda: dmesh.create_unit_square(
        COMM, 5, 4, dmesh.CellType.quadrilateral
    ),
    "tetrahedron": lambda: dmesh.create_unit_cube(
        COMM, 3, 2, 2, dmesh.CellType.tetrahedron
    ),
    "hexahedron": lambda: dmesh.create_unit_cube(
        COMM, 2, 2, 2, dmesh.CellType.hexahedron
    ),
    **{name: gmsh_disk(name) for name in ovp_mesh.MESHERS},
}


def mesh_case(cell: str, degree: int = 2):
    """A parameter of :data:`MESHES`, skipped where an interior facet integral
    cannot be assembled at all: a gmsh mesh is distributed without shared-facet
    ghosts, so on several ranks dolfinx refuses one, for its own matrix too."""

    unghosted = cell in ovp_mesh.MESHERS and COMM.size > 1
    return pytest.param(
        cell,
        degree,
        marks=pytest.mark.skipif(unghosted, reason="gmsh meshes have no shared-facet ghosts"),
    )


def csr(matrix) -> sparse.csr_matrix:
    """The rows this rank owns, against every column."""

    indptr, indices, values = matrix.getValuesCSR()
    return sparse.csr_matrix(
        (values, indices, indptr), shape=(matrix.getLocalSize()[0], matrix.getSize()[1])
    )


def require_same_matrix(computed, reference) -> None:
    """Every entry the two store in common equal, every entry only ``reference``
    stores zero, nothing stored only by ``computed``, and fewer entries stored.

    Equal bit for bit on one rank. On several, an entry's off-process
    contributions are summed in whatever order their messages arrive, so that
    dolfinx's own matrix, assembled twice, differs from itself by rounding."""

    ours, theirs = csr(computed), csr(reference)
    stored = theirs.copy()
    stored.data[:] = 1.0
    ours_stored = ours.copy()
    ours_stored.data[:] = 1.0
    assert (ours_stored - ours_stored.multiply(stored)).nnz == 0
    rounding = 0.0 if COMM.size == 1 else 1e-14 * np.abs(theirs.data).max(initial=0.0)
    assert np.abs((ours - theirs).data).max(initial=0.0) <= rounding
    assert computed.getInfo()["nz_used"] < reference.getInfo()["nz_used"]


## Every kind of argument on a small mesh


def facet_blocks(mesh, degree=2):
    """A velocity-and-density block form with a facet integral of each kind: an
    upwind flux on a lagged selector, read either way round, a boundary mass, a
    facet term that differentiates its trial function, and a jump of the
    densities against each other. Every block also has a cell term coupling its
    two spaces."""

    dim = mesh.geometry.dim
    velocities = fem.functionspace(mesh, ("Lagrange", degree, (dim,)))
    densities = fem.functionspace(mesh, ("DG", 0))
    spaces = ufl.MixedFunctionSpace(velocities, densities)
    v, p = ufl.TrialFunctions(spaces)
    w, q = ufl.TestFunctions(spaces)
    n = ufl.FacetNormal(mesh)
    x = ufl.SpatialCoordinate(mesh)
    rng = np.random.default_rng(0)
    density = fem.Function(densities)
    density.x.array[:] = rng.uniform(0.2, 0.6, density.x.array.size)
    selector = fem.Function(velocities)
    selector.x.array[:] = rng.normal(0.0, 1.0, selector.x.array.size)
    weight = 1.0 + 0.5 * ufl.sin(3.0 * x[0])
    outflow = ufl.conditional(ufl.ge(ufl.dot(selector("+"), n("+")), 0.0), 1.0, 0.0)
    upwinded = outflow * density("+") + (1.0 - outflow) * density("-")
    form = (
        (ufl.inner(ufl.grad(v), ufl.grad(w)) + ufl.div(v) * q + p * ufl.div(w) + p * q)
        * ufl.dx
        + weight * upwinded * ufl.jump(q) * ufl.dot(v("+"), n("+")) * ufl.dS
        + ufl.jump(p) * ufl.dot(w("+"), n("+")) * ufl.dS
        + ufl.inner(v, w) * ufl.ds
        + ufl.inner(ufl.dot(ufl.avg(ufl.grad(v)), n("+")), w("+")) * ufl.dS
        + ufl.jump(p) * ufl.jump(q) * ufl.dS
    )
    return velocities, ufl.extract_blocks(form)


@pytest.mark.parametrize(
    ("cell", "degree"),
    [mesh_case(cell) for cell in MESHES] + [mesh_case("delaunay", 3), mesh_case("tetrahedron", 3)],
)
def test_facet_trace_entries_only(cell, degree):
    """The facet-trace matrix of every kind of facet integral holds what
    dolfinx's holds, less zeros, in dolfinx's own local-to-global layout; and
    between the densities and the velocities, whose facet integrals read the
    velocity only on the facet, it holds exactly what the cell term couples,
    each density to the velocity dofs of its own cell."""

    mesh = MESHES[cell]()
    velocities, blocks = facet_blocks(mesh, degree)
    compiled = fem.form(blocks)
    reference = fem_petsc.create_matrix(compiled, kind="mpi")
    fem_petsc.assemble_matrix(reference, compiled)
    reference.assemble()
    matrix = h1_facet_traces.create_h1_facet_trace_matrix(blocks, compiled, kind="mpi")
    for ours, theirs in zip(matrix.getLGMap(), reference.getLGMap(), strict=True):
        assert np.array_equal(ours.getIndices(), theirs.getIndices())
    # One map shared by rows and columns exactly where dolfinx shares it.
    shared = [m.getLGMap()[0].handle == m.getLGMap()[1].handle for m in (matrix, reference)]
    assert shared[0] == shared[1]
    with h1_facet_traces.raising_petsc_errors("assembling"):
        fem_petsc.assemble_matrix(matrix, compiled)
    matrix.assemble()
    require_same_matrix(matrix, reference)

    index_map, bs = velocities.dofmap.index_map, velocities.dofmap.index_map_bs
    owned = index_map.size_local * bs
    is_velocity = np.zeros(matrix.getSize()[1], dtype=bool)
    is_velocity[matrix.getLGMap()[1].getIndices()[: owned + index_map.num_ghosts * bs]] = True
    cells = mesh.topology.index_map(mesh.topology.dim).size_local
    cell_dofs = velocities.dofmap.cell_dofs(0).size * bs
    stored = csr(matrix)
    assert stored[owned:][:, is_velocity].nnz == cells * cell_dofs
    if COMM.size == 1:
        assert stored[:owned][:, ~is_velocity].nnz == cells * cell_dofs


def test_h1_trace_only_arguments():
    """An argument is trace-only when its element is continuous and H1 and no facet
    integral differentiates it; a cell integral never counts against it."""

    mesh = MESHES["triangle"]()
    n = ufl.FacetNormal(mesh)
    velocity = ufl.TrialFunction(fem.functionspace(mesh, ("Lagrange", 2, (2,))))
    test = ufl.TestFunction(fem.functionspace(mesh, ("Lagrange", 2, (2,))))
    density = ufl.TestFunction(fem.functionspace(mesh, ("DG", 0)))
    broken = ufl.TestFunction(fem.functionspace(mesh, ("DG", 1)))
    flux = ufl.dot(velocity("+"), n("+"))
    trace_only = h1_facet_traces.h1_trace_only_arguments

    assert trace_only(ufl.jump(density) * flux * ufl.dS) == (False, True)
    assert trace_only(ufl.jump(broken) * flux * ufl.dS) == (False, True)
    differentiated = ufl.inner(ufl.dot(ufl.avg(ufl.grad(velocity)), n("+")), test("+"))
    assert trace_only(differentiated * ufl.dS) == (True, False)
    cell_term = ufl.inner(ufl.grad(velocity), ufl.grad(test)) * ufl.dx
    assert trace_only(cell_term + ufl.inner(velocity, test) * ufl.ds) == (True, True)
    # Non-H1 elements (CR, RT) are not trace-only; H1-conforming mixed elements
    # (P2 x P1) and bubbles are.
    cr = ufl.TestFunction(fem.functionspace(mesh, ("CR", 1)))
    rt = ufl.TestFunction(fem.functionspace(mesh, ("RT", 1)))
    bubble = ufl.TestFunction(fem.functionspace(mesh, ("Bubble", 3)))
    mixed = ufl.TestFunction(
        fem.functionspace(
            mesh,
            basix.ufl.mixed_element(
                [
                    basix.ufl.element("Lagrange", mesh.basix_cell(), 2, shape=(2,)),
                    basix.ufl.element("Lagrange", mesh.basix_cell(), 1),
                ]
            ),
        )
    )
    assert trace_only(cr("+") * flux * ufl.dS) == (False, True)
    assert trace_only(ufl.dot(rt("+"), n("+")) * flux * ufl.dS) == (False, True)
    assert trace_only(bubble("+") * flux * ufl.dS) == (True, True)
    assert trace_only(mixed[2]("+") * flux * ufl.dS) == (True, True)


def test_terminals_read_beyond_trace_through_directions():
    """A Gateaux derivative whose direction itself contains a spatial derivative
    marks that argument as read beyond the trace, as expanding it does; one with
    respect to anything but a coefficient marks its direction conservatively."""

    mesh = MESHES["triangle"]()
    n = ufl.FacetNormal(mesh)
    velocities = fem.functionspace(mesh, ("Lagrange", 2, (2,)))
    pressures = fem.functionspace(mesh, ("DG", 0))
    velocity, pressure = fem.Function(velocities), fem.Function(pressures)
    du = ufl.TrialFunction(velocities)
    expr = pressure("+") * ufl.dot(velocity("+"), n("+"))
    beyond = h1_facet_traces.terminals_read_beyond_trace
    derivative = ufl.derivative(expr, velocity, ufl.grad(du)[:, 0])
    assert beyond(derivative, {}) == beyond(ufl.algorithms.expand_derivatives(derivative), {})
    assert du in beyond(derivative, {})
    assert du in beyond(ufl.derivative(expr, ufl.SpatialCoordinate(mesh), du), {})


def test_h1_trace_only_arguments_through_derivatives():
    """Read as written, a Gateaux derivative's direction is read beyond its trace
    exactly where its coefficient is, so the answer is the expanded form's."""

    mesh = MESHES["triangle"]()
    n = ufl.FacetNormal(mesh)
    velocities = fem.functionspace(mesh, ("Lagrange", 2, (2,)))
    pressures = fem.functionspace(mesh, ("DG", 0))
    velocity, pressure = fem.Function(velocities), fem.Function(pressures)
    on_facet = pressure("+") * ufl.dot(velocity("+"), n("+")) ** 2 * ufl.dS
    normal_derivative = (
        pressure("+")
        * ufl.dot(ufl.dot(ufl.avg(ufl.grad(velocity)), n("+")), n("+")) ** 2
        * ufl.dS
    )
    trace_only = h1_facet_traces.h1_trace_only_arguments
    for functional, velocity_trace_only in ((on_facet, True), (normal_derivative, False)):
        residual = ufl.derivative(functional, velocity, ufl.TestFunction(velocities))
        for unknown, space in ((velocity, velocities), (pressure, pressures)):
            jacobian = ufl.derivative(residual, unknown, ufl.TrialFunction(space))
            expanded = ufl.algorithms.expand_derivatives(jacobian)
            assert trace_only(jacobian) == trace_only(expanded)
            assert trace_only(jacobian) == (
                velocity_trace_only,
                velocity_trace_only and unknown is velocity,
            )


def test_kind_mpi_is_no_petsc_error():
    """``kind="mpi"``, the name of dolfinx's block layout for vectors, is not
    handed to PETSc as a matrix type."""

    _, blocks = facet_blocks(MESHES["triangle"]())
    with h1_facet_traces.raising_petsc_errors("creating the matrix"):
        matrix = h1_facet_traces.create_h1_facet_trace_matrix(
            blocks, fem.form(blocks), kind="mpi"
        )
    matrix.destroy()


@pytest.mark.parametrize("with_bc", [False, True], ids=["no_bcs", "with_bc"])
@pytest.mark.parametrize("cell", ["triangle", "tetrahedron", "hexahedron"])
def test_nonlinear_problem(cell, with_bc, monkeypatch):
    """The problem creates the facet-trace matrix under dolfinx's options
    prefix, and both its residual and its Jacobian match dolfinx's, entry for
    entry and with an unchanged pattern, across re-assemblies at changing
    states (with and without Dirichlet conditions, skipping ``apply_lifting``
    when ``bcs`` is empty). Each entity is packed and assembled on its own, the
    shortest run a block can be cut into.

    In three dimensions a facet integral also reads the mesh's facet
    permutations, which dolfinx creates at the first assembly that needs them:
    here the problem's own, since nothing has assembled on the mesh before."""

    monkeypatch.setattr(h1_facet_traces, "MAX_PACKED_BYTES", 1)
    mesh = MESHES[cell]()
    dim = mesh.geometry.dim
    n = ufl.FacetNormal(mesh)
    velocities = fem.functionspace(mesh, ("Lagrange", 2, (dim,)))
    pressures = fem.functionspace(mesh, ("DG", 0))
    u, p = fem.Function(velocities), fem.Function(pressures)
    v, q = ufl.TestFunction(velocities), ufl.TestFunction(pressures)
    residual = [
        (1.0 + ufl.inner(u, u)) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        + ufl.jump(p) * ufl.dot(v("+"), n("+")) * ufl.dS,
        p * q * ufl.dx + ufl.jump(q) * ufl.dot(u("+"), n("+")) * ufl.dS,
    ]
    bcs = []
    if with_bc:
        mesh.topology.create_connectivity(dim - 1, dim)
        boundary = fem.locate_dofs_topological(
            velocities, dim - 1, dmesh.exterior_facet_indices(mesh.topology)
        )
        bcs = [fem.dirichletbc(np.zeros(dim, dtype=np.float64), boundary, velocities)]
    problem = h1_facet_traces.H1FacetTraceNonlinearProblem(
        residual, [u, p], bcs=bcs, kind="mpi", petsc_options_prefix="custom_"
    )
    assert problem.A.getOptionsPrefix() == "custom_A_"

    reference = fem_petsc.create_matrix(problem.J, kind="mpi")
    reference_b = fem_petsc.create_vector(fem.extract_function_spaces(problem.F), kind="mpi")
    stored = problem.A.getInfo()["nz_used"]
    real_apply_lifting = fem_petsc.apply_lifting
    for scale in (0.0, 1.5, 0.0, -2.0):
        u.x.array[:] = scale
        p.x.array[:] = 1.0 + scale
        fem_petsc.assign([u, p], problem.x)
        if not with_bc:
            monkeypatch.setattr(
                fem_petsc,
                "apply_lifting",
                lambda *args, **kwargs: pytest.fail("apply_lifting called with empty bcs"),
            )
        problem.solver.computeFunction(problem.x, problem.b)
        monkeypatch.setattr(fem_petsc, "apply_lifting", real_apply_lifting)
        fem_petsc.assemble_residual(
            problem.solver,
            problem.x,
            reference_b,
            [u, p],
            problem.F,
            problem.J,
            bcs,
            reference_b.getAttr("_blocks"),
        )
        assert np.array_equal(problem.b.array_r, reference_b.array_r)

        # The state is what a preconditioner compares to know it has to be rebuilt.
        state = problem.A.stateGet()
        problem.solver.computeJacobian(problem.x, problem.A)
        assert problem.A.stateGet() > state
        reference.zeroEntries()
        fem_petsc.assemble_matrix(reference, problem.J, bcs=bcs, diag=1.0)
        reference.assemble()
        require_same_matrix(problem.A, reference)
        assert problem.A.getInfo()["nz_used"] == stored
    reference.destroy()
    reference_b.destroy()


def test_preconditioner_with_absent_blocks():
    """A preconditioner stated apart from the Jacobian, with blocks it leaves out,
    is assembled with it, and each matrix is dolfinx's for its own blocks."""

    _, blocks = facet_blocks(MESHES["triangle"]())
    unknowns = [
        fem.Function(blocks[i][i].arguments()[1].ufl_function_space()) for i in range(2)
    ]
    problem = h1_facet_traces.H1FacetTraceNonlinearProblem(
        [ufl.inner(u, ufl.TestFunction(u.function_space)) * ufl.dx for u in unknowns],
        unknowns,
        J=blocks,
        P=[[blocks[0][0], None], [None, blocks[1][1]]],
        kind="mpi",
        petsc_options_prefix="preconditioned_",
    )
    problem.solver.computeJacobian(problem.x, problem.A, problem.P_mat)
    for matrix, forms in (
        (problem.A, problem.J),
        (problem.P_mat, problem.preconditioner),
    ):
        reference = fem_petsc.create_matrix(forms, kind="mpi")
        fem_petsc.assemble_matrix(reference, forms)
        reference.assemble()
        require_same_matrix(matrix, reference)
        reference.destroy()


@pytest.mark.parametrize("unlike", ["no_integrals", "nest"])
def test_preconditioner_unlike_the_jacobian(unlike):
    """The preconditioner is assembled as what it is, whatever the Jacobian is:
    with no integral in any block, or in a matrix of another type."""

    _, blocks = facet_blocks(MESHES["triangle"]())
    compiled = fem.form(blocks)
    matrix = h1_facet_traces.create_h1_facet_trace_matrix(blocks, compiled)
    if unlike == "no_integrals":
        preconditioner = [[ufl.ZeroBaseForm(a.arguments()) for a in row] for row in blocks]
        compiled_preconditioner = fem.form(preconditioner)
        P_mat = h1_facet_traces.create_h1_facet_trace_matrix(
            preconditioner, compiled_preconditioner
        )
    else:
        compiled_preconditioner = compiled
        P_mat = fem_petsc.create_matrix(compiled, kind="nest")
    unknowns = [
        fem.Function(blocks[i][i].arguments()[1].ufl_function_space()) for i in range(2)
    ]
    x = fem_petsc.create_vector([u.function_space for u in unknowns], kind="mpi")
    h1_facet_traces.assemble_jacobian(
        None, x, matrix, P_mat, unknowns, compiled, compiled_preconditioner, []
    )
    for computed, forms in ((matrix, compiled), (P_mat, compiled_preconditioner)):
        reference = fem_petsc.create_matrix(forms, kind="mpi")
        fem_petsc.assemble_matrix(reference, forms)
        reference.assemble()
        product, reference_product = x.duplicate(), x.duplicate()
        x.set(1.0)
        computed.mult(x, product)
        reference.mult(x, reference_product)
        assert np.allclose(product.array_r, reference_product.array_r, rtol=1e-12, atol=1e-12)
        assert (product.norm() == 0.0) == (forms is not compiled)


@pytest.mark.skipif(COMM.size > 1, reason="blocks are assembled in parallel on one rank")
def test_parallel_assembly_starts_no_timer(capfd):
    """The blocks assembled in parallel start no dolfinx ``Timer``. All of a
    process's timers write to one log without a lock, so two threads starting one
    corrupt it, which no comparison of what they assemble would show."""

    def timings() -> str:
        list_timings(COMM)
        ctypes.CDLL(None).fflush(None)  # C++ prints it, into a buffer of its own
        return capfd.readouterr().out

    _, blocks = facet_blocks(MESHES["triangle"]())
    compiled = fem.form(blocks)
    matrix = h1_facet_traces.create_h1_facet_trace_matrix(blocks, compiled)
    unknowns = [
        fem.Function(blocks[i][i].arguments()[1].ufl_function_space()) for i in range(2)
    ]
    residual = fem.form(
        [ufl.inner(u, ufl.TestFunction(u.function_space)) * ufl.dx for u in unknowns]
    )
    x, b = (
        fem_petsc.create_vector([u.function_space for u in unknowns], kind="mpi")
        for _ in range(2)
    )
    # Created on first use, under a timer, and by the assembly before its threads start.
    unknowns[0].function_space.mesh.topology.create_entity_permutations()
    before = timings()
    h1_facet_traces.assemble_residual(
        None, x, b, unknowns, residual, compiled, [], b.getAttr("_blocks")
    )
    h1_facet_traces.assemble_jacobian(None, x, matrix, matrix, unknowns, compiled, None, [])
    assert timings() == before
    fem_petsc.assemble_matrix(fem_petsc.create_matrix(compiled), compiled)
    assert timings() != before


@pytest.mark.skipif(COMM.size > 1, reason="blocks are assembled in parallel on one rank")
def test_blocks_that_do_not_fit_are_refused():
    """A block placed outside the vector or the matrix, or without a form, is
    refused before anything is written, and so is a missing entity map."""

    _, blocks = facet_blocks(MESHES["triangle"]())
    compiled = fem.form(blocks)
    matrix = h1_facet_traces.create_h1_facet_trace_matrix(blocks, compiled)
    a = compiled[1][1]._cpp_object
    space = blocks[1][1].arguments()[0].ufl_function_space()
    linear = fem.form(ufl.TestFunction(space) * ufl.dx)._cpp_object
    size, dofs = matrix.getSize()[0], space.dofmap.index_map.size_local
    b = np.zeros(size)
    for form, first in ((linear, -1), (linear, size - dofs + 1), (None, 0)):
        with pytest.raises(ValueError):
            h1_facet_traces.assemble_block_vector_omp(b, [(form, first)], [], 1)
    for form, row, column in (
        (a, -1, 0),
        (a, size - dofs + 1, 0),
        (a, 0, size - dofs + 1),
        (None, 0, 0),
    ):
        with pytest.raises(ValueError):
            h1_facet_traces.assemble_block_matrix_seqaij_omp(
                matrix.handle, [(form, row, column)], [], 1
            )
    with pytest.raises(ValueError):
        h1_facet_traces.assemble_block_vector_omp(b, [(linear, 0)], [None], 1)
    with pytest.raises(ValueError):
        h1_facet_traces.assemble_block_matrix_seqaij_omp(matrix.handle, [(a, 0, 0)], [None], 1)
    assert not b.any() and matrix.norm() == 0.0


def test_nonzero_outside_the_pattern_is_refused(monkeypatch):
    """Told that a differentiated argument and a discontinuous one are trace-only,
    the matrix leaves out entries the assembler writes nonzeros to, and
    assembling it fails instead of dropping them."""

    _, blocks = facet_blocks(MESHES["triangle"]())
    compiled = fem.form(blocks)
    monkeypatch.setattr(
        h1_facet_traces, "h1_trace_only_arguments", lambda form, memo=None: (True, True)
    )
    matrix = h1_facet_traces.create_h1_facet_trace_matrix(blocks, compiled, kind="mpi")
    with pytest.raises(RuntimeError, match="New nonzero"):
        with h1_facet_traces.raising_petsc_errors("assembling"):
            fem_petsc.assemble_matrix(matrix, compiled)
    if matrix.getType() == PETSc.Mat.Type.SEQAIJ:
        matrix.zeroEntries()
        unknowns = [
            fem.Function(blocks[i][i].arguments()[1].ufl_function_space()) for i in range(2)
        ]
        with pytest.raises(RuntimeError, match="New nonzero"):
            h1_facet_traces.assemble_jacobian(
                None, matrix.createVecRight(), matrix, matrix, unknowns, compiled, None, []
            )
    matrix.destroy()


## The rate Jacobian of a mixture


def build(system_class, spec_name, mesh_h, mesh_algorithm, tmp_path):
    doc = yaml.safe_load((EXAMPLES / spec_name).read_text())
    doc["solver"]["diffuse_domain"]["mesh_h"] = mesh_h
    doc["solver"]["diffuse_domain"]["mesh_algorithm"] = mesh_algorithm
    doc["solver"]["diffuse_domain"]["save"] = []
    doc["solver"]["save"]["path"] = str(tmp_path / "out")
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump(doc))
    parameters = read(system_class.Parameters, spec, relative_to=EXAMPLES / spec_name)
    system = parameters.build()
    return system, PhaseFieldSolver(system, parameters.solver.timestepping)


def random_state(system, solver, rng, *, tie=False):
    """Every rate random, every lagged rate random (or zero, a tie on every
    facet), every state positive; a strain moment's averaged congruence too."""

    for owner in system.element_owners():
        for spec in owner.element_specs():
            if isinstance(spec, StaticElement):
                rate = getattr(owner.rates, spec.name)
                rate.x.array[:] = rng.normal(0.0, 1.0, rate.x.array.size)
                if spec.store_lagged:
                    lagged = getattr(owner.prev, spec.name)
                    size = lagged.x.array.size
                    lagged.x.array[:] = 0.0 if tie else rng.normal(0.0, 1.0, size)
            else:
                for level in (owner.prev, owner.next):
                    state = getattr(level, spec.name)
                    state.x.array[:] = rng.uniform(0.2, 0.6, state.x.array.size)
    for variable in solver.built.transported:
        average = getattr(variable, "GMGt_avg", None)
        if isinstance(average, fem.Function):
            average.x.array[:] = rng.uniform(0.2, 0.6, average.x.array.size)


@pytest.mark.skipif(COMM.size > 1, reason="a mixture's run is built on one rank")
@pytest.mark.parametrize(
    ("system_class", "spec_name", "mesh_h", "mesh_algorithm"),
    [
        (ModelB, "tips_ovp.yaml", 0.1, "delaunay"),
        (PolymerizingB, "pips_coarse.yaml", 0.1, "delaunay"),
        (PolymerizingB, "pips_coarse.yaml", 0.1, "frontal_delaunay"),
    ],
    ids=["model_b", "polymerizing_b", "polymerizing_b_crystalline"],
)
def test_rate_jacobian(system_class, spec_name, mesh_h, mesh_algorithm, tmp_path):
    """The rate problem's Jacobian, assembled by its own solver, against
    dolfinx's matrix for the same forms, at a random state with random lagged
    velocities and again with them all zero, a tie at every facet. What the
    matrix stores is the same at both."""

    system, solver = build(system_class, spec_name, mesh_h, mesh_algorithm, tmp_path)
    system.solver_parameters.set_timestep(3.0e-3)
    problem = solver.rate_problem
    unknowns = [unknown.function for unknown in solver.built.mechanical]
    reference = fem_petsc.create_matrix(problem.J, kind="mpi")
    reference_b = fem_petsc.create_vector(fem.extract_function_spaces(problem.F), kind="mpi")
    stored = []
    for tie in (False, True):
        random_state(system, solver, np.random.default_rng(1), tie=tie)
        fem_petsc.assign(unknowns, problem.x)
        problem.solver.computeFunction(problem.x, problem.b)
        fem_petsc.assemble_residual(
            problem.solver,
            problem.x,
            reference_b,
            unknowns,
            problem.F,
            problem.J,
            [],
            reference_b.getAttr("_blocks"),
        )
        assert np.array_equal(problem.b.array_r, reference_b.array_r)
        problem.solver.computeJacobian(problem.x, problem.A)
        reference.zeroEntries()
        fem_petsc.assemble_matrix(reference, problem.J)
        reference.assemble()
        require_same_matrix(problem.A, reference)
        stored.append(problem.A.getInfo()["nz_used"])
    assert stored[0] == stored[1]
    reference.destroy()
    reference_b.destroy()
