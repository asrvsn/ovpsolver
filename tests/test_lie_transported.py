"""Tests for the tensorial positivity-preserving LieTransported scheme."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import ufl
from basix.ufl import blocked_element, element as basix_element
from dolfinx import fem, mesh as dmesh
from mpi4py import MPI

from ovpsolver.fem.elements import ElementOwner, Solve, StateElement
from ovpsolver.diffuse_domain.domain import quadrature_space
from ovpsolver.fem.elements.dg0 import (
    DISCONTINUOUS_LAGRANGE,
    add_scaled_identity,
    add_scaled_kronecker_outer,
)
from ovpsolver.fem.reduce import (
    assemble_nodal_values,
    assemble_scalar,
    owned_values_per_cell,
    value_packing,
)
from ovpsolver.model_b import ModelB
from ovpsolver.phase_field_system.run import read
from ovpsolver.phase_field_system.transport import Flux, LieTransported, Transported
from ovpsolver.polymerizing_b import PolymerizingB
from ovpsolver.solver import PhaseFieldSolver
from ovpsolver.solver.parameters import SolverParameters, TimesteppingParameters

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class _DummyDomain:
    uniform = True
    chi_eps = ufl.as_ufl(1.0)

    def chi_eps_analytic_ufl(self):
        return ufl.as_ufl(1.0)


class _DummyOwner(ElementOwner):
    """Minimal element owner hosting one symmetric DG0 tensor and a P2 velocity."""

    def __init__(self, domain_mesh: dmesh.Mesh, quadrature_degree: int = 3):
        self.mesh = domain_mesh
        self.solver_parameters = SimpleNamespace(
            dolfinx_mesh=domain_mesh,
            indicator_quadrature_degree=quadrature_degree,
            dt_live=fem.Constant(domain_mesh, np.float64(1.0e-2)),
            timestepping=TimesteppingParameters(cfl_strain_rate=0.7),
            get_mesh_dx=lambda: ufl.Measure(
                "dx",
                domain=domain_mesh,
                metadata={"quadrature_degree": quadrature_degree},
            ),
            get_mesh_dS=lambda: ufl.Measure("dS", domain=domain_mesh),
            get_mesh_ds=lambda: ufl.Measure("ds", domain=domain_mesh),
        )
        self.diffuse_domain = _DummyDomain()

        dim = domain_mesh.geometry.dim
        self._spec = StateElement(
            "moment",
            "_moment_test",
            family=DISCONTINUOUS_LAGRANGE,
            degree=0,
            shape=(dim, dim),
            symmetry=True,
            positive=True,
            solve=Solve.ENERGY_LAGGING,
        )
        self._bound_spec = self.element("moment")

        tensor_space = fem.functionspace(
            domain_mesh, self._bound_spec.make_element(domain_mesh.basix_cell())
        )
        vel_space = fem.functionspace(
            domain_mesh,
            basix_element("Lagrange", domain_mesh.basix_cell(), 2, shape=(dim,)),
        )
        scalar_space = fem.functionspace(
            domain_mesh, (DISCONTINUOUS_LAGRANGE, 0)
        )

        self.prev = SimpleNamespace(
            moment=fem.Function(tensor_space, name="prev_moment"),
            v=fem.Function(vel_space, name="prev_v"),
            theta=fem.Function(scalar_space, name="prev_theta"),
        )
        self.next = SimpleNamespace(
            moment=fem.Function(tensor_space, name="next_moment"),
        )
        self.rates = SimpleNamespace(v=fem.Function(vel_space, name="v"))
        self._moment_test = ufl.TestFunction(tensor_space)

    def name(self) -> str:
        return "gel"

    def declare_elements(self):
        return [self._spec]


def _make_lie(
    owner: _DummyOwner,
    *,
    chi_weighted: bool = False,
    shear_modulus=None,
    viscosity=None,
) -> LieTransported:
    flux = Flux(
        live_velocity=owner.rates.v,
        lagged_velocity=owner.prev.v,
        lagged_density=owner.prev.moment,
    )
    return LieTransported(
        owner._bound_spec,
        flux=[flux],
        chi_weighted=chi_weighted,
        upwind_live=True,
        shear_modulus=shear_modulus,
        viscosity=viscosity,
    )


def _bound(lie: LieTransported, criterion: str):
    (bound,) = [b for b in lie.step_bounds() if b.criterion == criterion]
    return bound


def _set_rank_one_moment(owner: _DummyOwner, rng: np.random.Generator) -> None:
    """A random rank-one PSD tensor per cell, so lambda_min = 0 exactly: the
    tightest test of the cone. Basix symmetric 2x2 packing: (0,0), (0,1), (1,1)."""

    domain = owner.mesh
    n_cells = domain.topology.index_map(domain.topology.dim).size_local
    angles = rng.uniform(0.0, np.pi, size=n_cells)
    scales = rng.uniform(0.1, 3.0, size=n_cells)
    packed = owner.prev.moment.x.array.reshape(-1, 3)
    packed[:n_cells, 0] = scales * np.cos(angles) ** 2
    packed[:n_cells, 1] = scales * np.cos(angles) * np.sin(angles)
    packed[:n_cells, 2] = scales * np.sin(angles) ** 2


@pytest.mark.parametrize("dim", [2, 3])
def test_symmetric_packing_matches_ufl_component_map(dim):
    """A symmetric element's dofs, read raw and unpacked by value_packing, are
    the tensor UFL interpolated into it; and the identity and vec(I) vec(I)^T
    updates touch exactly the slots that tensor says."""

    domain = (
        dmesh.create_unit_square(MPI.COMM_WORLD, 1, 1)
        if dim == 2
        else dmesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    )
    cell = domain.basix_cell()
    dg0 = basix_element(DISCONTINUOUS_LAGRANGE, cell, 0)
    entries = np.arange(1.0, dim * dim + 1.0).reshape(dim, dim)
    tensor = entries + entries.T
    space = fem.functionspace(
        domain, blocked_element(dg0, shape=(dim, dim), symmetry=True)
    )
    function = fem.Function(space)
    function.interpolate(
        fem.Expression(
            ufl.as_matrix(fem.Constant(domain, tensor)),
            space.element.interpolation_points,
        )
    )
    cells = domain.topology.index_map(domain.topology.dim).size_local
    np.testing.assert_array_equal(
        owned_values_per_cell(function), np.broadcast_to(tensor, (cells, 1, dim, dim))
    )

    add_scaled_identity(function, np.full(function.x.array.size // space.dofmap.bs, 0.5))
    np.testing.assert_array_equal(
        owned_values_per_cell(function)[:, 0], np.broadcast_to(tensor + 0.5 * np.eye(dim), (cells, dim, dim))
    )

    outer_space = fem.functionspace(
        domain, blocked_element(dg0, shape=(dim * dim, dim * dim), symmetry=True)
    )
    outer = fem.Function(outer_space)
    add_scaled_kronecker_outer(outer, np.full(cells, 2.0), dim)
    vec_identity = np.eye(dim).reshape(-1)
    np.testing.assert_array_equal(
        owned_values_per_cell(outer)[:, 0],
        np.broadcast_to(2.0 * np.outer(vec_identity, vec_identity), (cells, dim * dim, dim * dim)),
    )


def test_value_packing_refuses_non_identity_pullback():
    """Piola-mapped elements cannot be read as raw dof blocks."""

    domain = dmesh.create_unit_square(MPI.COMM_WORLD, 1, 1)
    rt = fem.functionspace(domain, ("RT", 1))
    with pytest.raises(NotImplementedError, match="non-identity pullback"):
        value_packing(rt)


def test_unsymmetric_tensor_is_refused_at_declaration_time():
    """Positive square tensors and LieTransported tensors require symmetry=True
    up front rather than failing after the first rate solve."""

    domain = dmesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    owner = _DummyOwner(domain)
    flux = Flux(
        live_velocity=owner.rates.v,
        lagged_velocity=owner.prev.v,
        lagged_density=owner.prev.moment,
    )
    unsym_positive = StateElement(
        "unsym_pos",
        "_moment_test",
        family=DISCONTINUOUS_LAGRANGE,
        degree=0,
        shape=(2, 2),
        symmetry=False,
        positive=True,
        solve=Solve.ENERGY_LAGGING,
        owner=owner,
    )
    with pytest.raises(ValueError, match="symmetry=True"):
        Transported(unsym_positive, flux=[flux], chi_weighted=False)
    unsym_indefinite = StateElement(
        "unsym_indef",
        "_moment_test",
        family=DISCONTINUOUS_LAGRANGE,
        degree=0,
        shape=(2, 2),
        symmetry=False,
        positive=False,
        solve=Solve.ENERGY_LAGGING,
        owner=owner,
    )
    with pytest.raises(ValueError, match="symmetry=True"):
        LieTransported(
            unsym_indefinite, flux=[flux], chi_weighted=False, upwind_live=True
        )


def test_cfl_strain_rate_validation():
    params = TimesteppingParameters(cfl_strain_rate=0.5)
    assert params.cfl_strain_rate == 0.5
    for bad in (0.0, -0.1, 1.0, 1.2):
        with pytest.raises(ValueError, match="cfl_strain_rate"):
            TimesteppingParameters(cfl_strain_rate=bad)


@pytest.mark.parametrize(
    ("system_cls", "filename"),
    [
        (ModelB, "tips.yaml"),
        (ModelB, "tips_ovp.yaml"),
        (ModelB, "tips_test.yaml"),
        (PolymerizingB, "pips.yaml"),
        (PolymerizingB, "pips_coarse.yaml"),
        (PolymerizingB, "pips_ovp.yaml"),
        (PolymerizingB, "pips_volvox.yaml"),
    ],
)
def test_all_example_specs_read_strictly_with_cfl_strain_rate(system_cls, filename):
    parameters = read(system_cls.Parameters, EXAMPLES / filename)
    assert 0.0 < parameters.solver.timestepping.cfl_strain_rate < 1.0


def test_strain_rate_cfl_rotation_expansion_and_quadratic_compression():
    domain = dmesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    owner = _DummyOwner(domain)
    lie = _make_lie(owner)

    # Pure rigid rotation: L is skew-symmetric, D = 0 up to roundoff -> huge/no limit.
    owner.rates.v.interpolate(lambda x: np.vstack([-x[1], x[0]]))
    assert _bound(lie, "strain_rate").limit > 1.0e12

    # Pure expansion: D = diag(2, 3), lambda_min(D) = 2 > 0 -> no limit.
    owner.rates.v.interpolate(lambda x: np.vstack([2.0 * x[0], 3.0 * x[1]]))
    assert _bound(lie, "strain_rate").limit == float("inf")

    # Pure shear: v = (2 y, 0), D = [[0, 1], [1, 0]], lambda_min(D) = -1.
    owner.rates.v.interpolate(lambda x: np.vstack([2.0 * x[1], np.zeros_like(x[0])]))
    shear = _bound(lie, "strain_rate")
    assert shear.limit == pytest.approx(0.7, rel=1.0e-12)
    # Strict: the convexity condition assumes exactly this bound, so no
    # acceptance slack may take a step past it.
    assert shear.strict and shear.ceiling == shear.limit

    # Quadratic P2 velocity: v = (-x^2, 0) -> D_xx = -2 x, read where the scheme
    # evaluates G: at the bulk rule's points, the largest x among them.
    owner.rates.v.interpolate(lambda x: np.vstack([-(x[0] ** 2), np.zeros_like(x[0])]))
    points = quadrature_space(domain, 3).tabulate_dof_coordinates()
    expected = 0.7 / (2.0 * points[:, 0].max())
    assert _bound(lie, "strain_rate").limit == pytest.approx(expected, rel=1.0e-12)


def test_convexity_cfl_limit_matches_analytical_formula():
    domain = dmesh.create_unit_square(MPI.COMM_WORLD, 3, 3)
    owner = _DummyOwner(domain)
    # Set isotropic m_k = 2 I on every cell (basix symmetric 2x2: [m00, m01, m11]).
    owner.prev.moment.x.array.reshape(-1, 3)[:, 0] = 2.0
    owner.prev.moment.x.array.reshape(-1, 3)[:, 1] = 0.0
    owner.prev.moment.x.array.reshape(-1, 3)[:, 2] = 2.0
    owner.prev.theta.x.array[:] = 1.5

    eta_rho = fem.Constant(domain, np.float64(0.05))
    lie = _make_lie(owner, shear_modulus=owner.prev.theta, viscosity=eta_rho)

    cfl_sr = 0.5  # (1 - 0.5)^(-2) = 4.0 -> deficit = 1.5 * 4.0 - 2.0 = 4.0
    owner.solver_parameters.timestepping = TimesteppingParameters(
        cfl_strain_rate=cfl_sr
    )
    expected = 0.05 / (1.5 / (1.0 - cfl_sr) ** 2 - 2.0)
    convexity = _bound(lie, "convexity")
    assert convexity.limit == pytest.approx(expected, rel=1.0e-12)
    assert convexity.strict

    # When lambda_min(m) >= theta / (1 - c)^2, deficit <= 0 -> infinite bound.
    owner.prev.theta.x.array[:] = 0.4  # 0.4 * 4 = 1.6 <= 2.0
    assert _bound(lie, "convexity").limit == float("inf")

    # A shear modulus with no viscosity admits no step at rest, and is refused.
    with pytest.raises(ValueError, match="no viscosity"):
        _make_lie(owner, shear_modulus=owner.prev.theta)
    # As is a viscosity that vanishes somewhere the bound is read.
    x = ufl.SpatialCoordinate(domain)
    lie_vanishing = _make_lie(
        owner, shear_modulus=owner.prev.theta, viscosity=ufl.min_value(x[0] - 0.5, 1.0)
    )
    with pytest.raises(ValueError, match="not positive"):
        _bound(lie_vanishing, "convexity")


def _single_cell_p2_convexity_limit(
    domain: dmesh.Mesh, quadrature_degree: int, y_expr, deficit_expr
) -> float:
    """Exact largest ``dt`` making ``int_K (Y - dt D) |grad u|^2 dx >= 0`` for
    every scalar ``u in P2(K)``, computed directly by assembling the ``P2``
    stiffness matrices on a single-cell (or cell-local DG2) mesh."""

    dg2 = fem.functionspace(domain, (DISCONTINUOUS_LAGRANGE, 2))
    u = ufl.TrialFunction(dg2)
    v = ufl.TestFunction(dg2)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": quadrature_degree})
    a_mat = fem.assemble_matrix(fem.form(y_expr * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx))
    a_mat.scatter_reverse()
    b_mat = fem.assemble_matrix(
        fem.form(deficit_expr * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx)
    )
    b_mat.scatter_reverse()
    a_dense = a_mat.to_dense()
    b_dense = b_mat.to_dense()

    n_cells = domain.topology.index_map(domain.topology.dim).size_local
    dofmap = dg2.dofmap.list[:n_cells]
    best = float("inf")
    for cell_dofs in dofmap:
        a_k = a_dense[np.ix_(cell_dofs, cell_dofs)]
        b_k = b_dense[np.ix_(cell_dofs, cell_dofs)]
        # Project out the constant mode (nullspace of grad on P2(K)).
        ones = np.ones((len(cell_dofs), 1))
        basis, _ = np.linalg.qr(ones, mode="complete")
        proj = basis[:, 1:]
        a_red = proj.T @ a_k @ proj
        b_red = proj.T @ b_k @ proj
        alpha, q_mat = np.linalg.eigh(0.5 * (a_red + a_red.T))
        w_mat = q_mat / np.sqrt(alpha)[None, :]
        c_mat = w_mat.T @ b_red @ w_mat
        lam_max = float(np.linalg.eigvalsh(0.5 * (c_mat + c_mat.T))[-1])
        if lam_max > 0.0:
            best = min(best, 1.0 / lam_max)
    return best


@pytest.mark.parametrize(
    ("make_mesh", "quadrature_degree"),
    [
        (lambda: dmesh.create_unit_interval(MPI.COMM_WORLD, 3), 5),
        (lambda: dmesh.create_unit_square(MPI.COMM_WORLD, 2, 2), 3),
        (lambda: dmesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1), 4),
    ],
)
def test_convexity_matches_exact_p2_cell_integral_hessian(
    make_mesh, quadrature_degree
):
    """The tilde_M_K P1-integral convexity bound matches the exact discrete P2
    cell Hessian in 1D, 2D, and 3D, and sits strictly between the pointwise
    quadrature-point minimum and the (insufficient) cell average."""

    domain = make_mesh()
    owner = _DummyOwner(domain, quadrature_degree=quadrature_degree)
    dim = domain.geometry.dim
    # Isotropic m_k = 2 I in basix symmetric packing: diagonal entries are 2.
    m_space = owner.prev.moment.function_space
    identity_expr = fem.Expression(
        fem.Constant(domain, np.float64(2.0)) * ufl.Identity(dim),
        m_space.element.interpolation_points,
    )
    owner.prev.moment.interpolate(identity_expr)
    owner.prev.theta.x.array[:] = 1.5
    owner.solver_parameters.timestepping = TimesteppingParameters(cfl_strain_rate=0.5)

    x = ufl.SpatialCoordinate(domain)
    y_expr = 0.05 * (0.1 + 5.0 * x[0])
    lie = _make_lie(owner, shear_modulus=owner.prev.theta, viscosity=y_expr)
    limit = _bound(lie, "convexity").limit

    # Exact cell-local P2 stiffness generalized eigenvalue matches to machine precision.
    deficit_expr = owner.prev.theta / 0.5**2 - ufl.as_ufl(2.0)
    exact_p2 = _single_cell_p2_convexity_limit(
        domain, quadrature_degree, y_expr, deficit_expr
    )
    assert limit == pytest.approx(exact_p2, rel=1.0e-12)

    # Strictly looser than the pointwise quadrature minimum, strictly tighter
    # than the cell average.
    q_space = quadrature_space(domain, quadrature_degree)
    y_q = fem.Function(q_space)
    y_q.interpolate(fem.Expression(y_expr, q_space.element.interpolation_points))
    pointwise = float(y_q.x.array.min()) / 4.0

    dg0 = fem.functionspace(domain, (DISCONTINUOUS_LAGRANGE, 0))
    dx = owner.solver_parameters.get_mesh_dx()
    t0 = ufl.TestFunction(dg0)
    cell_avg = float(
        (assemble_nodal_values(y_expr * t0 * dx) / assemble_nodal_values(t0 * dx)).min()
    ) / 4.0
    assert pointwise < limit < cell_avg


def test_convexity_1d_ramp_matches_analytical_legendre_root():
    """On [0, 1] with Y(x) = x, min_{h in P1} int x h^2 / int h^2 = 1/2 - 1/(2 sqrt 3)."""

    domain = dmesh.create_unit_interval(MPI.COMM_WORLD, 1)
    owner = _DummyOwner(domain, quadrature_degree=5)
    owner.prev.moment.x.array[:] = 2.0
    owner.prev.theta.x.array[:] = 1.5
    owner.solver_parameters.timestepping = TimesteppingParameters(cfl_strain_rate=0.5)
    x = ufl.SpatialCoordinate(domain)
    lie = _make_lie(owner, shear_modulus=owner.prev.theta, viscosity=x[0])
    expected = (0.5 - 1.0 / (2.0 * np.sqrt(3.0))) / 4.0
    assert _bound(lie, "convexity").limit == pytest.approx(expected, rel=1.0e-12)


def test_convexity_with_a_deficit_varying_in_the_cell_matches_exact_p2_hessian():
    """When theta or chi_eps lambda_min(M_k) varies inside a cell, the condition
    is the pencil A - dt B >= 0 of the two Gram matrices, and its largest step is
    still the exact P2 cell Hessian's; the deficit at its largest would fall
    short of it."""

    domain = dmesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    owner = _DummyOwner(domain, quadrature_degree=3)
    x = ufl.SpatialCoordinate(domain)
    chi_expr = 0.05 + 0.95 * x[0]
    owner.diffuse_domain = SimpleNamespace(
        uniform=False,
        chi_eps=chi_expr,
        chi_eps_analytic_ufl=lambda: chi_expr,
    )
    owner.prev.moment.x.array.reshape(-1, 3)[:, [0, 2]] = 2.0
    owner.solver_parameters.timestepping = TimesteppingParameters(cfl_strain_rate=0.5)

    y_expr = 0.05 * chi_expr * (1.0 + x[1])
    x_expr = chi_expr * (1.0 + 0.8 * x[0])
    lie = _make_lie(owner, chi_weighted=True, shear_modulus=x_expr, viscosity=y_expr)
    limit = _bound(lie, "convexity").limit
    deficit_expr = x_expr / 0.5**2 - chi_expr * 2.0
    exact_p2 = _single_cell_p2_convexity_limit(domain, 3, y_expr, deficit_expr)
    assert limit == pytest.approx(exact_p2, rel=1.0e-12)

    q_space = quadrature_space(domain, 3)
    values = {}
    for name, expr in (("y", y_expr), ("deficit", deficit_expr)):
        function = fem.Function(q_space)
        function.interpolate(fem.Expression(expr, q_space.element.interpolation_points))
        values[name] = function.x.array[q_space.dofmap.list]
    gram = np.tensordot(values["y"], lie.gradient_gram_basis(), axes=1)
    worst_case = np.min(np.linalg.eigvalsh(gram)[:, 0] / values["deficit"].max(axis=1))
    assert worst_case < limit


def test_convexity_refuses_negative_quadrature_weight_in_3d():
    """Basix's degree-3 tetrahedral rule has a negative centroid weight (-2/15),
    which breaks discrete-form convexity sufficiency."""

    domain = dmesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    owner = _DummyOwner(domain, quadrature_degree=3)
    owner.prev.theta.x.array[:] = 1.0
    lie = _make_lie(
        owner,
        shear_modulus=owner.prev.theta,
        viscosity=fem.Constant(domain, np.float64(0.1)),
    )
    with pytest.raises(ValueError, match="non-positive weight"):
        _bound(lie, "convexity")


@pytest.mark.parametrize("curved", [False, True])
def test_convexity_refuses_cells_that_are_not_affine(curved):
    """A quadrilateral's bilinear map and a curved triangle's quadratic one both
    vary the Jacobian across the cell, so one Gram basis no longer serves."""

    if curved:
        nodes = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.6], [0.0, 0.5], [0.5, 0.0]]
        )
        domain = dmesh.create_mesh(
            MPI.COMM_WORLD,
            np.array([[0, 1, 2, 3, 4, 5]], dtype=np.int64),
            ufl.Mesh(basix_element("Lagrange", "triangle", 2, shape=(2,))),
            nodes,
        )
    else:
        domain = dmesh.create_unit_square(
            MPI.COMM_WORLD, 1, 1, cell_type=dmesh.CellType.quadrilateral
        )
    owner = _DummyOwner(domain)
    lie = _make_lie(
        owner,
        shear_modulus=owner.prev.theta,
        viscosity=fem.Constant(domain, np.float64(0.1)),
    )
    with pytest.raises(ValueError, match="not affine"):
        lie.gradient_gram_basis()


def _random_fourier_velocity(rng: np.random.Generator, modes: int = 3):
    """A random smooth velocity: a few Fourier modes with random wave vectors,
    phases and vector amplitudes, so compression, shear and rotation all appear
    in every direction and nothing vanishes on the boundary."""

    waves = rng.integers(-3, 4, size=(modes, 2))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=modes)
    amplitudes = rng.normal(size=(modes, 2))

    def velocity(x):
        total = np.zeros((2, x.shape[1]))
        for k, phase, a in zip(waves, phases, amplitudes):
            argument = 2.0 * np.pi * (k[0] * x[0] + k[1] * x[1]) + phase
            total += a[:, None] * np.sin(argument)
        return total

    return velocity


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lie_transport_preserves_psd_and_conserves_strain_energy(seed):
    """Several steps at the kinematic transport bound under a random velocity.

    The bound alone keeps the step in the cone: the congruence is positive
    semidefinite for any ``G``, so the strain-rate condition is not needed for
    positivity, and at these steps ``dt |grad v|`` is of order one. A rank-one
    tensor in every cell makes ``lambda_min = 0`` the test, which advecting
    ``M_k`` and stretching it after, or reading ``G M_k G^T`` on the facets, fails.
    """

    domain = dmesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    owner = _DummyOwner(domain)
    lie = _make_lie(owner)
    rng = np.random.default_rng(seed)
    _set_rank_one_moment(owner, rng)
    velocity = _random_fourier_velocity(rng)
    owner.rates.v.interpolate(velocity)
    owner.prev.v.interpolate(velocity)

    dt_live = owner.solver_parameters.dt_live
    dx = owner.solver_parameters.get_mesh_dx()
    L = ufl.grad(owner.rates.v)
    G = ufl.Identity(2) + dt_live * L
    m_prev, m_next = owner.prev.moment, owner.next.moment
    # The kinematic bound does not depend on the tensor or the step, so a step
    # short enough to change nothing reads it.
    dt_live.value = 1.0e-9
    lie.solve()
    ceiling = _bound(lie, "transport").ceiling
    assert np.isfinite(ceiling) and ceiling > 0.0
    # Far from a small deformation: dt |lambda_min(D)| at the bound.
    assert 0.7 * ceiling / _bound(lie, "strain_rate").limit > 0.3

    for _ in range(4):
        dt_live.value = 0.99 * ceiling
        lie.solve()
        assert _bound(lie, "transport").ceiling == pytest.approx(ceiling, rel=1.0e-10)

        # GMGt_avg is the cell average of G M_k G^T.
        ones = fem.Function(m_next.function_space)
        ones.x.array[:] = 1.0
        test = ufl.TestFunction(m_next.function_space)
        congruence = ufl.dot(G, ufl.dot(m_prev, G.T))
        average = assemble_nodal_values(
            ufl.inner(congruence, test) * dx
        ) / assemble_nodal_values(ufl.inner(ones, test) * dx)
        assert np.allclose(lie.GMGt_avg.x.array, average, rtol=1.0e-12, atol=1.0e-12)

        # Positive semidefinite in every cell, to roundoff of the largest entry.
        scale = np.abs(m_next.x.array).max()
        assert lie.floor_value() >= -1.0e-13 * scale

        # int (1/2) tr(m_{k+1} - m_k) = int (1/2) m_k : (G^T G - I), the
        # increment of the owner's energy.
        released = assemble_scalar(0.5 * ufl.tr(m_next - m_prev) * dx)
        increment = assemble_scalar(
            (
                dt_live * ufl.inner(m_prev, L)
                + 0.5 * dt_live**2 * ufl.inner(m_prev, ufl.dot(L.T, L))
            )
            * dx
        )
        assert released == pytest.approx(increment, rel=1.0e-11, abs=1.0e-14 * scale)

        m_prev.x.array[:] = m_next.x.array
        m_prev.x.scatter_forward()


def test_polymerizing_b_step_with_upgraded_gel_stress_and_lie_transport(tmp_path):
    """End-to-end check on a tiny uniform-domain PolymerizingB system."""

    geometry = tmp_path / "empty_geometry.py"
    geometry.write_text(
        "from ovpsolver.mesh import disk\n"
        "def outer_domain(rng_seed):\n"
        "    return disk(radius=0.5)\n"
        "def signed_distance_functions(rng_seed, x, eps):\n"
        "    return []\n"
    )
    spec_text = (EXAMPLES / "pips_coarse.yaml").read_text()
    import yaml

    doc = yaml.safe_load(spec_text)
    doc["solver"]["diffuse_domain"]["geometry"] = str(geometry)
    doc["solver"]["diffuse_domain"]["mesh_h"] = 0.15
    doc["solver"]["diffuse_domain"]["save"] = []
    doc["solver"]["timestepping"]["n_steps"] = 2
    doc["solver"]["timestepping"]["dt"] = 1.0e-3
    doc["solver"]["timestepping"]["warm_start_dt"] = 1.0e-3
    doc["solver"]["timestepping"]["min_dt"] = 1.0e-6
    doc["solver"]["save"]["path"] = str(tmp_path / "out")
    doc["system"]["initial_phase_noise_sigma"] = 0.05
    doc["system"]["phase_fields"]["polymerizing"][0]["crosslinking_rate"] = 15.0
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(doc))

    params = read(PolymerizingB.Parameters, spec_path)
    system = params.build()
    solver = PhaseFieldSolver(system, params.solver.timestepping)

    # No-motion check: gel_stress_power vanishes identically at v_g = 0.
    protein = system.phase_fields[1]
    assert assemble_scalar(protein.gel_stress_power()) == 0.0

    # Advance two macro steps (crosslinking + rate solve + Lie transport + CFL checks).
    advanced_1 = solver.step()
    advanced_2 = solver.step()
    assert advanced_1 > 0.0
    assert advanced_2 > 0.0

    # Verify the static block remains symmetric with the logarithmic gel stress power.
    from ovpsolver.solver.utils import relative_asymmetry

    # Read off the Jacobian, so that it is checked whichever way the spec solves.
    problem = solver.rate_problem
    static = dict(solver.fieldsplit_index_sets(problem))["static"]
    static_mat = problem.A.createSubMatrix(static, static)
    assert relative_asymmetry(static_mat) < 1.0e-12

    # Verify the gel strain moment is non-trivial, strictly PSD, and exposes all 3 bounds.
    lie_vars = [v for v in solver.built.transported if isinstance(v, LieTransported)]
    assert len(lie_vars) == 1
    bounds = lie_vars[0].step_bounds()
    assert [b.label for b in bounds] == [
        "protein.gel_strain_moment:transport",
        "protein.gel_strain_moment:strain_rate",
        "protein.gel_strain_moment:convexity",
    ]
    assert [b.strict for b in bounds] == [False, True, True]
    assert lie_vars[0].floor_value() >= -1.0e-12
    assert np.max(protein.next.gel_strain_moment.x.array) > 0.0
