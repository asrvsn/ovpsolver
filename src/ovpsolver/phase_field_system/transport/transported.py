"""What an element owner advects, and the rows that move it.

:class:`Transported` is one advected variable: a phase's own ``phi``, or any of
the internal states something carries -- a crosslink concentration, the moments
of a degree-of-polymerization distribution, the elastic state of a gel network,
the locking modulus between two of them. One type for all of them lets the rows
be a loop rather than a block per variable.

A variable is declared once, as a :class:`~ovpsolver.fem.elements.StateElement`,
whose spec already knows its name, its test function, its degree, and --
through :class:`~ovpsolver.fem.elements.Solve` -- whether the free energy sees
its ``k+1`` value. :class:`Transported` holds the spec and adds what the element
cannot know: which velocities carry the variable, and whether it is a density of
the free fluid or an intrinsic property of a phase.

The transport row
-----------------
Every variable has one, stating its conservation law: by default the law its
flux list states. A variable whose evolution is not of that form overrides
:meth:`Transported.transport_residual` -- an objective rate of a tensorial state
has no useful closure to declare. An override owes the shape of every state
update of the scheme: explicit in the state, so its own next value appears in
the accumulation and nowhere else, and some route by which the work it does
against the energy reaches the velocity rows. Couplings across components or
cells are free as long as they read the lagged value. A live variable's row is
part of the rate problem and must also be affine in the rates, or that problem
stops being convex; a lagging one is solved once the rates are numbers and need
not be (the Lie stretching is quadratic in the velocity).

A lagging variable is solved by its own :meth:`Transported.solve`, cell by cell
and with no matrix, which is where what its row owes is checked.
:func:`transport_step` collects them and checks what no single row can: that
none reads another's next value.

Every variable is cell-constant, so the row has one rule: the cell-wise
divergence theorem against a single-valued upwind facet flux. A cell-constant
variable under an upwind flux is monotone under a step bound, which a nodal one
is not under any; a nodal variable is refused
(:meth:`Transported._require_cell_constant`).

The energy row
--------------
What moving the variable does to the free energy. Only
:attr:`~ovpsolver.fem.elements.Solve.ENERGY_LIVE` variables have one, and they
are exactly the ones the rate solve carries. It uses the same facet rule, a
potential of cell-constant states being cell-constant too, which
:func:`~ovpsolver.phase_field_system.energy.require_facet_potential` checks.

Both rows pair against the same facet numbers, and so does the pressure
(:meth:`~ovpsolver.phase_field_system.PhaseFieldSystem.compression_penalty`), so
the flux that leaves one cell enters its neighbour by construction and the phase
sum in each cell changes by exactly the compression the dilatational viscosity
permits, whatever each piece's selector chose.

The rows differ at ``Sigma``. The transport row *substitutes* the imposed normal
flux, so the influx it accumulates is exactly the spec's number. The energy row
*integrates* the live one, because the velocity row has to feel the energy that
influx releases and a prescribed number is not differentiable in the velocity.
The outer boundary constraint makes the two agree wherever it is satisfied.

Positivity is the part that cannot be declared. The facet rule preserves it only
under a step bound, which depends on the solved velocities:
:meth:`Transported.step_bounds` is assembled *after* the rate solve and tells the
driver whether the step it just took was admissible.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import basix.ufl
import numpy as np
import ufl
from dolfinx import fem
from ufl.algorithms import expand_derivatives

from ...diffuse_domain.domain import quadrature_space
from ...fem.elements import ElementDomain, Solve, StateElement
from ...fem.elements.dg0 import (
    DISCONTINUOUS_LAGRANGE,
    dg0_outflow,
    dg0_upwind_ibp,
    positive_part,
)
from ...fem.reduce import (
    assemble_nodal_values,
    global_all,
    global_max,
    global_min,
    owned_dofs,
    owned_values_per_cell,
)
from ...fem.save.element import interpolation_expression
from ...solver.utils import SolveDiverged, largest_nonnegative_steps
from ..energy import require_facet_potential

if TYPE_CHECKING:
    from ufl.core.expr import Expr

    from ...diffuse_domain import DiffuseDomain
    from ...fem.elements import ElementOwner
    from ...solver.parameters import SolverParameters
    from ..energy import EnergyDensity
    from .flux import Flux


@dataclass(frozen=True)
class StepBound:
    """One condition a transported variable puts on the step, read after a rate solve.

    Every condition of the scheme is ``held - dt lost >= 0`` at every sample
    point, with both sides numbers once the rates are solved
    (:meth:`Transported.step_bound`), so each admits one largest step.

    ``ceiling`` is that step, past which the guarantee the condition stands for
    -- positivity, an invertible step deformation, a convex rate problem -- is
    lost. ``safety`` is the fraction of it to propose, :attr:`limit`. A
    condition with no safety factor is :attr:`strict`, and whatever the driver
    does to absorb a bound moving between steps stays below its ceiling all the
    same.

    ``variable`` and ``criterion`` say whose condition it is and which, for the
    log.
    """

    ceiling: float
    variable: str
    criterion: str
    safety: float = 1.0

    @property
    def limit(self) -> float:
        """The step to propose."""

        return self.safety * self.ceiling

    @property
    def label(self) -> str:
        """``variable:criterion``, one token so the log stays ``key=value``."""

        return f"{self.variable}:{self.criterion}"

    @property
    def strict(self) -> bool:
        """Read off the declaration rather than the numbers, which cannot tell
        at a ceiling of zero or infinity."""

        return self.safety >= 1.0


def injected(pieces: Iterable["Flux"], *, boundary: bool = False) -> "Expr":
    """Everything the pieces put into the variable, on one of the two surfaces.

    A flag rather than a sum, because the two are integrated differently: the
    inclusion injection is a flux per unit volume and belongs under ``dx``;
    ``boundary=True`` gives the flux per unit area through ``Sigma``, which
    belongs under ``ds``.

    A piece that injects nothing says so with a scalar zero whatever the shape of
    the variable, so absent terms are dropped rather than added: only the sol
    carries influx, and the variable it feeds may be a vector of gelation bins.
    """

    total = None
    for piece in pieces:
        term = ufl.as_ufl(
            piece.boundary_flux if boundary else piece.surface_flux
        )
        if _is_zero(term):
            continue
        total = term if total is None else total + term
    return ufl.as_ufl(0.0) if total is None else total


@dataclass(frozen=True)
class Transported:
    """A variable advected by the velocities of the owner that declares it.

    Parameters
    ----------
    element : the variable's own declaration, through which everything else is
        reached. Its :class:`~ovpsolver.fem.elements.Solve` says whether the
        energy sees the ``k+1`` value, and so whether the rate solve carries it;
        its owner -- usually a phase field, sometimes a coupling -- supplies the
        two time levels, the test function, the mesh and the diffuse domain.
    flux : the pieces of ``sum_alpha v_alpha rho_alpha``, with their injection.
        Required of a live variable, whose energy row pairs each piece against
        the potential. A lagging variable may leave it empty and override
        :meth:`transport_residual` instead.
    upwind_live : whether the facet rule reads the *solved* velocity's sign to
        pick the upwind cell, rather than the lagged one. Only for an
        ``ENERGY_LAGGING`` variable, whose row is assembled after the rate solve,
        when the sign is a number and the row still linear in its own unknown; a
        live variable's rate residual would stop being affine in the rate.

        What it buys is the step bound. A lagged selector that disagrees with the
        live velocity takes the density from the *downstream* cell, which is
        monotone at no step at all, and the bound shortens the step to match. A
        self-carrying field read genuinely upwind has ``rho_up = rho_K`` on every
        outflow facet, so the density cancels against the cell's own content and
        the bound is the kinematic ``|K| / sum_F (v.n)^+``.

        Off by default: a lagging variable that live variables are *functions of*
        has to share their selector, or the relation does not survive transport.
        The generating function is the case in point -- its moments are live,
        ``u_bar = u . widths`` exactly, and that holds after a step only because
        advection is linear in the density and both read the same sign.
    chi_weighted : whether the variable is a density of the free fluid, whose
        accumulation and flux carry ``chi_eps``, or an intrinsic property of a
        phase, which does not. A gel's elastic moments are already resolved in
        ``chi_eps``-weighted form and so set this false.
    """

    element: StateElement
    flux: Sequence["Flux"] = field(default=())
    upwind_live: bool = False
    chi_weighted: bool = True
    _assembled: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.element.solve is Solve.NONE:
            raise ValueError(
                f"{self.name!r} is transported, so some solve has to determine "
                "its next value; declare its element ENERGY_LIVE or ENERGY_LAGGING"
            )
        if self.energy_live and not self.flux:
            raise ValueError(
                f"{self.name!r} is ENERGY_LIVE, so its energy row pairs the "
                "potential against each velocity's density and it must declare "
                "flux pieces; a variable with a law of its own has to be lagging"
            )
        states_its_own_law = (
            type(self).transport_residual is not Transported.transport_residual
        )
        if not self.flux and not states_its_own_law:
            raise ValueError(
                f"{self.name!r} declares no flux pieces and does not override "
                "transport_residual, so nothing determines its next value"
            )
        if self.upwind_live and self.energy_live:
            raise ValueError(
                f"{self.name!r} is ENERGY_LIVE and asks for a live upwind "
                "selector, which would put sign(v_{k+1}.n) in the rate residual "
                "and cost it the affineness in the rate the convex split needs. "
                "A live selector is only available to a row assembled after the "
                "rate solve; declare the element ENERGY_LAGGING or leave the "
                "selector lagged"
            )
        if self.positive:
            # Validate positive tensor requirements (square, symmetry=True) at
            # declaration time rather than after the first rate solve.
            _ = self._is_square_tensor

    ## Everything the element and the owner already know

    @property
    def owner(self) -> "ElementOwner":
        return self.element.owner

    @property
    def name(self) -> str:
        return self.element.name

    @property
    def label(self) -> str:
        """Qualified by owner, since two phases declare a ``phi`` each."""

        return self.element.label

    @property
    def energy_live(self) -> bool:
        """Whether the energy sees the ``k+1`` value, so the rate solve carries it."""

        return self.element.solve is Solve.ENERGY_LIVE

    @property
    def cell_constant(self) -> bool:
        """Whether the variable's own row admits the cell-wise facet rule.

        True of everything the mixture declares, and checked rather than assumed
        because an element is a declaration a subclass writes.
        """

        return self.element.degree == 0

    @property
    def next_value(self) -> "Expr":
        return self.element.function("next")

    @property
    def prev_value(self) -> "Expr":
        return self.element.function("prev")

    @property
    def next_handle(self) -> "Expr":
        """The wrapper an energy term is differentiated against, at ``k+1``."""

        return self.owner.variable(self.name, time_level="next")

    @property
    def prev_handle(self) -> "Expr":
        return self.owner.variable(self.name, time_level="prev")

    @property
    def test(self) -> "Expr":
        return self.element.test

    @property
    def solver_parameters(self) -> "SolverParameters":
        return self.owner.solver_parameters

    @property
    def domain(self) -> "DiffuseDomain":
        return self.owner.diffuse_domain

    ## Rows

    def upwind(self, *, boundary: bool = False) -> list[tuple["Expr", "Expr", "Expr"]]:
        """This variable's flux as ``(selector, carrier, density)`` facet triples.

        Every row that reads this variable across a facet reads it from here. The
        transport row, the energy rate and the mixture's saturation constraint
        are separate residuals against separate test functions, and the scheme's
        exactness rests on all three pairing against the *same* facet number. A
        caller that could choose the triple could choose differently in one of
        them, which is easy to introduce and hard to see.

        So none of the three is a parameter. The carrier is always the live
        velocity, since a lagged one would make the flux explicit and cost the
        step its no-motion property. The weight is the variable's own: the
        analytic indicator for a density of the free fluid, nothing for an
        intrinsic property of a phase. The selector is :attr:`upwind_live`,
        decided at the declaration.

        ``boundary`` drops the weight, for the one term that lives on ``Sigma``:
        ``chi_eps`` is approximately one there, the inclusions being interior,
        and taking it as one keeps a quadrature-element coefficient, which has
        no facet value, off ``ds``.
        """

        weight = 1.0 if boundary else self._chi(self.domain.chi_eps_analytic_ufl())
        return [
            (
                # Only the sign is read, so this chooses which cell's density
                # crosses the facet and nothing else.
                piece.live_velocity if self.upwind_live else piece.lagged_velocity,
                piece.live_velocity,
                weight * piece.lagged_density,
            )
            for piece in self.flux
        ]

    def transport_residual(self) -> ufl.Form:
        """``F(chi rho) + div(chi sum_a v_a rho_a) = sum_a s_a`` over one step.

        Accumulation implicit, flux explicit in the density and live in the
        velocity: that combination makes the row a positivity-preserving
        transport under a step bound rather than an unconditionally stable but
        sign-indefinite one. The divergence is the cell-wise theorem against a
        single-valued upwind facet flux.

        The flux through ``Sigma`` is *substituted*, not integrated. Each
        velocity's normal flux there is pinned to its imposed value by the outer
        boundary constraint, so the row carries the injection directly and would
        count it twice if it also integrated the flux.

        Override to state a law this does not cover. That is the one place in the
        declaration layer where a residual is written by hand.
        """

        solver_parameters = self.solver_parameters
        domain = self.domain
        dt = solver_parameters.dt_live
        dx = solver_parameters.get_mesh_dx()
        ds = solver_parameters.get_mesh_ds()

        self._require_cell_constant()
        weight = self._chi(domain.chi_eps)
        residual = (
            ufl.inner(
                weight * self.next_value - weight * self.prev_value, self.test
            )
            * dx
            # The accumulation weight is the quadrature field, since the cell term
            # can have it; the facet weight is the same indicator as an expression,
            # since a facet term cannot. Two evaluations of one analytic function,
            # differing by a quadrature rule rather than by an interpolation.
            + dt
            * dg0_upwind_ibp(
                solver_parameters,
                self.test,
                self.upwind(),
            )
        )
        # A variable with no injection declares a scalar zero whatever its shape,
        # so pair only what is actually there.
        source = injected(self.flux)
        if not _is_zero(source):
            residual -= dt * ufl.inner(source, self.test) * dx
        boundary_flux = injected(self.flux, boundary=True)
        if not _is_zero(boundary_flux):
            residual -= dt * ufl.inner(boundary_flux, self.test) * ds
        return residual

    def energy_rate(self, terms: Iterable["EnergyDensity"]) -> ufl.Form:
        """``-int mu div J`` for this variable, in the live velocities.

        A term of the Rayleighian, not a row: it is linear in every velocity it
        carries, so differentiating it puts this variable's share of the release
        into each of those velocities' rows without naming them.

        Unlike :meth:`transport_residual` this *integrates* the flux through
        ``Sigma``, because only the integrated form is differentiable in the
        velocity and the velocity row has to feel the energy an influx releases.
        Each velocity's multiplier on ``Sigma`` pins the two together at the
        solution.

        Nothing for a lagging variable, which is refused if the free energy
        depends on its next value.
        """

        solver_parameters = self.solver_parameters
        domain = self.domain
        rate = ufl.as_ufl(0.0) * solver_parameters.get_mesh_dx()
        potential = potential_of(terms, self, domain=ElementDomain.BULK)
        if not self.energy_live:
            if not _is_zero(potential):
                raise ValueError(
                    f"{self.name!r} is ENERGY_LAGGING but the free energy depends "
                    "on its next value, so the rate solve would be stationary for "
                    "an energy the transport step only delivers afterwards; declare "
                    "the element live or write the term at the lagged level"
                )
            return rate

        require_facet_potential(potential)
        return rate - dg0_upwind_ibp(
            solver_parameters,
            potential,
            self.upwind(),
            boundary_flux_pieces=self.upwind(boundary=True),
        )

    ## The transport step

    def solve(self) -> None:
        """Take this lagging variable across the step whose rates were just solved.

        Exactly, in one update. With the rates known, the row, explicit in the
        state, has only this variable's next value left to find, and it enters
        through the accumulation alone. So the row is affine in it, its
        derivative is a mass, and for a cell-constant variable that mass is
        diagonal -- each component in each cell against its own test function,
        the coupling across the gelation coordinate belonging to the irreversible
        step. The update

            x <- x - F(x) / diag(M)

        therefore lands on the solution from any ``x``, with ``F`` the row at the
        current value and ``diag(M)`` the mass's action on ones. No matrix is
        built: assembled, the mass of a blocked element stores every component of
        a cell against every other -- 4096 entries a cell for the sixty-four-bin
        generating function, of which 64 are nonzero.

        A mass that vanishes in some cell leaves the value there undetermined,
        which is a declaration or a geometry rather than a step size, so it stops
        the run. A non-finite value is a failed solve, retried smaller like any
        other.
        """

        residual, mass, _ = self.transport_forms()
        comm = self.solver_parameters.dolfinx_mesh.comm
        function = self.element.function("next")
        owned = owned_dofs(function.function_space)
        diagonal = assemble_nodal_values(mass)[:owned]
        if not global_all(comm, np.all(np.isfinite(diagonal) & (diagonal != 0.0))):
            raise RuntimeError(
                f"the accumulation of {self.label!r} vanishes or is not finite in "
                "some cell, so its row does not determine its next value there"
            )
        values = function.x.array
        values[:owned] -= assemble_nodal_values(residual)[:owned] / diagonal
        if not global_all(comm, np.all(np.isfinite(values[:owned]))):
            raise SolveDiverged(
                f"the transport step of {self.label!r} produced a non-finite value",
                cause="transport",
            )
        function.x.scatter_forward()

    def transport_forms(self) -> tuple[fem.Form, fem.Form, fem.Function]:
        """The row, and its mass's action on ones, compiled once and checked.

        What :meth:`solve` assembles, and where its exactness is established,
        since a row that broke it would be solved wrongly rather than slowly:

        * the variable is lagging; a live one is solved with the rates;
        * the row is affine in its own next value, which the second derivative
          vanishing says symbolically;
        * that value enters through a diagonal mass and nowhere else, which the
          mass's action on a random vector matching its diagonal times that
          vector says to roundoff -- of the largest entry, not of each, since the
          indicator's floor can put entries many decades below the rest.

        These rule out a state whose own law is implicit: a diffusion of it at
        ``k+1``, a reaction among its components inside this step rather than in
        the irreversible one, a consistent mass on a continuous element.

        The third entry is the vector of ones the mass form reads, which has to
        live as long as the form does.
        """

        cached = self._assembled.get("transport_forms")
        if cached is not None:
            return cached
        if self.energy_live:
            raise ValueError(
                f"{self.label!r} is ENERGY_LIVE, so the rate problem solves its row "
                "together with the rates; only a lagging variable is solved by the "
                "transport step"
            )

        row = self.transport_residual()
        unknown = self.element.function("next")
        mass = ufl.derivative(row, unknown)
        if not expand_derivatives(ufl.derivative(mass, unknown)).empty():
            raise ValueError(
                f"the transport row of {self.label!r} is not affine in its own next "
                "value, so no single update solves it"
            )
        space = unknown.function_space
        ones = fem.Function(space)
        ones.x.array[:] = 1.0
        forms = (fem.form(row), fem.form(ufl.action(mass, ones)), ones)

        probe = fem.Function(space)
        probe.x.array[:] = np.random.default_rng(0).uniform(
            1.0, 2.0, probe.x.array.size
        )
        probe.x.scatter_forward()
        owned = owned_dofs(space)
        applied = assemble_nodal_values(fem.form(ufl.action(mass, probe)))[:owned]
        expected = assemble_nodal_values(forms[1])[:owned] * probe.x.array[:owned]
        comm = self.solver_parameters.dolfinx_mesh.comm
        error = global_max(comm, np.abs(applied - expected).max(initial=0.0))
        if error > 1.0e-10 * global_max(comm, np.abs(expected).max(initial=0.0)):
            raise ValueError(
                f"the transport row of {self.label!r} is not its accumulation "
                "against a lagged flux: its own next value enters the row somewhere "
                "other than a diagonal mass, so the transport step cannot solve it "
                "cell by cell"
            )
        self._assembled["transport_forms"] = forms
        return forms

    ## Step bound

    def step_bounds(self) -> list[StepBound]:
        """Every condition this variable puts on the step just taken.

        Assembled from the *solved* velocities, so each is a verdict on the step
        just taken rather than a prediction: the driver compares the step it used
        against all of them and retries smaller if any fell short. The velocity
        that advects is an unknown of the very solve the step size bounds, so
        there is no other order.

        Here, the transport bound on :meth:`step_bound_forms`, proposed at
        ``cfl_positive_transport`` of its ceiling; nothing for a variable with no
        positivity to lose. A subclass with further conditions extends the list.
        """

        self._require_cell_constant()
        forms = self._assembled.get("step_bound_forms")
        if forms is None:
            # Compiled once and kept: the bounds are evaluated at every attempt
            # of every step, and recompiling per attempt would cost more than
            # the solve they protect.
            forms = tuple(fem.form(form) for form in self.step_bound_forms())
            self._assembled["step_bound_forms"] = forms
        if not forms:
            return []
        content, outflow = forms
        owned = owned_dofs(content.function_spaces[0])
        return [
            self.step_bound(
                "transport",
                assemble_nodal_values(content)[:owned],
                assemble_nodal_values(outflow)[:owned],
                safety=self.solver_parameters.timestepping.cfl_positive_transport,
            )
        ]

    def step_bound(
        self,
        criterion: str,
        held: "np.ndarray | float",
        lost: "np.ndarray | float",
        *,
        safety: float = 1.0,
    ) -> StepBound:
        """The condition ``held - dt lost >= 0`` at every sample of every rank.

        The form every condition of the scheme takes, so the one place a
        condition becomes a :class:`StepBound`. ``safety`` is the fraction of the
        largest admissible step to propose; the default makes the condition
        strict.
        """

        times = largest_nonnegative_steps(held, lost)
        ceiling = global_min(
            self.solver_parameters.dolfinx_mesh.comm, times.min(initial=np.inf)
        )
        return StepBound(ceiling, self.label, criterion, float(safety))

    def step_bound_forms(self) -> tuple[ufl.Form, ...]:
        """What each cell holds, and the rate at which it stands to lose it.

        The two halves of the transport bound, against cell-constant test
        functions of the variable's shape: the upwind CFL condition, made fully
        sufficient. The row is explicit in the density and implicit only in the
        velocity, so a cell's next value is its content less what the facets
        take,

            rho^{k+1}_K = rho^k_K - (dt / int_K chi) sum_F Phi_F,

        and bounding ``dt`` by the content over ``sum_F max(Phi_F, 0)``, with the
        actual ``Phi_F`` from the helper the row uses, makes that non-negative
        with nothing else assumed. The neighbour-independent form of the
        condition takes each facet's *own* cell density instead, which is only
        partially sufficient: it leaves the off-diagonals to the lagged selector
        agreeing in sign with the live velocity. After the solve every
        neighbour's density is a number in hand, and the two bounds agree exactly
        on every facet where the selector was right.

        A *negative* source drains a cell without any flux doing it, so its
        positive part joins the outflow; an influx needs no bound. Content and
        outflow are per component, so a vector variable -- the binned generating
        function -- is bounded component by component, which is what its
        positivity means. Out of reach are a quantity defined as a difference of
        two rows and a tensor whose positivity is its spectrum; both are checked
        after the fact instead (:meth:`floor_value`).

        Empty for anything with no entrywise positivity to lose.
        """

        if not self.entrywise_positive:
            return ()
        solver_parameters = self.solver_parameters
        domain = self.domain
        test = ufl.TestFunction(self._dg0_space())

        content = (
            ufl.inner(self._chi(domain.chi_eps) * self.prev_value, test)
            * solver_parameters.get_mesh_dx()
        )

        # The flux the transport row applies, with the same lagged selector and
        # live magnitude.
        lost = dg0_outflow(
            self.upwind(),
            test,
            ufl.FacetNormal(solver_parameters.dolfinx_mesh),
            solver_parameters.get_mesh_dS(),
        )

        # Sources, where they drain rather than inject. The row carries these on
        # dx and ds respectively instead of integrating a boundary flux, so this is
        # where the bound has to meet them; an influx needs no bound, since adding
        # to a cell cannot empty it.
        for source, measure in (
            (injected(self.flux), solver_parameters.get_mesh_dx()),
            (injected(self.flux, boundary=True), solver_parameters.get_mesh_ds()),
        ):
            if not _is_zero(source):
                lost += ufl.inner(positive_part(-source), test) * measure
        return content, lost

    @property
    def positive(self) -> bool:
        """Whether this variable claims to be non-negative, per its element."""

        return self.element.positive

    @property
    def entrywise_positive(self) -> bool:
        """Whether non-negativity is a statement about the stored numbers.

        For a scalar or a vector it is, and the upwind outflow bound controls it
        directly. For a square tensor positivity is the semidefinite cone, which
        a bound on each entry's transport says nothing about: a rotation changes
        every entry of a PSD matrix and none of its spectrum. So a tensor is
        checked as positive but imposes no step of its own here; a subclass whose
        step makes some scalar of it sufficient bounds that in
        :meth:`step_bound_forms`.
        """

        return self.positive and len(self.element.shape) < 2

    ## Step verdict

    def floor_value(self) -> float:
        """The smallest value this variable takes, as its positivity means it.

        Entry by entry for a scalar or a vector, and eigenvalue by eigenvalue for
        a square tensor: a strain moment can hold a negative off-diagonal entry
        and still be positive semidefinite, and can hold none while having left
        the cone. Like :meth:`step_bounds`, a verdict on the state the step
        produced, which the driver decides whether to keep.
        """

        values = owned_values_per_cell(self.next_value)
        if self._is_square_tensor:
            values = np.linalg.eigvalsh(values)
        return global_min(
            self.solver_parameters.dolfinx_mesh.comm, values.min(initial=np.inf)
        )

    ## Private helpers

    def _require_cell_constant(self) -> None:
        """Refuse a nodal variable: both rules here are cell-constant ones.

        A nodal phase would need a lumped accumulation against a Galerkin flux,
        whose off-diagonals are of either sign, so no step bound makes it
        monotone and the positivity the solver checks for would have nothing
        behind it.
        """

        if not self.cell_constant:
            raise ValueError(
                f"{self.label!r} is transported but is not cell-constant. Every "
                "state of the mixture is DG0: the transport row is the cell-wise "
                "divergence theorem with an upwind facet flux, and its step "
                "bound is the outflow bound that rule makes exact. Declare the "
                "element family DG0 with degree 0, or write the row by hand by "
                "overriding transport_residual"
            )

    @property
    def _is_square_tensor(self) -> bool:
        """Whether positivity means the semidefinite cone, which is a statement
        about a symmetric tensor. So one has to be stored symmetric: each
        off-diagonal pair is then one unknown and the step cannot split it, and
        ``eigvalsh``, which reads one triangle, answers for the tensor itself."""

        shape = self.element.shape
        if len(shape) < 2:
            return False
        if len(shape) > 2 or shape[0] != shape[1]:
            raise NotImplementedError(
                f"{self.name!r} is declared positive with shape {shape}, and "
                f"non-negativity of anything but a scalar, a vector or a square "
                f"tensor is not defined here"
            )
        if not self.element.symmetry:
            raise ValueError(
                f"{self.name!r} is a positive square tensor stored without "
                "symmetry; declare its element symmetry=True"
            )
        return True

    def _dg0_space(self) -> fem.FunctionSpace:
        """DG0 of this variable's shape: where the step bound is assembled."""

        space = self._assembled.get("dg0_space")
        if space is None:
            mesh = self.solver_parameters.dolfinx_mesh
            space = fem.functionspace(
                mesh, (DISCONTINUOUS_LAGRANGE, 0, self.element.shape)
            )
            self._assembled["dg0_space"] = space
        return space

    def _chi(self, weight: "Expr") -> "Expr | float":
        return weight if self.chi_weighted else 1.0


@dataclass(frozen=True)
class LieTransported(Transported):
    """A symmetric tensor that its velocity stretches as well as carries.

    Over one step the material moves by ``X_{k+1} = X_k + dt v(X_k)``, whose
    deformation gradient is ``G = I + dt L`` with ``L = grad(v)``. What this
    carries is a tensor that the motion maps by congruence,

        M_{k+1} dX_{k+1} = G M_k G^T dX_k,

    the upper-convected transport of a symmetric tensor density, which in the
    limit is ``d_t M + div(v M) = L M + M L^T``. ``F S F^T dX_0`` maps this way
    for any reference tensor ``S``: the left Cauchy-Green tensor and any
    multiple of it, but also a population average of such and sums of them. A
    covariant tensor maps by ``G^{-T} M G^{-1}`` and is not this.

    The step is the congruence, cell-averaged, then advected upwind:

        GMGt_avg = <G M_k G^T>_K,   M_{k+1} = GMGt_avg - dt div(v GMGt_avg).

    The congruence is positive semidefinite for any ``G``, so its cell average
    is too, and under the kinematic outflow bound each cell's next value is a
    nonnegative combination of its own and its upwind neighbours' averages
    (:meth:`step_bound_forms`). The facet fluxes telescope, so
    ``int M_{k+1} = int G M_k G^T``: the increment of ``(1/2) int tr M`` that the
    owner's energy declares.

    That energy is the owner's to declare, as ``ENERGY_LAGGING`` requires. What
    this adds are the conditions under which the step's deformation is
    invertible and the owner's rate problem stays convex
    (:meth:`step_bounds`), for which it needs two numbers from the owner and no
    more: :attr:`shear_modulus` and :attr:`viscosity`.
    """

    #: ``theta``: the weight of ``-ln det G`` in the energy increment the owner
    #: declares, ``int [(1/2) M_k : (G^T G - I) - theta ln det G]``, whose first
    #: variation at rest is the stress ``M_k - theta I``. For a network of
    #: Gaussian chains, the shear modulus. ``None`` for an increment without the
    #: logarithm, which is convex in the velocity at any step.
    shear_modulus: "Expr | None" = None
    #: ``eta``: at every point of the bulk rule, a positive lower bound on the
    #: coefficient of ``(1/2) |grad v|^2`` in the owner's dissipation of
    #: :attr:`velocity`. Required with :attr:`shear_modulus`: the bound on the
    #: logarithm's curvature leaves the increment ``theta ((1 - c)^-2 - 1)``
    #: short at rest, and nothing else makes it up.
    viscosity: "Expr | None" = None

    ## Overrides

    def __post_init__(self) -> None:
        super().__post_init__()
        shape = self.element.shape
        if len(shape) != 2 or shape[0] != shape[1] or not self.element.symmetry:
            raise ValueError(
                f"{self.name!r} is LieTransported and must be a symmetric "
                f"square tensor (got shape={shape}, symmetry={self.element.symmetry}); "
                "declare its element symmetry=True"
            )
        if len(self.flux) != 1:
            raise ValueError(
                f"{self.name!r} is LieTransported and carried by "
                f"{len(self.flux)} flux pieces; G is the deformation of the one "
                "motion that carries it, so declare exactly one"
            )
        if self.shear_modulus is not None and self.viscosity is None:
            raise ValueError(
                f"{self.name!r} declares a shear modulus and no viscosity, under "
                "which no step keeps its owner's rate problem convex"
            )
        if not self.upwind_live:
            raise ValueError(
                f"{self.name!r} is LieTransported, whose step stays in the "
                "semidefinite cone under the kinematic outflow bound only if every "
                "outflow facet carries its own cell's GMGt_avg; declare "
                "upwind_live=True"
            )
        if not (
            _is_zero(injected(self.flux))
            and _is_zero(injected(self.flux, boundary=True))
        ):
            raise ValueError(
                f"{self.name!r} is LieTransported and declares an injection; what "
                "is injected has no deformation for G to act on, so give it to "
                "the irreversible step instead"
            )

    def upwind(self, *, boundary: bool = False) -> list[tuple["Expr", "Expr", "Expr"]]:
        """The one piece, carrying :attr:`GMGt_avg` on the live selector.

        The cell average rather than ``M_k``, which the step has already
        stretched, and rather than ``G M_k G^T`` itself: ``G`` of a degree-2
        velocity varies across a cell, so a facet value can exceed the cell's own
        and the outflow take more than the cell holds well inside the kinematic
        bound. So the piece's declared density is not read.
        """

        weight = 1.0 if boundary else self._chi(self.domain.chi_eps_analytic_ufl())
        return [(self.velocity, self.velocity, weight * self.GMGt_avg)]

    def transport_residual(self) -> ufl.Form:
        """``M_{k+1} - GMGt_avg + dt div_upwind(v GMGt_avg) = 0``.

        The base row with :attr:`GMGt_avg` in place of ``M_k``, in the
        accumulation and, through :meth:`upwind`, on the facets. The divergence
        is of the velocity against the facet normal, each component of the
        tensor carried as a scalar and tested against its own.
        """

        solver_parameters = self.solver_parameters
        self._require_cell_constant()
        accumulation = ufl.inner(
            self._chi(self.domain.chi_eps) * (self.next_value - self.GMGt_avg),
            self.test,
        )
        return accumulation * solver_parameters.get_mesh_dx() + (
            solver_parameters.dt_live
            * dg0_upwind_ibp(solver_parameters, self.test, self.upwind())
        )

    def solve(self) -> None:
        """Fill :attr:`GMGt_avg` from the rates just solved, then take the step.

        ``<G M_k G^T>_K`` is assembled whole and divided by the accumulation's
        own diagonal mass -- the ``chi``-weighted average for a ``chi``-weighted
        variable -- so that the row's ``int M_{k+1}`` is ``int G M_k G^T``
        exactly. Exact for a ``P2`` velocity: the integrand is of degree two,
        below the bulk rule's three. Materialized because UFL has no cell
        average, and the facets need the average's value, which only a
        cell-constant function has.

        Whole rather than as ``M_k`` plus an expanded increment: nothing
        subtracts ``M_k`` from the average again, so there is no cancellation
        to avoid, and adding ``M_k`` back would round to the same digits.

        Nothing is checked here. A vanishing accumulation or a non-finite
        integral leaves a non-finite value, which the step refuses.
        """

        # int_K chi G M_k G^T, one number per cell and component.
        integral = self._assembled.get("GMGt_integral")
        if integral is None:
            gradient = ufl.grad(self.velocity)
            G = (
                ufl.Identity(gradient.ufl_shape[0])
                + self.solver_parameters.dt_live * gradient
            )
            integral = fem.form(
                ufl.inner(
                    self._chi(self.domain.chi_eps)
                    * ufl.dot(G, ufl.dot(self.prev_value, G.T)),
                    self.test,
                )
                * self.solver_parameters.get_mesh_dx()
            )
            self._assembled["GMGt_integral"] = integral
        _, mass, _ = self.transport_forms()
        average = self.GMGt_avg
        owned = owned_dofs(average.function_space)
        average.x.array[:owned] = (
            assemble_nodal_values(integral)[:owned]
            / assemble_nodal_values(mass)[:owned]
        )
        average.x.scatter_forward()
        super().solve()

    def step_bounds(self) -> list[StepBound]:
        """The transport bound, and the two conditions on ``G``.

        Both conditions on ``G`` are read at the points of the bulk rule, which
        are the only places the scheme evaluates ``G``: in the congruence and in
        whatever the owner's energy increment integrates.

        * ``transport``: :meth:`step_bound_forms`, keeping the step in the cone,
          proposed at ``cfl_positive_transport`` of its ceiling.
        * ``strain_rate``: ``c + dt lambda_min(D) >= 0``, with
          ``c = cfl_strain_rate`` and ``D`` the symmetric part of ``L``. For every
          unit ``x``, ``|G x| >= x . G x = 1 + dt x . D x >= 1 - c``, so ``G`` is
          invertible with ``lambda_min(G^T G) >= (1 - c)^2``. Strict, because
          ``c`` is already the margin and the convexity condition assumes this
          very bound.
        * ``convexity``: the owner's rate problem convex in :attr:`velocity`. In
          a direction ``H = grad(delta v)``, the second variation of the
          increment over ``dt`` plus ``(1/2) eta |grad v|^2`` is, at a point,
          ``dt [M_k : H^T H + theta tr((G^{-1} H)^2)] + eta |H|^2`` (``M_k``
          weighted by ``chi_eps`` when :attr:`chi_weighted`), at least
          ``(eta - dt D) |H|^2`` with the deficit
          ``D = theta (1 - c)^(-2) - lambda_min(M_k)``. Asked of every point,
          that is as tight as ``eta`` is small at its least point; asked of each
          cell's quadrature sum it is not. Every entry of ``H`` is one function
          ``h`` of the velocity's gradient space, so the cell's sum is
          non-negative for every ``H`` exactly when
          ``sum_q w_q (eta_q - dt D_q) h(x_q)^2 >= 0`` for every such ``h``: when
          ``A - dt B`` is positive semidefinite, ``A`` and ``B`` the Gram
          matrices of ``eta`` and ``D`` over that space
          (:meth:`gradient_gram_basis`). ``eta`` is positive at every point, so
          ``A = R R^T`` with ``R`` its Cholesky factor, and the condition is
          ``I - dt R^-1 B R^-T >= 0``: one held against the largest eigenvalue
          lost. Strict, and reads only lagged data.

        Together they make the rate problem convex on the velocities satisfying
        the strain-rate condition. That set is convex and holds both zero and the
        solved velocity, so the solved step's Rayleighian is at most the
        no-motion one.
        """

        c = float(self.solver_parameters.timestepping.cfl_strain_rate)
        bounds = [
            *super().step_bounds(),
            # c + dt lambda_min(D) >= 0, as held - dt lost >= 0.
            # Evaluated inline so the (cells, n_q, d, d) strain-rate array is
            # freed before the Gram matrices below are allocated.
            self.step_bound(
                "strain_rate",
                c,
                -np.linalg.eigvalsh(
                    self._at_quadrature_points(ufl.sym(ufl.grad(self.velocity)))
                )[..., 0],
            ),
        ]
        if self.shear_modulus is None:
            return bounds
        viscosity = self._at_quadrature_points(self.viscosity)
        comm = self.solver_parameters.dolfinx_mesh.comm
        if not global_all(comm, viscosity.min(initial=np.inf) > 0.0):
            raise ValueError(
                f"the viscosity {self.label!r} declares is not positive at every "
                "point of the bulk rule, so no step keeps its owner's rate "
                "problem convex"
            )
        smallest = np.linalg.eigvalsh(owned_values_per_cell(self.prev_value))[..., 0]
        if self.chi_weighted:
            smallest = smallest * self._at_quadrature_points(self.domain.chi_eps)
        deficit = (
            self._at_quadrature_points(self.shear_modulus) / (1.0 - c) ** 2
            - smallest
        )
        basis = self.gradient_gram_basis()
        factor = np.linalg.cholesky(np.tensordot(viscosity, basis, axes=1))
        whitened = np.linalg.solve(
            factor,
            np.swapaxes(
                np.linalg.solve(factor, np.tensordot(deficit, basis, axes=1)), -1, -2
            ),
        )
        return [
            *bounds,
            self.step_bound("convexity", 1.0, np.linalg.eigvalsh(whitened)[:, -1]),
        ]

    def step_bound_forms(self) -> tuple[ufl.Form, ...]:
        """The transport bound on :attr:`GMGt_avg`, read through its trace.

        The row makes a cell's next value its own ``GMGt_avg_K`` times one less
        its outflow fraction, plus its upwind neighbours' averages times their
        inflow fractions. Every term is positive semidefinite once the outflow
        fraction is at most one: the kinematic bound
        ``int_K chi / sum_F int_F chi (v.n)^+``, wherever ``GMGt_avg_K != 0``.
        The base bound with both halves weighted by ``tr(GMGt_avg)`` is exactly
        that. The selector is live, so every outflow facet carries the cell's own
        trace and it cancels; and a semidefinite tensor vanishes exactly when its
        trace does, so an empty cell sets no bound.
        """

        if not self.positive:
            return ()
        solver_parameters = self.solver_parameters
        mesh = solver_parameters.dolfinx_mesh
        test = ufl.TestFunction(fem.functionspace(mesh, (DISCONTINUOUS_LAGRANGE, 0)))
        dx = solver_parameters.get_mesh_dx()
        content = self._chi(self.domain.chi_eps) * ufl.tr(self.GMGt_avg) * test * dx
        lost = dg0_outflow(
            [(selector, carrier, ufl.tr(rho)) for selector, carrier, rho in self.upwind()],
            test,
            ufl.FacetNormal(mesh),
            solver_parameters.get_mesh_dS(),
        )
        return content, lost

    ## Public

    @property
    def velocity(self) -> "Expr":
        """The velocity whose gradient builds ``G``: the live velocity of the one
        flux piece, since the motion that stretches the tensor is the motion
        that carries it."""

        (piece,) = self.flux
        return piece.live_velocity

    @property
    def GMGt_avg(self) -> fem.Function:
        """``<G M_k G^T>_K``, the cell average the step advects, in this
        variable's own space.

        Created on first use, which is when the row and the bound are built:
        they hold this function, and read its values whenever they are
        assembled. Those values depend on the velocity just solved, so
        :meth:`solve` fills them after every rate solve; filled here, they would
        be filled once, when the forms are built, from rates not yet solved.
        """

        function = self._assembled.get("GMGt_avg")
        if function is None:
            function = fem.Function(
                self.element.function("prev").function_space,
                name=f"{self.label}_GMGt_avg",
            )
            self._assembled["GMGt_avg"] = function
        return function

    def gradient_gram_basis(self) -> np.ndarray:
        """``U_qa U_qb``, with ``U`` orthonormal and spanning the values
        ``sqrt(w_q) h(x_q)`` that an entry ``h`` of ``grad(delta v)`` takes at
        the bulk rule's points ``x_q`` with weights ``w_q``.

        Contracted with a field's values at the points, it gives the field's
        Gram matrix ``U^T diag(f) U``: the form ``sum_q w_q f_q h(x_q)^2`` over
        the velocity's gradient space, in a basis in which ``f = 1`` is the
        identity. The basis is orthonormal under the rule itself, so this holds
        whatever the rule integrates exactly.

        The space is spanned by every partial derivative of every basis
        function of the velocity's element on the reference cell, so nothing is
        assumed of the cell or the degree: ``P_{p-1}`` for ``P_p`` on a simplex,
        and whatever the element's derivatives span on any other cell. On an
        affine cell the physical gradient spans the same space and the Jacobian
        scales both sums alike, so one basis serves every cell. On any other
        cell neither holds.

        So it refuses a mesh whose cells are not affine images of the reference
        cell: anything but a simplex, or a simplex with a curved coordinate
        map. And it refuses a rule with a non-positive weight, under which no
        pointwise bound survives the sum.
        """

        cached = self._assembled.get("gradient_gram_basis")
        if cached is not None:
            return cached
        mesh = self.solver_parameters.dolfinx_mesh
        if mesh.basix_cell() not in _SIMPLICES or any(
            cmap.degree != 1 for cmap in mesh.geometry.cmaps
        ):
            raise ValueError(
                f"the cells of this mesh ({mesh.basix_cell().name}, coordinate "
                f"degree {max(cmap.degree for cmap in mesh.geometry.cmaps)}) are "
                "not affine, so no one Gram basis bounds the convexity of "
                f"{self.label!r}'s rate problem on all of them; use straight-sided "
                "simplices"
            )
        degree = self.solver_parameters.indicator_quadrature_degree
        # The rule quadrature_space places its points by, which is what
        # _at_quadrature_points returns values at.
        points, weights = basix.ufl.quadrature_element(
            mesh.basix_cell(), degree=degree
        ).custom_quadrature()
        if weights.min() <= 0.0:
            raise ValueError(
                f"the bulk quadrature rule of degree {degree} on "
                f"{mesh.basix_cell().name} has a non-positive weight "
                f"({weights.min():.4g}), so the convexity of {self.label!r}'s "
                "rate problem cannot be bounded on it; use a positive-weight "
                "indicator_quadrature_degree (e.g. 4 on tetrahedra)"
            )
        # (derivative, point, ...) -> one column per partial of a basis function.
        partials = self.velocity.ufl_element().tabulate(1, points)[1:]
        values = np.sqrt(weights)[:, None] * np.moveaxis(partials, 1, 0).reshape(
            len(weights), -1
        )
        u, singular, _ = np.linalg.svd(values, full_matrices=False)
        u = u[:, singular > singular[0] * max(values.shape) * np.finfo(float).eps]
        cached = u[:, :, None] * u[:, None, :]
        self._assembled["gradient_gram_basis"] = cached
        return cached

    ## Private helpers

    def _at_quadrature_points(self, expression: "Expr") -> np.ndarray:
        """``expression`` at every point of the bulk rule, as
        ``(cells, points, *shape)`` over the owned cells.

        Compiled once per expression, keyed by the expression itself, which UFL
        compares by structure, so a caller may rebuild it on every call. A
        symbolic zero, which has nothing to compile, is zero.
        """

        key = ("quadrature_values", expression)
        cached = self._assembled.get(key)
        if cached is None:
            space = quadrature_space(
                self.solver_parameters.dolfinx_mesh,
                self.solver_parameters.indicator_quadrature_degree,
                ufl.as_ufl(expression).ufl_shape,
            )
            compiled = (
                None
                if _is_zero(expression)
                else interpolation_expression(expression, space)
            )
            cached = (fem.Function(space), compiled)
            self._assembled[key] = cached
        function, compiled = cached
        if compiled is not None:
            function.interpolate(compiled)
        return owned_values_per_cell(function)


#: The cells a degree-one coordinate map takes onto their images affinely.
_SIMPLICES = (basix.CellType.interval, basix.CellType.triangle, basix.CellType.tetrahedron)


def transport_step(
    variables: Iterable[Transported], lagging: Iterable[StateElement]
) -> list[Transported]:
    """The variables the transport step solves, each compiled and checked.

    Every lagging variable, each by its own :meth:`Transported.solve`, one at a
    time in no particular order. That equals solving them together only because
    no row reads another's next value -- the scheme is explicit in the state --
    and a row written by hand could break that without looking wrong, leaving
    an answer that depends on the order. It is a fact about the rows together,
    which no single one can check, so it is checked here.

    ``lagging`` is every element declared ``ENERGY_LAGGING``, which the step has
    to cover exactly: an element nothing transports would have no next value
    determined at all, and one transported twice would have two.

    Compiled here rather than at the first step, so that a row the update cannot
    solve is refused before the first rate solve is paid for.
    """

    step = [variable for variable in variables if not variable.energy_live]
    for element in lagging:
        carriers = [variable for variable in step if variable.element is element]
        if len(carriers) != 1:
            raise ValueError(
                f"{element.label!r} is ENERGY_LAGGING and transported by "
                f"{len(carriers)} variables; the transport step determines its "
                "next value, so exactly one has to carry it"
            )
    next_values = {id(variable.element.function("next")): variable for variable in step}
    for variable in step:
        for coefficient in variable.transport_residual().coefficients():
            other = next_values.get(id(coefficient))
            if other is not None and other is not variable:
                raise ValueError(
                    f"the transport row of {variable.label!r} reads the next value "
                    f"of {other.label!r}, which the transport step solves "
                    "separately; read its lagged value, as the scheme does"
                )
    for variable in step:
        variable.transport_forms()
    return step


def potential_of(
    terms: Iterable["EnergyDensity"],
    variable: Transported,
    *,
    domain: ElementDomain,
) -> "Expr":
    """Sum every potential conjugate to one variable over the terms on ``domain``.

    The potential has the shape of the variable, so a term that does not depend
    on it contributes a scalar zero of the wrong shape and is dropped rather than
    added. That is what lets a vector-valued state -- the binned generating
    function, say -- sit in the same list as the scalars.
    """

    contributions = [
        term.potential(variable.next_handle, variable.prev_handle)
        for term in terms
        if term.domain is domain
    ]
    nonzero = [term for term in contributions if not _is_zero(term)]
    if not nonzero:
        return ufl.as_ufl(0.0)
    return sum(nonzero[1:], nonzero[0])


def _is_zero(expression: "Expr") -> bool:
    """Whether ``expression`` is UFL's symbolic zero, which is how an absent term
    of any shape is declared."""

    return isinstance(ufl.as_ufl(expression), ufl.constantvalue.Zero)
