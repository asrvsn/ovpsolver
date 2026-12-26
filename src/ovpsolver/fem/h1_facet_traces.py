"""Matrices without the facet entries an H1 trace proves zero.

dolfinx builds a form's sparsity pattern from its dofmaps alone: for a facet
integral, every dof of both cells beside the facet against every other. If the
integral reads an argument only by its value on the facet, and the argument's
element is continuous and H1-conforming, every basis function whose dof is not
on the facet's closure vanishes on the facet, and its entries are zero for every
value of every coefficient. dolfinx stores them all the same, factors them like
nonzeros, and writes them at every assembly.

Here the rule is read from the UFL (:func:`h1_trace_only_arguments`); the
pattern without those entries is built in C++, from dolfinx's own forms, dofmaps
and integration domains, by the module's other half (``src/h1_facet_traces.cpp``,
``create_facet_trace_sparsity_pattern_block``), which couples at a facet only
the dofs it is given as spanning each argument's trace there; and dolfinx's
assembler fills the matrix as it fills its own (:func:`create_h1_facet_trace_matrix`,
:class:`H1FacetTraceNonlinearProblem`), on one rank over its blocks in parallel
(:func:`assemble_residual`, :func:`assemble_jacobian`).

Nothing in this module is particular to ovpsolver: it is written against
dolfinx, basix and UFL alone, as dolfinx would have it. In dolfinx itself the
form compiler would be the place for the rule: FFCx tabulates a basis function
that vanishes on a facet as exact zeros, so its tables say which entries of each
element tensor can be nonzero. Exported per integral, that would let dolfinx's
sparsity builder leave out the rest, for every form, with no reading of the UFL
after the fact; and the assembler would not need the safeguards below.

How the matrix is kept safe
---------------------------
The matrix is dolfinx's in everything but its pattern: the rows, columns and
local-to-global maps of dolfinx's block layout, filled by dolfinx's assembler
from the same compiled forms. That assembler still adds whole element tensors,
so

* every entry of the pattern is stored, as an explicit zero, before anything is
  assembled. What the matrix holds is the pattern, never what its first assembly
  happens to write: an entry that is zero at one Newton step and not at the next
  already has its place, and a factorization's analysis stays valid;
* the matrix skips added zeros (``MAT_IGNORE_ZERO_ENTRIES``), which is where the
  entries outside the pattern arrive, as exact zeros, and refuses a new entry
  (``MAT_NEW_NONZERO_ALLOCATION_ERR``). Skipping zeros is safe only because the
  pattern is already fixed, and because dolfinx zeroes the matrix before each
  assembly, so a skipped zero never leaves an old value behind;
* a nonzero outside the pattern is an error PETSc reports, raised by
  :func:`raising_petsc_errors`. dolfinx's release build does not check what
  ``MatSetValuesLocal`` returns, and would otherwise drop the value silently.

The parallel assembly writes the matrix's arrays without going through PETSc,
and applies the last two rules itself.

Some of this repeats dolfinx's own code, or relies on what its public interface
does not promise. Each such place, here, in the C++ and in the solver, is marked
``Tracks dolfinx 0.11``, with what it follows and whether a change to that would
be noticed. On an upgrade, search for the phrase.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import basix
import numpy as np
import ufl
from dolfinx import cpp as _cpp
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from dolfinx.la import petsc as la_petsc
from petsc4py import PETSc
from ufl.algorithms.analysis import extract_type

from ..ovpsolver_ext import (
    assemble_block_matrix_seqaij_omp,
    assemble_block_vector_omp,
    create_facet_trace_sparsity_pattern_block,
    pop_petsc_error_recorder,
    push_petsc_error_recorder,
)

#: The most a thread holds of a form's packed coefficients when blocks are assembled
#: in parallel: it packs and assembles a run of cells or facets of this size at a
#: time. Short enough for the packed values to stay in a core's cache until they are
#: read, and long enough that setting up a run costs nothing beside it.
MAX_PACKED_BYTES = 2**19

#: What reads a function beyond its value on the facet: a spatial derivative has
#: a normal part the facet's dofs do not determine, an average over the cell
#: reads its interior, and an operator on forms (an interpolation, an external
#: operator) may read it anywhere. A derivative with respect to a coefficient or
#: a variable is pointwise, and is not among them.
BEYOND_TRACE = (
    ufl.classes.Grad,
    ufl.classes.ReferenceGrad,
    ufl.classes.ReferenceDiv,
    ufl.classes.ReferenceCurl,
    ufl.classes.CompoundDerivative,
    ufl.classes.CoordinateDerivative,
    ufl.classes.CellAvg,
    ufl.classes.FacetAvg,
    ufl.classes.BaseFormOperator,
)

#: What a subexpression with no argument or coefficient in it reads: nothing, as
#: one shared pair, so that a node can be recognised as reading nothing by
#: identity and geometry and constants cost no set operations.
NOTHING_READ: tuple[frozenset, frozenset] = (frozenset(), frozenset())


def h1_trace_only_arguments(
    form: ufl.Form, memo: dict[int, tuple[frozenset, frozenset]] | None = None
) -> tuple[bool, ...]:
    """For each argument of a bilinear form, in order, whether its facet
    integrals keep only the dofs on the facet's closure. All three must hold:

    1. its element is continuous and H1-conforming (basix ``SobolevSpace.H1``,
       not discontinuous), so its trace on a facet is spanned by the basis
       functions of the dofs on the facet's closure and every other basis
       function vanishes there. Not a discontinuous element, DG0 among them,
       whose dofs are all in the cell's interior; nor an H(div) or H(curl) one,
       whose closure dofs leave components on the facet undetermined;
    2. no facet integral reads it beyond its trace: under a spatial derivative,
       an average over the cell or facet, or an operator on forms
       (:func:`terminals_read_beyond_trace`, which may share ``memo`` across the
       forms of one problem);
    3. every facet integral is over facets of the argument's own mesh, since an
       argument on a submesh is read through that mesh's cell.

    Cell integrals do not count against an argument.
    """

    memo = {} if memo is None else memo
    arguments = sorted(form.arguments(), key=lambda argument: argument.number())
    trace_only = [
        getattr(element, "basix_sobolev_space", None) == basix.SobolevSpace.H1
        and not element.discontinuous
        for element in (argument.ufl_function_space().ufl_element() for argument in arguments)
    ]
    for integral in form.integrals():
        if not any(trace_only):
            break
        if integral.integral_type() not in ("interior_facet", "exterior_facet"):
            continue
        beyond = terminals_read_beyond_trace(integral.integrand(), memo)
        for index, argument in enumerate(arguments):
            if (
                argument in beyond
                or argument.ufl_function_space().ufl_domain() != integral.ufl_domain()
            ):
                trace_only[index] = False
    return tuple(trace_only)


def terminals_read_beyond_trace(
    integrand: ufl.core.expr.Expr, memo: dict[int, tuple[frozenset, frozenset]]
) -> frozenset:
    """The arguments and coefficients an integrand reads beyond their values on
    the facet: under any of :data:`BEYOND_TRACE`.

    Read as UFL holds the integrand, with its derivatives unexpanded. A Gateaux
    derivative puts its direction where its coefficient was -- the derivative of
    ``grad(u)`` towards ``du`` is ``grad(du)``, and of a value a value -- so a
    direction is read beyond its trace wherever its coefficient is, and wherever
    the direction itself reads beyond its trace. Expanding first would give the
    same answer at the cost of the form compiler's whole symbolic
    differentiation. Counted conservatively, as read beyond the trace, are the
    directions of a derivative that states how other coefficients depend on its
    own (what those are read through is not followed), and of a derivative with
    respect to anything but a coefficient.

    ``memo`` holds ``(read, read beyond the trace)`` for every node already
    visited, keyed by identity: structurally equal nodes are common in a
    differentiated form, and UFL compares them by recursing through them. So
    the forms it was filled from must outlive it, lest a freed node's identity
    be reused.
    """

    stack = [integrand]
    while stack:
        node = stack[-1]
        if id(node) in memo:
            stack.pop()
            continue
        operands = node.ufl_operands
        pending = [operand for operand in operands if id(operand) not in memo]
        if pending:
            stack.extend(pending)
            continue
        stack.pop()
        if not operands:
            if isinstance(node, (ufl.classes.Argument, ufl.classes.Coefficient)):
                memo[id(node)] = (frozenset((node,)), frozenset())
            else:
                memo[id(node)] = NOTHING_READ
            continue
        if isinstance(node, ufl.classes.CoefficientDerivative):
            differentiated, coefficients, directions, dependencies = operands
            differentiated_read, differentiated_beyond = memo[id(differentiated)]
            read, beyond = differentiated_read, differentiated_beyond
            for coefficient, direction in zip(
                coefficients.ufl_operands, directions.ufl_operands, strict=True
            ):
                direction_read, direction_beyond = memo[id(direction)]
                read = read | direction_read
                beyond = beyond | direction_beyond
                differentiated_by = extract_type(coefficient, ufl.classes.Coefficient)
                if (
                    dependencies.ufl_operands
                    or not differentiated_by
                    or not differentiated_beyond.isdisjoint(differentiated_by)
                ):
                    beyond = beyond | direction_read
            pair = (read, beyond)
        else:
            reads = [memo[id(operand)] for operand in operands]
            reads = [pair for pair in reads if pair is not NOTHING_READ]
            if not reads:
                memo[id(node)] = NOTHING_READ
                continue
            if len(reads) == 1:
                pair = reads[0]
            else:
                pair = (
                    frozenset().union(*(read for read, _ in reads)),
                    frozenset().union(*(beyond for _, beyond in reads)),
                )
        if isinstance(node, BEYOND_TRACE):
            pair = (pair[0], pair[0] | pair[1])
        memo[id(node)] = pair if pair[0] or pair[1] else NOTHING_READ
    return memo[id(integrand)][1]


def facet_closure_dofs(space: fem.FunctionSpace) -> np.ndarray:
    """The local dofs of a cell on the closure of each of its facets,
    ``(facets per cell, dofs per facet closure)``: what a facet integral keeps of
    an argument it reads only by an H1 trace."""

    topology = space.mesh.topology
    facets = _cpp.mesh.cell_num_entities(topology.cell_type, topology.dim - 1)
    layout = space.dofmap.dof_layout
    return np.array(
        [layout.entity_closure_dofs(topology.dim - 1, facet) for facet in range(facets)],
        dtype=np.int32,
    )


def block_local_to_global(stacked: np.ndarray, spaces: Sequence[fem.FunctionSpace]) -> np.ndarray:
    """A local-to-global map of a block of fields, from the order dolfinx's
    vectors and concatenated patterns number local dofs in -- every field's owned
    dofs, then every field's ghosts -- into the order dolfinx assembles a block
    matrix in, each field's owned dofs followed by its own ghosts.

    A pattern's columns may have more ghosts than the fields: those it was sent
    with other ranks' rows, after all of the fields'. The assembler never
    addresses them by local index, and they are left out, as dolfinx's own map
    leaves them out."""

    # Tracks dolfinx 0.11: both numberings, the first from ``SparsityPattern``'s
    # block constructor, the second from ``create_matrix_block``
    # (``cpp/dolfinx/fem/petsc.h``). The tests compare the maps with dolfinx's.
    owned = [space.dofmap.index_map.size_local * space.dofmap.index_map_bs for space in spaces]
    ghosts = [space.dofmap.index_map.num_ghosts * space.dofmap.index_map_bs for space in spaces]
    owned_at = np.cumsum([0, *owned])
    ghosts_at = owned_at[-1] + np.cumsum([0, *ghosts])
    if stacked.size < ghosts_at[-1]:
        raise RuntimeError(
            f"a map of {stacked.size} local dofs cannot number the {ghosts_at[-1]} "
            "owned and ghost dofs of its fields"
        )
    return np.concatenate(
        [
            part
            for field in range(len(spaces))
            for part in (
                stacked[owned_at[field] : owned_at[field + 1]],
                stacked[ghosts_at[field] : ghosts_at[field + 1]],
            )
        ]
    )


def create_h1_facet_trace_matrix(
    jacobian: Sequence[Sequence[ufl.Form | None]],
    compiled: Sequence[Sequence[fem.Form | None]],
    kind: str | None = None,
) -> PETSc.Mat:
    """dolfinx's matrix for a block of bilinear forms
    (:func:`dolfinx.fem.petsc.create_matrix`), except that a facet integral
    couples only the facet-closure dofs of each argument it reads by an H1 trace
    (:func:`h1_trace_only_arguments`).

    ``compiled`` is ``jacobian`` as :func:`dolfinx.fem.form` compiled it, which
    keeps no UFL to read the rule from. ``kind`` is a PETSc matrix type, or
    ``"mpi"``, which names dolfinx's block layout for vectors and is no matrix
    type. Every entry of the pattern is stored before the matrix is returned, and
    added zeros are skipped; assemble it under :func:`raising_petsc_errors`.
    """

    memo: dict[int, tuple[frozenset, frozenset]] = {}
    trace_dofs = [
        [
            (None, None)
            if a is None
            or form is None
            or not {fem.IntegralType.interior_facet, fem.IntegralType.exterior_facet}
            & set(a.integral_types)
            else tuple(
                facet_closure_dofs(space) if trace_only else None
                for trace_only, space in zip(
                    h1_trace_only_arguments(form, memo), a.function_spaces, strict=True
                )
            )
            for form, a in zip(forms, row, strict=True)
        ]
        for forms, row in zip(jacobian, compiled, strict=True)
    ]
    pattern = create_facet_trace_sparsity_pattern_block(
        [[None if a is None else a._cpp_object for a in row] for row in compiled],
        trace_dofs,
    )
    # Tracks dolfinx 0.11: from here to ``setLGMap``, ``create_matrix_block``
    # (``cpp/dolfinx/fem/petsc.h``). The tests compare the matrix with dolfinx's.
    comm = next(a for row in compiled for a in row if a is not None).mesh.comm
    matrix = _cpp.la.petsc.create_matrix(
        comm, pattern, None if kind == PETSc.Vec.Type.MPI else kind
    )
    rows, columns = (fem.extract_function_spaces(compiled, index) for index in (0, 1))
    stacked_rows, stacked_columns = matrix.getLGMap()
    row_map = PETSc.LGMap().create(
        block_local_to_global(stacked_rows.getIndices(), rows), comm=PETSc.COMM_SELF
    )
    # One map for both when the rows and columns are the same fields, as dolfinx
    # shares it: a square Jacobian then holds one table of its local dofs, not two.
    if len(rows) == len(columns) and all(r is c for r, c in zip(rows, columns)):
        column_map = row_map
    else:
        column_map = PETSc.LGMap().create(
            block_local_to_global(stacked_columns.getIndices(), columns), comm=PETSc.COMM_SELF
        )
    matrix.setLGMap(row_map, column_map)
    matrix.setOption(PETSc.Mat.Option.IGNORE_ZERO_ENTRIES, False)
    # Stores an explicit zero at every entry of the rows this rank owns.
    edges, offsets = pattern.graph
    offsets = offsets[: pattern.index_map(0).size_local + 1]
    stored = pattern.index_map(1).local_to_global(edges[: offsets[-1]])
    matrix.setPreallocationCSR(
        (offsets.astype(PETSc.IntType), stored.astype(PETSc.IntType))
    )
    for option in (
        PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR,
        PETSc.Mat.Option.KEEP_NONZERO_PATTERN,
        PETSc.Mat.Option.IGNORE_ZERO_ENTRIES,
    ):
        matrix.setOption(option, True)
    return matrix


def assemble_residual(
    _snes: PETSc.SNES,
    x: PETSc.Vec,
    b: PETSc.Vec,
    u: fem.Function | Sequence[fem.Function],
    residual: fem.Form | Sequence[fem.Form],
    jacobian: fem.Form | Sequence[Sequence[fem.Form | None]],
    bcs: Sequence[fem.DirichletBC],
    _blocks: tuple | None = None,
    entity_maps: Sequence = (),
) -> None:
    """dolfinx's :func:`~dolfinx.fem.petsc.assemble_residual`, for a block of
    forms in one vector and no Dirichlet conditions: without the lifting, for
    which dolfinx packs the coefficients of the whole Jacobian even when there is
    nothing to lift, and with a block's coefficients packed only while it is
    assembled, where dolfinx packs every block's before it assembles the first.
    On one rank the blocks are assembled in parallel, each a run of cells or
    facets at a time (:data:`MAX_PACKED_BYTES`), for which a form with functions
    on a submesh needs the ``entity_maps`` it was compiled with. Anything else is
    dolfinx's."""

    if bcs or _blocks is None:
        return fem_petsc.assemble_residual(
            _snes, x, b, u, residual, jacobian, bcs, _blocks
        )
    # Tracks dolfinx 0.11: ``fem.petsc.assemble_residual``, less the lifting and
    # ``set_bc``, which without conditions change nothing. ``_ghost_update``,
    # ``_zero_vector`` and ``_blocks`` (a block vector's owned offsets, then its
    # ghost offsets) are private to dolfinx. The tests compare the residual with
    # dolfinx's.
    la_petsc._ghost_update(x, PETSc.InsertMode.INSERT, PETSc.ScatterMode.FORWARD)
    fem_petsc.assign(x, u)
    b.setAttr("_blocks", _blocks)
    la_petsc._zero_vector(b)
    if b.comm.size == 1:
        with b.localForm() as b_local:
            assemble_block_vector_omp(
                b_local.array_w,
                [
                    (form._cpp_object, first)
                    for form, first in zip(residual, _blocks[0][:-1], strict=True)
                ],
                [entity_map._cpp_object for entity_map in entity_maps],
                MAX_PACKED_BYTES,
            )
    else:
        # Tracks dolfinx 0.11: ``assemble_vector`` only zips over ``coeffs``, so
        # each block is packed as it is reached. Indexing them would raise here;
        # collecting them first would only cost the memory again.
        fem_petsc.assemble_vector(
            b, residual, coeffs=(fem.pack_coefficients(form) for form in residual)
        )
    la_petsc._ghost_update(b, PETSc.InsertMode.ADD, PETSc.ScatterMode.REVERSE)
    la_petsc._ghost_update(b, PETSc.InsertMode.INSERT, PETSc.ScatterMode.FORWARD)


def assemble_jacobian(
    _snes: PETSc.SNES,
    x: PETSc.Vec,
    J: PETSc.Mat,
    P_mat: PETSc.Mat,
    u: fem.Function | Sequence[fem.Function],
    jacobian: fem.Form | Sequence[Sequence[fem.Form | None]],
    preconditioner: fem.Form | Sequence[Sequence[fem.Form | None]] | None,
    bcs: Sequence[fem.DirichletBC],
    entity_maps: Sequence = (),
) -> None:
    """dolfinx's :func:`~dolfinx.fem.petsc.assemble_jacobian`, under
    :func:`raising_petsc_errors`, and with the blocks of a ``seqaij`` matrix
    without Dirichlet conditions assembled in parallel, straight into its arrays,
    as :func:`assemble_residual` assembles a vector's. The preconditioner need not
    be a matrix of the Jacobian's kind."""

    # Tracks dolfinx 0.11: ``fem.petsc.assemble_jacobian``. A block starts at its
    # fields' owned offsets, as ``create_matrix_block`` lays them out on one rank;
    # without conditions there is no diagonal to set. The tests compare the
    # matrices with dolfinx's.
    la_petsc._ghost_update(x, PETSc.InsertMode.INSERT, PETSc.ScatterMode.FORWARD)
    fem_petsc.assign(x, u)
    for matrix, forms in ((J, jacobian), (P_mat, preconditioner)):
        if forms is None:
            continue
        with raising_petsc_errors("assembling the Jacobian"):
            matrix.zeroEntries()
            if (
                bcs
                or not isinstance(forms, Sequence)
                or matrix.getType() != PETSc.Mat.Type.SEQAIJ
            ):
                fem_petsc.assemble_matrix(matrix, forms, bcs, diag=1.0)
            else:
                rows, columns = (
                    np.cumsum(
                        [0]
                        + [
                            space.dofmap.index_map.size_local * space.dofmap.index_map_bs
                            for space in fem.extract_function_spaces(forms, index)
                        ]
                    )
                    for index in (0, 1)
                )
                assemble_block_matrix_seqaij_omp(
                    matrix.handle,
                    [
                        (form._cpp_object, rows[i], columns[j])
                        for i, row in enumerate(forms)
                        for j, form in enumerate(row)
                        if form is not None and form.integral_types
                    ],
                    [entity_map._cpp_object for entity_map in entity_maps],
                    MAX_PACKED_BYTES,
                )
            matrix.assemble()


class H1FacetTraceNonlinearProblem(fem_petsc.NonlinearProblem):
    """dolfinx's :class:`~dolfinx.fem.petsc.NonlinearProblem`, assembling its
    Jacobian (and preconditioner) into :func:`create_h1_facet_trace_matrix`'s
    matrix, with :func:`assemble_residual` and :func:`assemble_jacobian`.

    For block forms in one matrix (``kind`` ``None``, ``"mpi"`` or a PETSc type
    other than nest and IS); anything else gets dolfinx's matrix. dolfinx creates
    its matrices inside its constructor, and creating its matrix only to
    discard it would allocate every entry this one leaves out. So the
    constructor is dolfinx 0.11's, step for step, except where it creates the
    matrices and where it sets the residual and Jacobian callbacks, and in
    tidying the options database even when PETSc refuses an option; it has to
    follow dolfinx's through an upgrade.
    """

    def __init__(
        self,
        F: ufl.Form | Sequence[ufl.Form],
        u: fem.Function | Sequence[fem.Function],
        *,
        petsc_options_prefix: str,
        bcs: Sequence[fem.DirichletBC] | None = None,
        J: ufl.Form | Sequence[Sequence[ufl.Form | None]] | None = None,
        P: ufl.Form | Sequence[Sequence[ufl.Form | None]] | None = None,
        kind: str | Sequence[Sequence[str]] | None = None,
        petsc_options: dict | None = None,
        form_compiler_options: dict | None = None,
        jit_options: dict | None = None,
        entity_maps: Sequence | None = None,
    ) -> None:
        # Tracks dolfinx 0.11: ``NonlinearProblem.__init__``, copied but for the
        # exceptions above. Nothing notices when dolfinx's changes, so compare the
        # two on every upgrade. The attributes are private, and are all that its
        # properties, ``solve`` and ``__del__`` read: one it adds has to be set here.
        #
        # dolfinx's __del__ destroys these, and would fail on a constructor that
        # raised before setting them.
        self._snes = self._A = self._P_mat = self._b = self._x = None
        compile_options = {
            "form_compiler_options": form_compiler_options,
            "jit_options": jit_options,
            "entity_maps": entity_maps,
        }
        self._F = fem.form(F, **compile_options)
        if J is None:
            J = fem.forms.derivative_block(F, u)
        self._J = fem.form(J, **compile_options)
        self._preconditioner = None if P is None else fem.form(P, **compile_options)
        self._u = u
        bcs = [] if bcs is None else bcs

        def create_matrix(forms, compiled):
            if isinstance(compiled, Sequence) and (
                kind is None
                or (isinstance(kind, str) and kind not in (PETSc.Mat.Type.NEST, PETSc.Mat.Type.IS))
            ):
                return create_h1_facet_trace_matrix(forms, compiled, kind)
            return fem_petsc.create_matrix(compiled, kind=kind)

        self._A = create_matrix(J, self.J)
        if self._preconditioner is not None:
            self._P_mat = create_matrix(P, self._preconditioner)

        vector_kind = "nest" if self.A.getType() == PETSc.Mat.Type.NEST else kind
        assert vector_kind is None or isinstance(vector_kind, str)
        self._b = fem_petsc.create_vector(fem.extract_function_spaces(self.F), kind=vector_kind)
        self._x = fem_petsc.create_vector(fem.extract_function_spaces(self.F), kind=vector_kind)

        # Tracks dolfinx 0.11: the callbacks' keywords are dolfinx's, and the entity
        # maps, which its compiled forms do not keep. It registers its callbacks in
        # its constructor only; wherever else it came to, such as a setter for the
        # conditions, it would put its own back in place of these, and only the
        # speed would show it.
        self._snes = PETSc.SNES().create(self.A.comm)
        jacobian_ctx = {
            "u": self.u,
            "jacobian": self.J,
            "preconditioner": self.preconditioner,
            "bcs": bcs,
            "entity_maps": entity_maps or (),
        }

        self.solver.setJacobian(assemble_jacobian, self.A, self.P_mat, kargs=jacobian_ctx)
        function_ctx = {
            "u": self.u,
            "residual": self.F,
            "jacobian": self.J,
            "bcs": bcs,
            "entity_maps": entity_maps or (),
        }
        if (blocks := self.b.getAttr("_blocks")) is not None:
            function_ctx["_blocks"] = blocks
        self.solver.setFunction(assemble_residual, self.b, kargs=function_ctx)

        if petsc_options_prefix == "":
            raise ValueError("PETSc options prefix cannot be empty.")
        self.solver.setOptionsPrefix(petsc_options_prefix)
        self.A.setOptionsPrefix(f"{petsc_options_prefix}A_")
        if self.P_mat is not None:
            self.P_mat.setOptionsPrefix(f"{petsc_options_prefix}P_mat_")
        self.b.setOptionsPrefix(f"{petsc_options_prefix}b_")
        self.x.setOptionsPrefix(f"{petsc_options_prefix}x_")

        if petsc_options is not None:
            options = PETSc.Options()
            options.prefixPush(self.solver.getOptionsPrefix())
            # Tidied whether or not PETSc accepts every option: left behind, the
            # prefix and options would reach every PETSc object made after.
            try:
                for key, value in petsc_options.items():
                    options[key] = value
                self.solver.setFromOptions()
            finally:
                for key in petsc_options:
                    del options[key]
                options.prefixPop()

        if self.P_mat is not None and vector_kind == "nest":
            nest_IS = self.P_mat.getNestISs()
            self.solver.getKSP().getPC().setFieldSplitIS(
                *(
                    (f"{u_i.name + '_' if u_i.name != 'f' else ''}{i}", iset)
                    for i, (u_i, iset) in enumerate(zip(self.u, nest_IS[0]))
                )
            )


@contextmanager
def raising_petsc_errors(what: str) -> Iterator[None]:
    """Raise the first error PETSc reports inside the block, as a ``RuntimeError``.

    For calls whose PETSc errors would otherwise be lost: dolfinx's release
    build discards the code ``MatSetValuesLocal`` returns, so an entry PETSc
    refuses is simply missing from the matrix. Recordings nest, each keeping its
    own first error.
    """

    # Tracks dolfinx 0.11: needed for as long as its release build leaves that code
    # unchecked (``cpp/dolfinx/la/petsc.h``, under ``NDEBUG``).
    push_petsc_error_recorder()
    try:
        yield
    finally:
        error = pop_petsc_error_recorder()
    if error:
        raise RuntimeError(f"{what}: PETSc reported {error}")
