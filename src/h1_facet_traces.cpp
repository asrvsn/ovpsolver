// The C++ half of ovpsolver.fem.h1_facet_traces: dolfinx's sparsity pattern of
// a block of bilinear forms, except that a facet integral couples only the dofs
// of each argument that span its trace on the facet, which the caller gives per
// local facet of a cell. Which dofs those are, and why every other basis
// function's entries are zero, is decided in Python (for an argument read only
// by an H1 trace: the facet's closure dofs); this inserts what it is given, from
// dolfinx's own forms, dofmaps and integration domains. Also what a matrix made
// from such a pattern needs while dolfinx's assembler still adds whole element
// tensors into it, the PETSc errors dolfinx's release build does not check
// recorded; and dolfinx's assembler run over the forms of a block in parallel,
// a short run of cells or facets at a time, into a vector and into such a matrix.

#include <dolfinx/common/IndexMap.h>
#include <dolfinx/fem/DofMap.h>
#include <dolfinx/fem/Form.h>
#include <dolfinx/fem/FunctionSpace.h>
#include <dolfinx/fem/assembler.h>
#include <dolfinx/fem/sparsitybuild.h>
#include <dolfinx/fem/utils.h>
#include <dolfinx/la/SparsityPattern.h>
#include <dolfinx/mesh/EntityMap.h>
#include <dolfinx/mesh/cell_types.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <petscmat.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace md = dolfinx::md;
namespace nb = nanobind;

namespace
{
using Form = dolfinx::fem::Form<double, double>;
using dolfinx::fem::DofMap;
using dolfinx::fem::IntegralType;
using dolfinx::la::SparsityPattern;
using dolfinx::mesh::EntityMap;
static_assert(std::is_same_v<PetscScalar, double>, "real double precision forms only");

/// The local dofs of a cell whose basis functions span one argument's trace
/// on each local facet of the cell: row `f` of `(facets per cell, trace dofs)`.
/// No array means every dof of the cell, as dolfinx couples them.
using FacetTraceDofs
    = nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

/// The dofs of one argument a facet integral couples at one facet: its trace
/// dofs on each cell beside it, both cells of an interior facet and the one of
/// an exterior facet. `entity` is `(cell, local facet)` for each side, as
/// dolfinx's integration domains store a facet; a cell of -1 is one the
/// argument's mesh does not have.
void dofs_at_facet(std::vector<std::int32_t>& dofs, const DofMap& dofmap,
                   std::span<const std::int32_t> entity, int sides,
                   const std::optional<FacetTraceDofs>& trace)
{
  dofs.clear();
  for (int side = 0; side < sides; ++side)
  {
    const std::int32_t cell = entity[2 * side];
    if (cell < 0)
      continue;
    const std::span<const std::int32_t> cell_dofs = dofmap.cell_dofs(cell);
    if (not trace)
    {
      dofs.insert(dofs.end(), cell_dofs.begin(), cell_dofs.end());
      continue;
    }
    const std::size_t width = trace->shape(1);
    const std::int32_t* row = trace->data() + entity[2 * side + 1] * width;
    for (std::size_t k = 0; k < width; ++k)
      dofs.push_back(cell_dofs[row[k]]);
  }
  // The two cells of an interior facet share the dofs on it: inserted once,
  // the pattern caches half as many entries for them until it is finalised.
  if (sides == 2 and dofs.size() > 2)
  {
    std::ranges::sort(dofs);
    const auto [first, last] = std::ranges::unique(dofs);
    dofs.erase(first, last);
  }
}

/// One bilinear form's sparsity pattern, as dolfinx's
/// `fem::create_sparsity_pattern` builds it except at its facet integrals,
/// which couple only each argument's `trace` dofs. Not finalised.
SparsityPattern facet_trace_sparsity_pattern(
    const Form& a, const std::array<std::optional<FacetTraceDofs>, 2>& trace)
{
  std::shared_ptr mesh = a.mesh();
  if (mesh->topology()->cell_types().size() != 1)
    throw std::runtime_error("one cell type per mesh only");

  const std::array<std::reference_wrapper<const DofMap>, 2> dofmaps{
      *a.function_spaces()[0]->dofmap(), *a.function_spaces()[1]->dofmap()};
  const std::size_t facets = dolfinx::mesh::cell_num_entities(
      mesh->topology()->cell_type(), mesh->topology()->dim() - 1);
  for (std::size_t k = 0; k < 2; ++k)
  {
    const std::int32_t cell_dofs = dofmaps[k].get().element_dof_layout().num_dofs();
    if (trace[k]
        and (a.function_spaces()[k]->mesh() != mesh or trace[k]->shape(0) != facets
             or std::ranges::any_of(
                 std::span(trace[k]->data(), trace[k]->size()),
                 [cell_dofs](std::int32_t dof) { return dof < 0 or dof >= cell_dofs; })))
    {
      throw std::runtime_error(
          "facet trace dofs are one row of local dofs of the argument's own "
          "cell per local facet of the integration mesh");
    }
  }

  // Tracks dolfinx 0.11: `build_sparsity_pattern` (cpp/dolfinx/fem/utils.h), for
  // one cell type, and how a form's integration domains store a facet. An
  // integral type dolfinx adds is refused below rather than left out.
  SparsityPattern pattern(
      mesh->comm(),
      {dofmaps[0].get().index_map, dofmaps[1].get().index_map},
      {dofmaps[0].get().index_map_bs(), dofmaps[1].get().index_map_bs()});
  std::vector<std::int32_t> rows, columns;
  for (IntegralType type : a.integral_types())
  {
    for (int i = 0; i < a.num_integrals(type, 0); ++i)
    {
      const std::span<const std::int32_t> entities0 = a.domain_arg(type, 0, i, 0);
      const std::span<const std::int32_t> entities1 = a.domain_arg(type, 1, i, 0);
      if (type == IntegralType::cell)
      {
        dolfinx::fem::sparsitybuild::cells(
            pattern, std::pair{entities0, entities1}, dofmaps);
        continue;
      }

      int sides;
      if (type == IntegralType::interior_facet)
        sides = 2;
      else if (type == IntegralType::exterior_facet)
        sides = 1;
      else
        throw std::runtime_error("unsupported integral type");
      const std::size_t stride = 2 * sides;
      for (std::size_t f = 0; f < entities0.size() / stride; ++f)
      {
        dofs_at_facet(rows, dofmaps[0], entities0.subspan(f * stride, stride),
                      sides, trace[0]);
        dofs_at_facet(columns, dofmaps[1], entities1.subspan(f * stride, stride),
                      sides, trace[1]);
        pattern.insert(rows, columns);
      }
    }
  }
  return pattern;
}

/// The finalised pattern of a block of bilinear forms (`nullptr` for an
/// empty block): each block's `facet_trace_sparsity_pattern`, concatenated as
/// dolfinx's `fem::petsc::create_matrix_block` concatenates them, so its rows
/// and columns are dolfinx's. `trace_dofs[i][j]` is the trace dofs of block
/// `(i, j)`'s test and trial function.
SparsityPattern create_facet_trace_sparsity_pattern_block(
    const std::vector<std::vector<const Form*>>& a,
    const std::vector<std::vector<std::array<std::optional<FacetTraceDofs>, 2>>>&
        trace_dofs)
{
  // dolfinx's extract_function_spaces reads the first row's length for every
  // row, unchecked.
  if (a.empty() or a.front().empty()
      or std::ranges::any_of(a, [&a](const auto& row) { return row.size() != a.front().size(); }))
  {
    throw std::invalid_argument("a block of forms is a non-empty rectangle");
  }
  if (trace_dofs.size() != a.size())
    throw std::invalid_argument("facet trace dofs for every block of forms");

  // Tracks dolfinx 0.11: `create_matrix_block` (cpp/dolfinx/fem/petsc.h), up to
  // the finalised pattern. In C++ because dolfinx's binding of the block
  // `SparsityPattern` constructor cannot be called from Python; where it can, only
  // `facet_trace_sparsity_pattern` has to stay.
  const std::array V = dolfinx::fem::common_function_spaces(
      dolfinx::fem::extract_function_spaces(a));
  std::array<std::vector<int>, 2> bs_dofs;
  std::array<
      std::vector<std::pair<std::reference_wrapper<const dolfinx::common::IndexMap>, int>>,
      2>
      maps;
  for (int d = 0; d < 2; ++d)
  {
    for (const auto& space : V[d])
    {
      bs_dofs[d].push_back(space->dofmap()->bs());
      maps[d].emplace_back(*space->dofmap()->index_map,
                           space->dofmap()->index_map_bs());
    }
  }

  std::vector<std::unique_ptr<SparsityPattern>> owned;
  std::vector<std::vector<const SparsityPattern*>> patterns(a.size());
  for (std::size_t row = 0; row < a.size(); ++row)
  {
    if (trace_dofs[row].size() != a[row].size())
      throw std::invalid_argument("facet trace dofs for every block of forms");
    for (std::size_t col = 0; col < a[row].size(); ++col)
    {
      const Form* form = a[row][col];
      if (form and not form->integral_types().empty())
      {
        owned.push_back(std::make_unique<SparsityPattern>(
            facet_trace_sparsity_pattern(*form, trace_dofs[row][col])));
        patterns[row].push_back(owned.back().get());
      }
      else
        patterns[row].push_back(nullptr);
    }
  }

  SparsityPattern pattern(V[0].front()->mesh()->comm(), patterns, maps, bs_dofs);
  // Copied into the concatenation, so not held through its finalising.
  patterns.clear();
  owned.clear();
  pattern.finalize();
  return pattern;
}

/// The first error PETSc reported in each open recording, innermost last.
std::vector<std::string> recorded_errors;

/// A PETSc error handler that keeps the first message of the innermost
/// recording and returns the error to its caller, as PETSc's own handlers do.
PetscErrorCode record_petsc_error(MPI_Comm, int line, const char* function,
                                  const char* file, PetscErrorCode error,
                                  PetscErrorType type, const char* message,
                                  void*)
{
  if (type == PETSC_ERROR_INITIAL and not recorded_errors.empty()
      and recorded_errors.back().empty())
  {
    recorded_errors.back() = std::string(message ? message : "PETSc error") + " ("
                             + (function ? function : "?") + ", "
                             + (file ? file : "?") + ":" + std::to_string(line) + ")";
  }
  return error;
}

/// Call `assemble(k)` for every form of a block, on every OpenMP thread. The
/// forms with the most cells and facets go first, so that none of them is left
/// running alone at the end.
///
/// dolfinx packs and assembles a form from data it only reads, except the
/// permutations of a mesh's entities, which it creates on the shared topology
/// the first time a form asks for them; they are created here, before any
/// thread reads them.
void for_each_form(const std::vector<const Form*>& forms, auto assemble)
{
  // Tracks dolfinx 0.11: these permutations are all that packing and assembling a
  // form create on what the forms share (cpp/dolfinx/fem/pack.h and
  // assemble_*_impl.h). Anything dolfinx adds to that, such as a cache kept on a
  // form or a mesh, is a data race here, which no test is sure to notice.
  std::vector<std::size_t> entities(forms.size(), 0);
  for (std::size_t k = 0; k < forms.size(); ++k)
  {
    const Form& form = *forms[k];
    auto transforms = [](const auto& space)
    { return space->element()->needs_dof_transformations(); };
    if (form.needs_facet_permutations()
        or std::ranges::any_of(form.function_spaces(), transforms))
    {
      form.mesh()->topology_mutable()->create_entity_permutations();
      for (const auto& space : form.function_spaces())
        space->mesh()->topology_mutable()->create_entity_permutations();
    }
    for (const auto& coefficient : form.coefficients())
    {
      const auto space = coefficient->function_space();
      if (transforms(space))
        space->mesh()->topology_mutable()->create_entity_permutations();
    }
    for (IntegralType type : form.integral_types())
      for (int i = 0; i < form.num_integrals(type, 0); ++i)
        entities[k] += form.domain(type, i, 0).size();
  }
  std::vector<std::size_t> order(forms.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, std::greater<>{},
                           [&entities](std::size_t k) { return entities[k]; });

  // An exception may not leave a parallel region: the first is kept, and what has
  // not started is skipped.
  std::atomic<bool> failed = false;
  std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 1)
  for (std::size_t k = 0; k < order.size(); ++k)
  {
    if (failed)
      continue;
    try
    {
      assemble(order[k]);
    }
    catch (...)
    {
      if (not failed.exchange(true))
        error = std::current_exception();
    }
  }
  if (error)
    std::rethrow_exception(error);
}

/// Call `assemble(part)` for a form cut into parts, one after another: each is
/// the form over a run of consecutive cells or facets of one of its integrals,
/// short enough that its coefficients pack into `max_packed_bytes` (or one cell or
/// facet, if that is more). The runs are taken in the order dolfinx assembles the
/// whole form in, so the sums are the same bit for bit.
///
/// dolfinx packs a form's coefficients for all of its cells and facets before it
/// assembles any. Of a run they stay in the processor's cache between the two, and
/// what a thread holds of them depends neither on the mesh nor on the form.
///
/// `entity_maps` are those the form was compiled with, which it does not keep.
void for_each_part(const Form& form, const std::vector<const EntityMap*>& entity_maps,
                   std::size_t max_packed_bytes, auto assemble)
{
  std::vector<std::reference_wrapper<const EntityMap>> maps;
  for (const EntityMap* entity_map : entity_maps)
  {
    if (not entity_map)
      throw std::invalid_argument("an entity map is missing");
    maps.push_back(*entity_map);
  }
  const std::size_t packed = std::max(form.coefficient_offsets().back(), 1) * sizeof(double);

  // Tracks dolfinx 0.11: the order `impl::assemble_vector` and
  // `impl::assemble_matrix` take the integrals in, and how `pack_coefficients` and
  // a form's integration domains store them. The tests compare with dolfinx's
  // sums bit for bit. An integral type dolfinx adds is refused below.
  std::size_t integrals_taken = 0;
  for (IntegralType type :
       {IntegralType::cell, IntegralType::interior_facet, IntegralType::exterior_facet,
        IntegralType::vertex, IntegralType::ridge})
  {
    const std::size_t sides = type == IntegralType::interior_facet ? 2 : 1;
    const std::size_t width = type == IntegralType::cell ? 1 : 2 * sides;
    const std::size_t run
        = width * std::max<std::size_t>(max_packed_bytes / (packed * sides), 1);
    const int num_integrals = form.num_integrals(type, 0);
    integrals_taken += num_integrals > 0;
    for (int i = 0; i < num_integrals; ++i)
    {
      const std::span<const std::int32_t> entities = form.domain(type, i, 0);
      for (std::size_t first = 0; first < entities.size(); first += run)
      {
        const auto part = entities.subspan(first, std::min(run, entities.size() - first));
        std::map<std::tuple<IntegralType, int, int>, dolfinx::fem::integral_data<double>>
            integral;
        integral.try_emplace({type, 0, 0}, form.kernel(type, i, 0),
                             std::vector(part.begin(), part.end()),
                             form.active_coeffs(type, i));
        assemble(Form(form.function_spaces(), std::move(integral), form.mesh(),
                      form.coefficients(), form.constants(),
                      form.needs_facet_permutations(), maps));
      }
    }
  }
  if (integrals_taken != form.integral_types().size())
    throw std::runtime_error("unsupported integral type");
}

/// Whether the dofs of a form's argument, placed from `first` on, are all this
/// rank's own and all lie within `size` rows, columns or entries.
bool fits(const Form& form, int argument, std::int64_t first, std::int64_t size)
{
  const DofMap& dofmap = *form.function_spaces().at(argument)->dofmap();
  return dofmap.index_map->num_ghosts() == 0 and first >= 0
         and first + std::int64_t(dofmap.index_map_bs()) * dofmap.index_map->size_local()
                 <= size;
}

/// Add each linear form's vector into its own slice of `b`, in parallel over
/// `blocks`: a form, and where in `b` its first dof is. No two may share an entry;
/// `b` is then what assembling them in turn gives, bit for bit. On one rank, where
/// a slice has no ghosts.
void assemble_block_vector_omp(
    nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu> b,
    const std::vector<std::tuple<const Form*, std::int64_t>>& blocks,
    const std::vector<const EntityMap*>& entity_maps, std::size_t max_packed_bytes)
{
  std::vector<const Form*> forms;
  for (const auto& [form, first] : blocks)
  {
    if (not form or not fits(*form, 0, first, b.size()))
      throw std::invalid_argument("a form, and a slice of the vector for it");
    forms.push_back(form);
  }
  // Tracks dolfinx 0.11: its public `assemble_vector` starts no `Timer`, unlike its
  // `assemble_matrix` (below), so it can be called from several threads. One added
  // to it would be a data race here, which the tests look for.
  for_each_form(forms,
                [&, data = b.data(), size = b.size()](std::size_t k)
                {
                  const std::span slice
                      = std::span(data, size).subspan(std::get<1>(blocks[k]));
                  for_each_part(*forms[k], entity_maps, max_packed_bytes,
                                [slice](const Form& part)
                                { dolfinx::fem::assemble_vector(slice, part); });
                });
}

/// Add each bilinear form's matrix into its own block of a `MATSEQAIJ` matrix
/// whose pattern is already stored, in parallel over `blocks`: a form, and the row
/// and the column of its first dofs. No two may share an entry; the matrix is then
/// what assembling them in turn gives, bit for bit.
///
/// Written into the matrix's own arrays, because PETSc does not allow two
/// threads to add values to one matrix, whatever entries they add to. What
/// arrives outside the pattern is treated as PETSc is told to treat it
/// (`MAT_IGNORE_ZERO_ENTRIES`, `MAT_NEW_NONZERO_ALLOCATION_ERR`): an exact zero
/// is skipped and anything else is an error. The caller assembles the matrix
/// afterwards, which tells PETSc that its values have changed.
void assemble_block_matrix_seqaij_omp(
    std::uintptr_t handle,
    const std::vector<std::tuple<const Form*, std::int64_t, std::int64_t>>& blocks,
    const std::vector<const EntityMap*>& entity_maps, std::size_t max_packed_bytes)
{
  Mat A = reinterpret_cast<Mat>(handle);
  PetscBool is_seqaij = PETSC_FALSE;
  PetscInt num_rows, num_columns;
  const PetscInt *row_offsets, *stored_columns;
  PetscScalar* values;
  if (PetscObjectTypeCompare(reinterpret_cast<PetscObject>(A), MATSEQAIJ, &is_seqaij)
          != PETSC_SUCCESS
      or not is_seqaij or MatGetSize(A, &num_rows, &num_columns) != PETSC_SUCCESS
      or MatSeqAIJGetCSRAndMemType(A, &row_offsets, &stored_columns, &values, nullptr)
             != PETSC_SUCCESS)
  {
    throw std::invalid_argument("a MATSEQAIJ matrix only");
  }
  std::vector<const Form*> forms;
  for (const auto& [form, row, column] : blocks)
  {
    if (not form or not fits(*form, 0, row, num_rows)
        or not fits(*form, 1, column, num_columns))
    {
      throw std::invalid_argument("a form, and a block of the matrix for it");
    }
    forms.push_back(form);
  }

  auto assemble = [&](std::size_t k)
  {
    const Form& form = *forms[k];
    const int bs0 = form.function_spaces()[0]->dofmap()->bs();
    const int bs1 = form.function_spaces()[1]->dofmap()->bs();
    auto add = [&, first_row = std::get<1>(blocks[k]), first_column = std::get<2>(blocks[k])](
                   std::span<const std::int32_t> dofs0,
                   std::span<const std::int32_t> dofs1, std::span<const double> element)
    {
      const double* value = element.data();
      for (std::int32_t dof0 : dofs0)
      {
        for (int k0 = 0; k0 < bs0; ++k0)
        {
          const PetscInt row = first_row + bs0 * dof0 + k0;
          const std::span stored(stored_columns + row_offsets[row],
                                 stored_columns + row_offsets[row + 1]);
          // The components of a dof are consecutive columns, so the entry after
          // the last one found is tried before the row is searched.
          auto entry = stored.end();
          for (std::int32_t dof1 : dofs1)
          {
            for (int k1 = 0; k1 < bs1; ++k1, ++value)
            {
              if (*value == 0.0)
                continue;
              const PetscInt column = first_column + bs1 * dof1 + k1;
              if (entry == stored.end() or ++entry == stored.end() or *entry != column)
                entry = std::ranges::lower_bound(stored, column);
              if (entry == stored.end() or *entry != column)
              {
                throw std::runtime_error("New nonzero at (" + std::to_string(row) + ", "
                                         + std::to_string(column)
                                         + "), outside the matrix's pattern");
              }
              values[row_offsets[row] + (entry - stored.begin())] += *value;
            }
          }
        }
      }
      return 0;
    };

    // dolfinx's public assemble_matrix, step for step, but for the Timer it
    // starts: a Timer writes to one log for the whole process, with no lock.
    //
    // Tracks dolfinx 0.11: `fem::assemble_matrix` (cpp/dolfinx/fem/assembler.h),
    // and the `impl` function under it, which is not public. A change to that
    // function's arguments does not compile; a step added to the public one is
    // noticed only if it changes the matrix the tests compare with dolfinx's.
    auto assemble_part = [&add](const Form& part)
    {
      const std::vector<double> constants = dolfinx::fem::pack_constants(part);
      auto coefficients = dolfinx::fem::allocate_coefficient_storage(part);
      dolfinx::fem::pack_coefficients(part, coefficients);
      const std::span x = part.mesh()->geometry().x();
      dolfinx::fem::impl::assemble_matrix<double, double, false>(
          add, part,
          md::mdspan<const double, md::extents<std::size_t, md::dynamic_extent, 3>>(
              x.data(), x.size() / 3, 3),
          std::span(constants), dolfinx::fem::make_coefficients_span(coefficients), {},
          {});
    };
    for_each_part(form, entity_maps, max_packed_bytes, assemble_part);
  };
  for_each_form(forms, assemble);
}

} // namespace

void register_h1_facet_traces(nb::module_& m)
{
  m.def(
      "push_petsc_error_recorder",
      []
      {
        recorded_errors.emplace_back();
        if (PetscPushErrorHandler(record_petsc_error, nullptr) != PETSC_SUCCESS)
        {
          recorded_errors.pop_back();
          throw std::runtime_error("PetscPushErrorHandler failed");
        }
      },
      "Record the first error PETSc reports from here on, whether or not its "
      "caller checks the code it returns.");
  m.def(
      "pop_petsc_error_recorder",
      []
      {
        std::string message;
        if (not recorded_errors.empty())
        {
          message = std::move(recorded_errors.back());
          recorded_errors.pop_back();
        }
        if (PetscPopErrorHandler() != PETSC_SUCCESS)
          throw std::runtime_error("PetscPopErrorHandler failed");
        return message;
      },
      "Stop recording, and return the first error recorded, empty if none.");
  m.def("create_facet_trace_sparsity_pattern_block",
        &create_facet_trace_sparsity_pattern_block, nb::arg("forms"),
        nb::arg("trace_dofs"),
        "dolfinx's finalised sparsity pattern of a block of bilinear forms, "
        "except that each facet integral couples only each argument's trace "
        "dofs, given per local facet (None: every dof of the cell).");
  m.def("assemble_block_vector_omp", &assemble_block_vector_omp,
        nb::arg("b").noconvert(), nb::arg("blocks"), nb::arg("entity_maps"),
        nb::arg("max_packed_bytes"),
        "Add each linear form's vector into its own slice of b, in parallel over "
        "the blocks (form, first entry), on one rank.");
  m.def("assemble_block_matrix_seqaij_omp", &assemble_block_matrix_seqaij_omp,
        nb::arg("handle"), nb::arg("blocks"), nb::arg("entity_maps"),
        nb::arg("max_packed_bytes"),
        "Add each bilinear form's matrix into its own block of a MATSEQAIJ "
        "matrix, in parallel over the blocks (form, first row, first column).");
}
