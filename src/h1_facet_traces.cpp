// The C++ half of ovpsolver.fem.h1_facet_traces: dolfinx's sparsity pattern of
// a block of bilinear forms, except that a facet integral couples only the dofs
// of each argument that span its trace on the facet, which the caller gives per
// local facet of a cell. Which dofs those are, and why every other basis
// function's entries are zero, is decided in Python (for an argument read only
// by an H1 trace: the facet's closure dofs); this inserts what it is given, from
// dolfinx's own forms, dofmaps and integration domains. Also what a matrix made
// from such a pattern needs while dolfinx's assembler still adds whole element
// tensors into it: the pattern stored before anything is assembled, and the
// PETSc errors dolfinx's release build does not check recorded.

#include <dolfinx/common/IndexMap.h>
#include <dolfinx/fem/DofMap.h>
#include <dolfinx/fem/Form.h>
#include <dolfinx/fem/FunctionSpace.h>
#include <dolfinx/fem/sparsitybuild.h>
#include <dolfinx/fem/utils.h>
#include <dolfinx/la/SparsityPattern.h>
#include <dolfinx/mesh/cell_types.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <petscmat.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace
{
using Form = dolfinx::fem::Form<double, double>;
using dolfinx::fem::DofMap;
using dolfinx::fem::IntegralType;
using dolfinx::la::SparsityPattern;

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

/// Store an explicit zero at every entry of `pattern` in the matrix created
/// from it, and assemble it, so that what the matrix stores is the pattern
/// from the start rather than whatever its first assembly happens to write.
void insert_pattern_zeros(std::uintptr_t handle, const SparsityPattern& pattern)
{
  Mat A = reinterpret_cast<Mat>(handle);
  if (pattern.block_size(0) != 1 or pattern.block_size(1) != 1)
    throw std::runtime_error("a pattern with unit block size only");

  const auto [columns, offsets] = pattern.graph();
  const std::vector<std::int64_t> global = pattern.column_indices();
  const std::int64_t first = pattern.index_map(0)->local_range()[0];
  std::vector<PetscInt> row_columns;
  std::vector<PetscScalar> zeros;
  for (std::int32_t row = 0; row < pattern.index_map(0)->size_local(); ++row)
  {
    row_columns.clear();
    for (std::int64_t k = offsets[row]; k < offsets[row + 1]; ++k)
      row_columns.push_back(static_cast<PetscInt>(global[columns[k]]));
    if (row_columns.empty())
      continue;
    zeros.resize(std::max(zeros.size(), row_columns.size()), 0.0);
    const PetscInt global_row = static_cast<PetscInt>(first + row);
    if (MatSetValues(A, 1, &global_row, static_cast<PetscInt>(row_columns.size()),
                     row_columns.data(), zeros.data(), INSERT_VALUES)
        != PETSC_SUCCESS)
    {
      throw std::runtime_error("MatSetValues failed while storing the pattern");
    }
  }
  if (MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY) != PETSC_SUCCESS
      or MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY) != PETSC_SUCCESS)
  {
    throw std::runtime_error("MatAssembly failed while storing the pattern");
  }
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
  m.def("insert_pattern_zeros", &insert_pattern_zeros, nb::arg("handle"),
        nb::arg("pattern"),
        "Store an explicit zero at every entry of the pattern a matrix was "
        "created from, and assemble it.");
}
