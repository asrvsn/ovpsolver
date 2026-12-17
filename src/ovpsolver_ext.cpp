#include <nanobind/nanobind.h>

namespace nb = nanobind;

void register_burgers(nb::module_ &m);
void register_h1_facet_traces(nb::module_ &m);

NB_MODULE(ovpsolver_ext, m) {
    m.doc() = "C++ kernels for the ovpsolver package";
    register_burgers(m);
    register_h1_facet_traces(m);
}
