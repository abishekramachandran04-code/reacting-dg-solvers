#include "TestSupport.h"
namespace reactive::tests
{
void mpi(const Mechanism &m)
{
  const auto s = box();
  Mesh mesh(s);
  const unsigned stride = 3;
  ParallelVector v(mesh.local_cells() * stride);
  for (unsigned c = 0; c < mesh.local_cells(); ++c)
    for (unsigned k = 0; k < stride; ++k)
      v[c * stride + k] = 100 * (mesh.first_cell() + c) + k;
  mesh.exchange(v, stride);
  bool good = true;
  for (unsigned c = 0; c < mesh.local_cells(); ++c)
    for (unsigned f = 0; f < 6; ++f)
    {
      const auto g = mesh.neighbor(mesh.first_cell() + c, f);
      const auto *u = mesh.coefficients(v, g, stride);
      for (unsigned k = 0; k < stride; ++k)
        good &= u[k] == 100 * g + k;
    }
  require(good, "Three-axis halo polynomial exchange");
  auto odd = s;
  odd.cells = {{5, 1, 1}};
  Mesh uneven(odd);
  ParallelVector w(uneven.local_cells() * stride);
  for (unsigned c = 0; c < uneven.local_cells(); ++c)
    for (unsigned k = 0; k < stride; ++k)
      w[c * stride + k] = 100 * (uneven.first_cell() + c) + k;
  uneven.exchange(w, stride);
  good = true;
  for (unsigned c = 0; c < uneven.local_cells(); ++c)
    for (unsigned f = 0; f < 6; ++f)
    {
      const auto g = uneven.neighbor(uneven.first_cell() + c, f);
      const auto *u = uneven.coefficients(w, g, stride);
      for (unsigned k = 0; k < stride; ++k)
        good &= u[k] == 100 * g + k;
    }
  require(good, "Uneven decomposition / one-cell periodic halo");
  bool caught = false;
  try
  {
    parallel::collective(
        [&]
        {
          if (parallel::rank() + 1 == parallel::size())
            throw std::runtime_error("intentional collective failure");
        });
  }
  catch (const std::exception &e)
  {
    caught = std::string(e.what()).find("intentional collective failure") != std::string::npos;
  }
  require(caught, "Failure was not propagated to every rank");
  Physics p(m, false);
  Boundary b(p);
  DGOperator op(p, b, 1, odd);
  DGOperator::Vector field, r;
  op.project_initial(
      field, [&](const Point &x)
      { return p.conservative(.4 + .01 * x[0] / odd.upper[0], {{17, 3, 2}}, 1300, mixture(m)); });
  op.apply_explicit(field, r, 0);
  const auto conserved = op.integral(r);
  double max = 0;
  for (double x : conserved)
    max = std::max(max, std::abs(x));
  require(max < 1e-7, "Uneven MPI conservative face assembly");
  auto recovery_mesh = s;
  recovery_mesh.periodic[0] = false;
  Transport transport(m, p);
  Boundary recovery_boundary(p);
  const auto constant = p.conservative(.6, {{7, 3, 2}}, 1300, mixture(m));
  bool fail = true;
  recovery_boundary.faces[0].fluid = BoundaryType::prescribed;
  recovery_boundary.faces[0].data = [&](const Point &, double)
  {
    if (fail && parallel::rank() + 1 == parallel::size())
      throw std::runtime_error("intentional in-flight face failure");
    return constant;
  };
  DGOperator recovery(p, recovery_boundary, 1, recovery_mesh, &transport, 2, FluxType::lf,
                      ViscousGradient::nodal_primitive);
  DGOperator::Vector state, rhs;
  recovery.project_initial(state, [&](const Point &) { return constant; });
  caught = false;
  try
  {
    recovery.apply_transport_rhs(state, rhs);
  }
  catch (const std::exception &error)
  {
    caught =
        std::string(error.what()).find("intentional in-flight face failure") != std::string::npos;
  }
  require(caught, "An in-flight face error was not propagated collectively");
  fail = false;
  recovery.apply_transport_rhs(state, rhs);
  require(rhs.linfty_norm() < 1e-8, "Face buffers did not recover after a rejected residual");
  DGOperator gauss_recovery(p,recovery_boundary,1,recovery_mesh,&transport,2,FluxType::lf,
                            ViscousGradient::nodal_primitive,3,4);
  gauss_recovery.project_initial(state,[&](const Point &){return constant;});
  fail=true; caught=false;
  try {gauss_recovery.apply_transport_rhs(state,rhs);}
  catch(const std::exception &error)
  {
    caught=std::string(error.what()).find("intentional in-flight face failure")!=std::string::npos;
  }
  require(caught,"Overintegrated in-flight failure was not collective");
  fail=false;
  gauss_recovery.apply_transport_rhs(state,rhs);
  require(rhs.linfty_norm()<1e-8,"Overintegrated face buffers did not recover after rejection");
}
} // namespace reactive::tests
