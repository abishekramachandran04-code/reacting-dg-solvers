#include "DGOperator.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
namespace reactive
{
void DGOperator::apply_diffusion(const Vector &v, Vector &r, bool probe, double time) const
{
  apply_transport(v, r, false, has_diffusion(), probe, time);
}
void DGOperator::apply_implicit(const Vector &v, Vector &r, bool probe, double time) const
{
  apply_chemistry(v, r, probe);
  if (has_diffusion())
  {
    apply_diffusion(v, scratch, probe, time);
    r += scratch;
  }
}
void DGOperator::initialize_diffusion_bound()
{
  if (!has_diffusion())
    return;
  using Matrix = dealii::FullMatrix<double>;
  Matrix volume(nb, nb);
  std::array<Matrix, 6> internal, neighbor, physical;
  const auto &h = mesh.spacing();
  const double df = double(degree() + 1) * (degree() + 1);
  for (unsigned d = 0; d < 3; ++d)
  {
    Matrix weighted(nb, nb), stiffness(nb, nb);
    matrices.mass.mmult(weighted, matrices.derivative[d]);
    matrices.derivative[d].Tmmult(stiffness, weighted);
    volume.add(-mesh.volume() / (h[d] * h[d]), stiffness);
  }
  for (unsigned f = 0; f < 6; ++f)
  {
    internal[f].reinit(nb, nb);
    neighbor[f].reinit(nb, nb);
    physical[f].reinit(nb, nb);
    const unsigned d = f / 2;
    const double n = f % 2 ? 1 : -1;
    for (unsigned i = 0; i < matrices.faces[f].size(); ++i)
      for (unsigned j = 0; j < matrices.faces[f].size(); ++j)
      {
        const auto &q = matrices.faces[f][i], &t = matrices.faces[f][j],
                   &r = matrices.faces[f ^ 1][j];
        const double w = mesh.face_area(f) * matrices.face_mass[f](i, j) / h[d];
        for (unsigned a = 0; a < nb; ++a)
          for (unsigned b = 0; b < nb; ++b)
          {
            internal[f](a, b) +=
                w * (.5 * n * (q.values[a] * t.gradients[d][b] + q.gradients[d][a] * t.values[b]) -
                     .5 * eta * df * q.values[a] * t.values[b]);
            neighbor[f](a, b) +=
                w * (.5 * n * (q.values[a] * r.gradients[d][b] - q.gradients[d][a] * r.values[b]) +
                     .5 * eta * df * q.values[a] * r.values[b]);
            const auto mode = boundary.faces[f].viscous;
            if (mode == TransportBoundary::prescribed)
              physical[f](a, b) +=
                  w * (n * (q.values[a] * t.gradients[d][b] + q.gradients[d][a] * t.values[b]) -
                       eta * df * q.values[a] * t.values[b]);
            else if (mode == TransportBoundary::extrapolate)
              physical[f](a, b) += w * n * q.values[a] * t.gradients[d][b];
          }
      }
  }
  std::map<unsigned, double> cached;
  for (unsigned c = 0; c < n_cells(); ++c)
  {
    unsigned mask = 0;
    for (unsigned f = 0; f < 6; ++f)
      if (mesh.neighbor(mesh.first_cell() + c, f) >= 0)
        mask |= 1u << f;
    if (!cached.count(mask))
    {
      Matrix diagonal = volume, A(nb, nb);
      std::array<Matrix, 6> off;
      for (unsigned f = 0; f < 6; ++f)
      {
        diagonal.add(1, (mask & (1u << f)) ? internal[f] : physical[f]);
        off[f].reinit(nb, nb);
        if (mask & (1u << f))
        {
          matrices.inverse_mass.mmult(off[f], neighbor[f]);
          off[f] *= 1 / mesh.volume();
        }
      }
      matrices.inverse_mass.mmult(A, diagonal);
      A *= 1 / mesh.volume();
      double bound = 0;
      for (unsigned a = 0; a < nb; ++a)
      {
        double row = 0;
        for (unsigned b = 0; b < nb; ++b)
        {
          row += std::abs(A(a, b));
          for (const auto &m : off)
            row += std::abs(m(a, b));
        }
        bound = std::max(bound, row);
      }
      cached[mask] = bound;
    }
    scalar_diffusion_bound = std::max(scalar_diffusion_bound, cached[mask]);
  }
  scalar_diffusion_bound = parallel::maximum(scalar_diffusion_bound);
}
double DGOperator::explicit_diffusion_timestep(const Vector &v, double safety) const
{
  return explicit_transport_timesteps(v, .15, safety, true).second;
}
} // namespace reactive
