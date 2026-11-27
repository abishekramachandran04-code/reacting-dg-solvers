#include "TestSupport.h"
namespace reactive::tests
{
void mass(const Mechanism &)
{
  for (unsigned p = 0; p <= 3; ++p)
  {
    ElementMatrices e(p);
    const unsigned n = e.size();
    dealii::FullMatrix<double> product(n, n);
    e.mass.mmult(product, e.inverse_mass);
    for (unsigned a = 0; a < n; ++a)
      for (unsigned b = 0; b < n; ++b)
        close(product(a, b), a == b ? 1. : 0., 5e-11, "Full exact mass inverse");
    require(e.chemistry_point_coordinates, "V*P identity not recognized");
    // Full-mass SBP identity, including exact transverse face products.
    for (unsigned d = 0; d < 3; ++d)
    {
      dealii::FullMatrix<double> md(n, n), dtm(n, n);
      e.mass.mmult(md, e.derivative[d]);
      e.derivative[d].Tmmult(dtm, e.mass);
      for (unsigned a = 0; a < n; ++a)
        for (unsigned b = 0; b < n; ++b)
        {
          double surface = 0;
          for (unsigned side = 0; side < 2; ++side)
          {
            const unsigned f = 2 * d + side;
            for (unsigned q = 0; q < e.faces[f].size(); ++q)
              for (unsigned r = 0; r < e.faces[f].size(); ++r)
                surface += (side ? 1. : -1.) * e.faces[f][q].values[a] * e.face_mass[f](q, r) *
                           e.faces[f][r].values[b];
          }
          close(md(a, b) + dtm(a, b), surface, 3e-11, "Full-mass 3D SBP identity");
        }
    }
    if (p > 0)
    {
      require(e.fluid.size() == n, "Tensor GLL fluid node count");
      bool nodal = true;
      for (const auto &q : e.fluid)
      {
        unsigned ones = 0;
        for (double value : q.values)
        {
          if (value == 1)
            ++ones;
          else
            nodal &= value == 0;
        }
        nodal &= ones == 1;
      }
      require(nodal, "DG support points do not coincide with fluid GLL points");
    }
    double sum = 0;
    for (double w : e.mean_weights)
      sum += w;
    close(sum, 1, 1e-12, "Mean weights");
    for (unsigned a = 0; a < n; ++a)
    {
      double projected = 0;
      for (unsigned q = 0; q < e.chemistry.size(); ++q)
      {
        const auto x = e.chemistry[q].point;
        projected += e.chemistry_projection(a, q) * std::pow(x[0] * x[1] * x[2], p);
      }
      const auto x = e.support_points()[a];
      close(projected, std::pow(x[0] * x[1] * x[2], p), 5e-11, "Tensor Qp full-mass projection");
    }
    for (unsigned f = 0; f < 6; ++f)
      for (unsigned q = 0; q < e.faces[f].size(); ++q)
        for (unsigned d = 0; d < 3; ++d)
          if (d != f / 2)
            close(e.faces[f][q].point[d], e.faces[f ^ 1][q].point[d], 1e-14,
                  "Opposite face ordering");
    if (p > 0)
    {
      bool off_diagonal = false;
      for (unsigned a = 0; a < n; ++a)
        for (unsigned b = 0; b < n; ++b)
          if (a != b && std::abs(e.mass(a, b)) > 1e-10)
            off_diagonal = true;
      require(off_diagonal, "Evolution mass was lumped");
    }
    else
      for (unsigned d = 0; d < 3; ++d)
        close(e.support_points()[0][d], .5, 1e-14, "p0 support midpoint");
  }
}
} // namespace reactive::tests
