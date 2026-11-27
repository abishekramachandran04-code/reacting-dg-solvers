#include "TestSupport.h"
#include <iostream>
namespace reactive::tests
{
void dimensional_reduction(const Mechanism &m)
{
  Physics p(m, false);
  Transport tr(m, p);
  Boundary b(p);
  const auto Y = mixture(m);
  const double pi = std::acos(-1.);
  auto thin = box();
  thin.cells = {{2, 2, 1}};
  thin.upper[2] = 1e-8;
  auto thick = thin;
  thick.upper[2] = .001;
  for (auto method : {ViscousGradient::conservative_chain_rule, ViscousGradient::nodal_primitive})
   for (bool gauss : {false, true})
    for (unsigned degree = 0; degree <= 3; ++degree)
    {
      DGOperator a(p, b, degree, thin, &tr, 0, FluxType::hllc, method,
                   gauss ? degree+2 : 0, gauss ? degree+2 : 0),
          c(p, b, degree, thick, &tr, 0, FluxType::hllc, method,
                   gauss ? degree+2 : 0, gauss ? degree+2 : 0);
      DGOperator::Vector u, v, ra, rc;
      const auto field = [&](const Point &x)
      {
        const double tx = 2 * pi * x[0] / thin.upper[0], ty = 2 * pi * x[1] / thin.upper[1];
        return p.conservative(.4 * (1 + .01 * std::sin(tx + ty)),
                              {{7 + std::sin(tx), 3 + std::cos(ty), 0}},
                              1300 + 3 * std::cos(tx - ty), Y);
      };
      a.project_initial(u, field);
      c.project_initial(v, field);
      for (unsigned part = 0; part < 2; ++part)
      {
        if (part == 0)
        {
          a.apply_explicit(u, ra, 0);
          c.apply_explicit(v, rc, 0);
        }
        else
        {
          a.apply_diffusion(u, ra);
          c.apply_diffusion(v, rc);
        }
        double error = 0, scale = 1;
        for (unsigned i = 0; i < ra.size(); ++i)
        {
          error = std::max(error, std::abs(ra[i] - rc[i]));
          scale = std::max(scale, std::abs(rc[i]));
        }
        std::cout << "slab p=" << degree << " part=" << part
                  << " error=" << parallel::maximum(error) / parallel::maximum(scale) << std::endl;
        require(parallel::maximum(error) / parallel::maximum(scale) < 2e-9,
                "Planar residual depends on slab thickness, p=" + std::to_string(degree) +
                    " part=" + std::to_string(part) + " relative=" +
                    std::to_string(parallel::maximum(error) / parallel::maximum(scale)));
        double zvariation = 0;
        for (unsigned cell = 0; cell < a.n_cells(); ++cell)
          for (unsigned q = 0; q < a.element().chemistry.size(); ++q)
          {
            auto x = a.element().chemistry[q].point;
            const auto base = a.sample(ra, cell, x);
            x[2] = .5;
            const auto mid = a.sample(ra, cell, x);
            for (unsigned k = 0; k < base.size(); ++k)
              zvariation = std::max(zvariation, std::abs(base[k] - mid[k]));
          }
        require(parallel::maximum(zvariation) / parallel::maximum(scale) < 2e-9,
                "Planar residual creates transverse variation");
      }
    }
}
} // namespace reactive::tests
