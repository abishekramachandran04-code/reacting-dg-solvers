#include "ElementMatrices.h"
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace reactive
{
ElementMatrices::ElementMatrices(unsigned degree, unsigned fluid_points, unsigned chemistry_points)
    : fluid_gauss_points(fluid_points),
      chemistry_gauss_points(chemistry_points ? chemistry_points : degree + 1),
      p(degree), nb((p + 1) * (p + 1) * (p + 1)), fe(p)
{
  if ((fluid_points && fluid_points < p + 1) || chemistry_gauss_points < p + 1 ||
      fluid_points > 32 || chemistry_gauss_points > 32)
    throw std::runtime_error("Gauss point counts must be at least degree+1 and at most 32");
  support = fe.get_unit_support_points();
  for (const auto &x : support)
    if (std::find(line_nodes.begin(), line_nodes.end(), x[0]) == line_nodes.end())
      line_nodes.push_back(x[0]);
  std::sort(line_nodes.begin(), line_nodes.end());
  tensor_nodes.resize(nb);
  barycentric_weights.assign(p + 1, 1.);
  for (unsigned i = 0; i <= p; ++i)
    for (unsigned j = 0; j <= p; ++j)
      if (i != j)
        barycentric_weights[i] /= line_nodes[i] - line_nodes[j];
  for (unsigned a = 0; a < nb; ++a)
  {
    std::array<unsigned, 3> ijk{};
    for (unsigned d = 0; d < 3; ++d)
      ijk[d] = std::find(line_nodes.begin(), line_nodes.end(), support[a][d]) - line_nodes.begin();
    tensor_nodes[(ijk[0] * (p + 1) + ijk[1]) * (p + 1) + ijk[2]] = a;
  }
  for (unsigned d = 0; d < 3; ++d)
  {
    directional_anchor[d].resize(nb);
    for (unsigned a = 0; a < nb; ++a)
    {
      unsigned best = a;
      for (unsigned b = 0; b < nb; ++b)
      {
        bool same = true;
        for (unsigned j = 0; j < 3; ++j)
          if (j != d)
            same &= std::abs(support[a][j] - support[b][j]) < 1e-14;
        if (same && support[b][d] < support[best][d])
          best = b;
      }
      directional_anchor[d][a] = best;
    }
  }
  dealii::Triangulation<3> mesh;
  dealii::GridGenerator::hyper_cube(mesh);
  const auto cell = mesh.begin_active();
  const auto fill = [&](const dealii::Quadrature<3> &q, std::vector<BasisEvaluation> &out)
  {
    dealii::FEValues<3> v(fe, q,
                          dealii::update_values | dealii::update_gradients |
                              dealii::update_JxW_values | dealii::update_quadrature_points);
    v.reinit(cell);
    out.resize(q.size());
    for (unsigned n = 0; n < q.size(); ++n)
    {
      auto &b = out[n];
      b.point = q.point(n);
      b.weight = v.JxW(n);
      b.values.resize(nb);
      for (auto &g : b.gradients)
        g.resize(nb);
      for (unsigned a = 0; a < nb; ++a)
      {
        b.values[a] = v.shape_value(a, n);
        for (unsigned d = 0; d < 3; ++d)
          b.gradients[d][a] = v.shape_grad(a, n)[d];
      }
      tensor_basis(b);
    }
  };
  std::vector<BasisEvaluation> exact;
  fill(dealii::QGauss<3>(std::max(2u, p + 3)), exact);
  mass.reinit(nb, nb);
  mean_weights.assign(nb, 0);
  for (const auto &b : exact)
    for (unsigned a = 0; a < nb; ++a)
    {
      mean_weights[a] += b.weight * b.values[a];
      for (unsigned c = 0; c < nb; ++c)
        mass(a, c) += b.weight * b.values[a] * b.values[c];
    }
  inverse_mass = mass;
  inverse_mass.gauss_jordan();
  for (const auto &x : support)
    nodal.push_back(evaluate(x));
  for (unsigned d = 0; d < 3; ++d)
  {
    derivative[d].reinit(nb, nb);
    derivative_rows[d].resize(nb);
    for (unsigned a = 0; a < nb; ++a)
      for (unsigned b = 0; b < nb; ++b)
      {
        bool same = true;
        for (unsigned j = 0; j < 3; ++j)
          if (j != d && std::abs(support[a][j] - support[b][j]) > 1e-14)
            same = false;
        derivative[d](a, b) = same ? nodal[a].gradients[d][b] : 0.;
        if (derivative[d](a, b) != 0)
          derivative_rows[d][a].emplace_back(b, derivative[d](a, b));
      }
  }
  if (fluid_points)
    fill(dealii::QGauss<3>(fluid_points), fluid);
  else
    fill(dealii::QGaussLobatto<3>(std::max(2u, p + 1)), fluid);
  fill(dealii::QGauss<3>(chemistry_gauss_points), chemistry);
  fill(dealii::QGauss<3>(p + 2), speed);
  const dealii::QGaussLobatto<2> fq(std::max(2u, p + 1));
  dealii::FEFaceValues<3> fv(fe, fq,
                             dealii::update_values | dealii::update_gradients |
                                 dealii::update_JxW_values | dealii::update_quadrature_points);
  for (unsigned f = 0; f < 6; ++f)
  {
    fv.reinit(cell, f);
    auto &out = faces[f];
    out.resize(fq.size());
    for (unsigned q = 0; q < fq.size(); ++q)
    {
      auto &b = out[q];
      b.point = fv.quadrature_point(q);
      b.weight = fv.JxW(q);
      b.values.resize(nb);
      for (auto &g : b.gradients)
        g.resize(nb);
      for (unsigned a = 0; a < nb; ++a)
      {
        b.values[a] = fv.shape_value(a, q);
        for (unsigned d = 0; d < 3; ++d)
          b.gradients[d][a] = fv.shape_grad(a, q)[d];
      }
      tensor_basis(b);
    }
  }
  // At GLL support nodes, snap interpolation roundoff to its exact nodal value.
  for (auto *set : {&fluid, &chemistry, &speed})
    for (auto &b : *set)
      for (auto &v : b.values)
      {
        if (std::abs(v) < 1e-14)
          v = 0;
        else if (std::abs(v - 1) < 1e-14)
          v = 1;
      }
  for (auto &face : faces)
    for (auto &b : face)
      for (auto &v : b.values)
      {
        if (std::abs(v) < 1e-14)
          v = 0;
        else if (std::abs(v - 1) < 1e-14)
          v = 1;
      }
  // Pair opposite faces by physical tangential coordinates, independent of FE face orientation.
  for (unsigned f = 0; f < 6; f += 2)
  {
    auto original = faces[f + 1];
    for (unsigned q = 0; q < faces[f].size(); ++q)
    {
      bool found = false;
      for (const auto &b : original)
      {
        bool same = true;
        for (unsigned d = 0; d < 3; ++d)
          if (d != f / 2)
            same &= std::abs(b.point[d] - faces[f][q].point[d]) < 1e-14;
        if (same)
        {
          faces[f + 1][q] = b;
          found = true;
          break;
        }
      }
      if (!found)
        throw std::runtime_error("Cannot pair reference faces");
    }
  }
  for (unsigned f = 0; f < 6; ++f)
  {
    const unsigned nf = faces[f].size();
    // Integrate the interpolated face polynomial exactly, including transverse
    // products. Using only diagonal GLL weights here with a full 3D mass inverse
    // spuriously magnifies transverse high modes.
    face_mass[f].reinit(nf, nf);
    const dealii::QGauss<2> exact_face(p + 1);
    dealii::FEFaceValues<3> ef(fe, exact_face, dealii::update_values | dealii::update_JxW_values);
    ef.reinit(cell, f);
    for (unsigned q = 0; q < nf; ++q)
      for (unsigned a = 0; a < nb; ++a)
        if (faces[f][q].values[a] == 1)
          faces[f][q].node = a;
    for (unsigned q = 0; q < exact_face.size(); ++q)
      for (unsigned a = 0; a < nf; ++a)
        for (unsigned b = 0; b < nf; ++b)
          face_mass[f](a, b) +=
              ef.JxW(q) * ef.shape_value(faces[f][a].node, q) * ef.shape_value(faces[f][b].node, q);
    // Q0 has one coefficient and four face samples; its face interpolant is
    // constant. Distribute its exact integral uniformly over those samples.
    if (p == 0)
      for (unsigned a = 0; a < nf; ++a)
        for (unsigned b = 0; b < nf; ++b)
          face_mass[f](a, b) = 1. / (nf * nf);
    dealii::FullMatrix<double> face_test(nb, nf), grad_test(nb, nf);
    for (unsigned a = 0; a < nb; ++a)
      for (unsigned q = 0; q < nf; ++q)
        for (unsigned r = 0; r < nf; ++r)
          face_test(a, q) += faces[f][r].values[a] * face_mass[f](r, q);
    lift[f].reinit(nb, nf);
    inverse_mass.mmult(lift[f], face_test);
    lift_columns[f].resize(nf);
    for (unsigned a = 0; a < nb; ++a)
      for (unsigned q = 0; q < nf; ++q)
      {
        bool same = true;
        for (unsigned j = 0; j < 3; ++j)
          if (j != f / 2 && std::abs(support[a][j] - faces[f][q].point[j]) > 1e-14)
            same = false;
        if (p > 0 && !same)
          lift[f](a, q) = 0;
        if (lift[f](a, q) != 0)
          lift_columns[f][q].emplace_back(a, lift[f](a, q));
      }
    for (unsigned d = 0; d < 3; ++d)
    {
      grad_test = 0;
      for (unsigned a = 0; a < nb; ++a)
        for (unsigned q = 0; q < nf; ++q)
          for (unsigned r = 0; r < nf; ++r)
            grad_test(a, q) += faces[f][r].gradients[d][a] * face_mass[f](r, q);
      adjoint_lift[f][d].reinit(nb, nf);
      inverse_mass.mmult(adjoint_lift[f][d], grad_test);
      adjoint_columns[f][d].resize(nf);
      for (unsigned a = 0; a < nb; ++a)
        for (unsigned q = 0; q < nf; ++q)
        {
          bool same = true;
          for (unsigned j = 0; j < 3; ++j)
            if (j != f / 2 && j != d && std::abs(support[a][j] - faces[f][q].point[j]) > 1e-14)
              same = false;
          if (p > 0 && !same)
            adjoint_lift[f][d](a, q) = 0;
          if (adjoint_lift[f][d](a, q) != 0)
            adjoint_columns[f][d][q].emplace_back(a, adjoint_lift[f][d](a, q));
        }
    }
  }
  if (fluid_points)
  {
    // Store the full-mass weak-form contractions, including overintegrated
    // transverse face products. No diagonal/lumped mass or MatrixFree API.
    for (unsigned d = 0; d < 3; ++d)
    {
      dealii::FullMatrix<double> weak(nb, fluid.size());
      for (unsigned a = 0; a < nb; ++a)
        for (unsigned q = 0; q < fluid.size(); ++q)
          weak(a, q) = fluid[q].weight * fluid[q].gradients[d][a];
      weak_volume[d].reinit(nb, fluid.size());
      inverse_mass.mmult(weak_volume[d], weak);
    }
    const dealii::QGauss<2> face_rule(fluid_points);
    dealii::FEFaceValues<3> face_values(fe, face_rule,
        dealii::update_values | dealii::update_gradients | dealii::update_JxW_values |
        dealii::update_quadrature_points);
    for (unsigned f = 0; f < 6; ++f)
    {
      face_values.reinit(cell, f);
      for (unsigned q = 0; q < face_rule.size(); ++q)
      {
        auto b = evaluate(face_values.quadrature_point(q));
        b.weight = face_values.JxW(q);
        integration_faces[f].push_back(std::move(b));
      }
    }
    for (unsigned f = 0; f < 6; f += 2)
    {
      const auto original = integration_faces[f + 1];
      for (unsigned q = 0; q < integration_faces[f].size(); ++q)
      {
        bool found = false;
        for (const auto &b : original)
        {
          bool same = true;
          for (unsigned d = 0; d < 3; ++d)
            if (d != f / 2)
              same &= std::abs(b.point[d] - integration_faces[f][q].point[d]) < 1e-14;
          if (same)
          {
            integration_faces[f + 1][q] = b;
            found = true;
            break;
          }
        }
        if (!found)
          throw std::runtime_error("Cannot pair overintegrated faces");
      }
    }
    for (unsigned f = 0; f < 6; ++f)
    {
      const auto &points = integration_faces[f];
      dealii::FullMatrix<double> test(nb, points.size());
      for (unsigned a = 0; a < nb; ++a)
        for (unsigned q = 0; q < points.size(); ++q)
          test(a, q) = points[q].weight * points[q].values[a];
      integration_lift[f].reinit(nb, points.size());
      inverse_mass.mmult(integration_lift[f], test);
      for (unsigned d = 0; d < 3; ++d)
      {
        for (unsigned a = 0; a < nb; ++a)
          for (unsigned q = 0; q < points.size(); ++q)
            test(a, q) = points[q].weight * points[q].gradients[d][a];
        integration_adjoint[f][d].reinit(nb, points.size());
        inverse_mass.mmult(integration_adjoint[f][d], test);
      }
    }
  }
  chemistry_projection.reinit(nb, chemistry.size());
  for (unsigned a = 0; a < nb; ++a)
    for (unsigned q = 0; q < chemistry.size(); ++q)
      for (unsigned b = 0; b < nb; ++b)
        chemistry_projection(a, q) +=
            inverse_mass(a, b) * chemistry[q].weight * chemistry[q].values[b];
  chemistry_point_coordinates = nb == chemistry.size();
  for (const auto &b : chemistry)
    chemistry_shapes.push_back(b.values);
  if (chemistry_point_coordinates)
    for (unsigned q = 0; q < nb; ++q)
      for (unsigned r = 0; r < nb; ++r)
      {
        double entry = 0;
        for (unsigned a = 0; a < nb; ++a)
          entry += chemistry[q].values[a] * chemistry_projection(a, r);
        chemistry_point_coordinates &= std::abs(entry - (q == r ? 1. : 0.)) < 2e-11;
      }
  fluid_grid = make_grid(fluid);
  nodal_grid = make_grid(nodal);
  speed_grid = make_grid(speed);
  for (unsigned f = 0; f < 6; ++f)
    if (!integration_faces[f].empty())
      integration_face_grids[f] = make_grid(integration_faces[f]);
  const auto append_checks = [&](const std::vector<BasisEvaluation> &points)
  {
    if (points.empty()) return;
    check_grids.push_back(make_grid(points));
    for (const auto &b : points) checks.push_back(b.values);
  };
  for (const auto *set : {&fluid, &chemistry, &speed})
    append_checks(*set);
  for (const auto &face : faces)
    append_checks(face);
  for (const auto &face : integration_faces)
    append_checks(face);
  append_checks(nodal);
  const unsigned dense = std::max(8u, 4 * p + 4);
  std::vector<BasisEvaluation> dense_points;
  dense_points.reserve(dense * dense * dense);
  for (unsigned k = 0; k < dense; ++k)
    for (unsigned j = 0; j < dense; ++j)
      for (unsigned i = 0; i < dense; ++i)
        dense_points.push_back(evaluate(Point(double(i) / (dense - 1), double(j) / (dense - 1),
                                              double(k) / (dense - 1))));
  append_checks(dense_points);
}
TensorGrid ElementMatrices::make_grid(const std::vector<BasisEvaluation> &points) const
{
  TensorGrid grid;
  std::array<State, 3> coordinates;
  // Affine FE face mapping can differ in the last bit between tangential
  // points. Identify reference tensor lines with the same tolerance used for
  // opposite-face pairing; distinct quadrature abscissae remain well separated.
  const auto same = [](double a, double b) { return std::abs(a - b) < 1e-14; };
  for (unsigned d = 0; d < 3; ++d)
  {
    for (const auto &b : points)
      if (std::none_of(coordinates[d].begin(), coordinates[d].end(),
                       [&](double x) { return same(x, b.point[d]); }))
        coordinates[d].push_back(b.point[d]);
    std::sort(coordinates[d].begin(), coordinates[d].end());
    grid.values[d].reinit(coordinates[d].size(), p + 1);
    grid.gradients[d].reinit(coordinates[d].size(), p + 1);
    for (unsigned i = 0; i < coordinates[d].size(); ++i)
    {
      const auto b = std::find_if(points.begin(), points.end(), [&](const auto &b)
                                 { return same(b.point[d], coordinates[d][i]); });
      for (unsigned a = 0; a <= p; ++a)
      {
        grid.values[d](i, a) = b->line_values[d][a];
        grid.gradients[d](i, a) = b->line_gradients[d][a];
      }
    }
  }
  if (coordinates[0].size() * coordinates[1].size() * coordinates[2].size() != points.size())
    throw std::runtime_error("Interpolation points are not a Cartesian tensor grid (degree " +
        std::to_string(p) + ", points " + std::to_string(points.size()) + ")");
  grid.point_index.resize(points.size());
  for (unsigned q = 0; q < points.size(); ++q)
  {
    std::array<unsigned, 3> i;
    for (unsigned d = 0; d < 3; ++d)
      i[d] = std::find_if(coordinates[d].begin(), coordinates[d].end(),
          [&](double x) { return same(x, points[q].point[d]); }) - coordinates[d].begin();
    grid.point_index[(i[0] * coordinates[1].size() + i[1]) * coordinates[2].size() + i[2]] = q;
  }
  return grid;
}

void ElementMatrices::sample_grid(const double *coeff, unsigned nc, const TensorGrid &grid,
                                  const Velocity &h, double *out,
                                  const std::array<double *, 3> &g, State &scratch) const
{
  const unsigned n = p + 1, mx = grid.values[0].m(), my = grid.values[1].m(), mz = grid.values[2].m();
  const bool gradients = g[0] != nullptr;
  const unsigned sx = mx * n * n, sy = mx * my * n;
  scratch.resize(2 * sx + 3 * sy);
  double *x = scratch.data(), *dx = x + sx, *y = dx + sx, *dy = y + sy, *yx = dy + sy;
  for (unsigned component = 0; component < nc; ++component)
  {
    const double *c = coeff + component * nb;
    for (unsigned ix = 0; ix < mx; ++ix)
      for (unsigned j = 0; j < n; ++j)
        for (unsigned k = 0; k < n; ++k)
        {
          const unsigned t = (ix * n + j) * n + k;
          const double anchor = c[tensor_nodes[j * n + k]];
          double value = anchor, derivative = 0;
          for (unsigned i = 1; i < n; ++i)
          {
            const double delta = c[tensor_nodes[(i * n + j) * n + k]] - anchor;
            value += delta * grid.values[0](ix, i);
            if (gradients) derivative += delta * grid.gradients[0](ix, i);
          }
          x[t] = value; dx[t] = derivative;
        }
    for (unsigned ix = 0; ix < mx; ++ix)
      for (unsigned iy = 0; iy < my; ++iy)
        for (unsigned k = 0; k < n; ++k)
        {
          const unsigned t = (ix * my + iy) * n + k, anchor = ix * n * n + k;
          y[t] = x[anchor]; dy[t] = 0; yx[t] = dx[anchor];
          for (unsigned j = 1; j < n; ++j)
          {
            y[t] += (x[anchor + j * n] - x[anchor]) * grid.values[1](iy, j);
            if (gradients)
            {
              dy[t] += (x[anchor + j * n] - x[anchor]) * grid.gradients[1](iy, j);
              yx[t] += (dx[anchor + j * n] - dx[anchor]) * grid.values[1](iy, j);
            }
          }
        }
    for (unsigned ix = 0; ix < mx; ++ix)
      for (unsigned iy = 0; iy < my; ++iy)
        for (unsigned iz = 0; iz < mz; ++iz)
        {
          const unsigned t = (ix * my + iy) * n;
          const unsigned q = grid.point_index[(ix * my + iy) * mz + iz] * nc + component;
          double value = y[t], gx = yx[t], gy = dy[t], gz = 0;
          for (unsigned k = 1; k < n; ++k)
          {
            value += (y[t + k] - y[t]) * grid.values[2](iz, k);
            if (gradients)
            {
              gx += (yx[t + k] - yx[t]) * grid.values[2](iz, k);
              gy += (dy[t + k] - dy[t]) * grid.values[2](iz, k);
              gz += (y[t + k] - y[t]) * grid.gradients[2](iz, k);
            }
          }
          out[q] = value;
          if (gradients) { g[0][q] = gx / h[0]; g[1][q] = gy / h[1]; g[2][q] = gz / h[2]; }
        }
  }
}

void ElementMatrices::sample_checks(const double *coeff, unsigned nc, State &values, State &scratch) const
{
  values.resize(checks.size() * nc);
  std::size_t offset = 0;
  for (const auto &grid : check_grids)
  {
    sample_grid(coeff, nc, grid, {{1, 1, 1}}, values.data() + offset, {{nullptr, nullptr, nullptr}}, scratch);
    offset += grid.size() * nc;
  }
}
BasisEvaluation ElementMatrices::evaluate(const Point &x) const
{
  BasisEvaluation b;
  b.point = x;
  b.values.resize(nb);
  for (auto &g : b.gradients)
    g.resize(nb);
  for (unsigned a = 0; a < nb; ++a)
  {
    b.values[a] = fe.shape_value(a, x);
    const auto g = fe.shape_grad(a, x);
    for (unsigned d = 0; d < 3; ++d)
      b.gradients[d][a] = g[d];
  }
  for (unsigned a = 0; a < nb; ++a)
    if (x.distance(support[a]) < 1e-14)
    {
      std::fill(b.values.begin(), b.values.end(), 0);
      b.values[a] = 1;
      b.node = a;
      break;
    }
  tensor_basis(b);
  return b;
}
void ElementMatrices::tensor_basis(BasisEvaluation &b) const
{
  for (unsigned d = 0; d < 3; ++d)
  {
    auto &value = b.line_values[d];
    auto &gradient = b.line_gradients[d];
    value.assign(p + 1, 0.);
    gradient.assign(p + 1, 0.);
    bool matched = false;
    for (unsigned i = 0; i <= p; ++i)
      if (std::abs(b.point[d] - line_nodes[i]) < 1e-14)
      {
        value[i] = 1.;
        for (unsigned j = 0; j <= p; ++j)
          if (j != i)
          {
            gradient[j] = barycentric_weights[j] /
                          (barycentric_weights[i] * (line_nodes[i] - line_nodes[j]));
            gradient[i] -= gradient[j];
          }
        matched = true;
        break;
      }
    if (!matched)
    {
      double denominator = 0, derivative_sum = 0;
      for (unsigned i = 0; i <= p; ++i)
      {
        const double distance = b.point[d] - line_nodes[i];
        value[i] = barycentric_weights[i] / distance;
        denominator += value[i];
        derivative_sum += value[i] / distance;
      }
      for (unsigned i = 0; i <= p; ++i)
      {
        value[i] /= denominator;
        gradient[i] = value[i] * (derivative_sum / denominator - 1 / (b.point[d] - line_nodes[i]));
      }
    }
  }
}
void ElementMatrices::sample_tensor(const double *coeff, unsigned nc, const BasisEvaluation &b,
                                    const Velocity &h, State &U, Gradient *g, State &scratch) const
{
  // Successive contractions with stored one-dimensional interpolation matrices.
  // Anchor subtraction makes constant extruded directions cancel exactly.
  const unsigned n = p + 1;
  scratch.resize(2 * n * n + 3 * n);
  double *x = scratch.data(), *dx = x + n * n, *y = dx + n * n,
         *dy = y + n, *yx = dy + n;
  U.resize(nc);
  if (g)
    for (auto &v : *g)
      v.resize(nc);
  for (unsigned component = 0; component < nc; ++component)
  {
    const double *c = coeff + component * nb;
    for (unsigned j = 0; j < n; ++j)
      for (unsigned k = 0; k < n; ++k)
      {
        const double anchor = c[tensor_nodes[j * n + k]];
        double value = anchor, derivative = 0;
        for (unsigned i = 1; i < n; ++i)
        {
          const double difference = c[tensor_nodes[(i * n + j) * n + k]] - anchor;
          value += difference * b.line_values[0][i];
          if (g)
            derivative += difference * b.line_gradients[0][i];
        }
        x[j * n + k] = value;
        dx[j * n + k] = derivative;
      }
    for (unsigned k = 0; k < n; ++k)
    {
      y[k] = x[k];
      dy[k] = 0;
      yx[k] = dx[k];
      for (unsigned j = 1; j < n; ++j)
      {
        y[k] += (x[j * n + k] - x[k]) * b.line_values[1][j];
        if (g)
        {
          dy[k] += (x[j * n + k] - x[k]) * b.line_gradients[1][j];
          yx[k] += (dx[j * n + k] - dx[k]) * b.line_values[1][j];
        }
      }
    }
    U[component] = y[0];
    double gx = yx[0], gy = dy[0], gz = 0;
    for (unsigned k = 1; k < n; ++k)
    {
      U[component] += (y[k] - y[0]) * b.line_values[2][k];
      if (g)
      {
        gx += (yx[k] - yx[0]) * b.line_values[2][k];
        gy += (dy[k] - dy[0]) * b.line_values[2][k];
        gz += (y[k] - y[0]) * b.line_gradients[2][k];
      }
    }
    if (g)
    {
      (*g)[0][component] = gx / h[0];
      (*g)[1][component] = gy / h[1];
      (*g)[2][component] = gz / h[2];
    }
  }
}
std::vector<State> ElementMatrices::extrema_checks(const std::vector<State> &nodes) const
{
  std::vector<State> result;
  if (p != 2)
    return result;
  const unsigned nc = nodes.front().size();
  const auto value = [&](const Point &x, unsigned k)
  {
    const auto b = evaluate(x);
    double v = 0;
    for (unsigned a = 0; a < nb; ++a)
    {
      double c = k < nc ? nodes[a][k] : nodes[a][0];
      if (k == nc)
        for (unsigned l = 5; l < nc; ++l)
          c -= nodes[a][l];
      v += b.values[a] * c;
    }
    return v;
  };
  // All tensor support/chemistry lines. These augment the finite sampling set;
  // they do not claim a global positivity proof for a multivariate polynomial.
  State line = {0, .5, 1};
  const dealii::QGauss<1> q(chemistry_gauss_points);
  for (const auto &x : q.get_points())
    line.push_back(x[0]);
  if (fluid_gauss_points && fluid_gauss_points != chemistry_gauss_points)
  {
    const dealii::QGauss<1> fluid_rule(fluid_gauss_points);
    for (const auto &x : fluid_rule.get_points())
      line.push_back(x[0]);
  }
  for (unsigned d = 0; d < 3; ++d)
    for (double a : line)
      for (double b : line)
        for (unsigned k = 0; k <= nc; ++k)
        {
          Point x;
          x[(d + 1) % 3] = a;
          x[(d + 2) % 3] = b;
          x[d] = 0;
          const double l = value(x, k);
          x[d] = .5;
          const double m = value(x, k);
          x[d] = 1;
          const double r = value(x, k);
          const double A = 2 * (r - 2 * m + l), B = r - l - A;
          if (std::abs(A) > 1e-30)
          {
            const double t = -B / (2 * A);
            if (t > 0 && t < 1)
            {
              x[d] = t;
              result.push_back(evaluate(x).values);
            }
          }
        }
  return result;
}
} // namespace reactive
