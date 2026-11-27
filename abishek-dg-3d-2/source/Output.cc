#include "Output.h"
#include "TaylorGreenDiagnostics.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace reactive
{
namespace
{
std::string rank_name(unsigned rank)
{
  std::ostringstream s;
  s << std::setw(5) << std::setfill('0') << rank;
  return s.str();
}
std::string quote(const std::string &s)
{
  std::string out = "\"";
  for (unsigned char c : s)
  {
    if (c == '\"' || c == '\\')
    {
      out += '\\';
      out += c;
    }
    else if (c == '\n')
      out += "\\n";
    else if (c == '\r')
      out += "\\r";
    else if (c == '\t')
      out += "\\t";
    else if (c >= 32)
      out += c;
  }
  return out + '\"';
}
std::vector<std::string> names(const Mechanism &m)
{
  std::vector<std::string> n = {"rho", "rhou", "rhov", "rhow", "rhoE"};
  for (unsigned k = 0; k + 1 < m.n_species(); ++k)
    n.push_back("rhoY_" + m.all_species()[k].name);
  return n;
}
} // namespace
Output::Output(const DGOperator &o, const Mechanism &m, const std::string &d, bool snapshots,
               bool csv_snapshots)
    : op(o), mechanism(m), directory(d), snapshots_enabled(snapshots), csv_enabled(csv_snapshots)
{
  parallel::collective(
      [&]
      {
        if (parallel::rank() == 0)
        {
          std::filesystem::create_directories(d);
          std::ofstream f(d + "/history.csv");
          f.exceptions(std::ios::badbit | std::ios::failbit);
          f << "step,time,dt,rejected,newton_iterations,gmres_iterations,jacobian_products,"
               "preconditioner_builds,chemistry_cells,chemistry_linear_solves,step_seconds,T_min,T_"
               "max";
          for (const auto &n : names(m))
            f << ",integral_" << n;
          f << ",dt_advection,dt_diffusion,dt_chemistry,dt_combined,time_star,dt_star,wall_"
               "seconds\n";
        }
      });
}
void Output::write_csv(const DGOperator::Vector &v, const std::string &name) const
{
  const auto global = parallel::all_gather(State(v.begin(), v.end()));
  parallel::collective(
      [&]
      {
        if (parallel::rank() != 0)
          return;
        std::ofstream f(directory + "/" + name + ".csv");
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f << std::setprecision(17);
        f << "cell,node,x,y,z";
        for (const auto &n : names(mechanism))
          f << ',' << n;
        f << ",u,v,w,T,p";
        for (const auto &s : mechanism.all_species())
          f << ",Y_" << s.name;
        f << '\n';
        const unsigned nb = op.basis_size(), nc = op.n_components();
        for (unsigned c = 0; c < op.global_n_cells(); ++c)
          for (unsigned a = 0; a < nb; ++a)
          {
            const auto x = op.grid().point(c, op.element().support_points()[a]);
            State U(nc);
            for (unsigned k = 0; k < nc; ++k)
              U[k] = global[(c * nc + k) * nb + a];
            const auto p = op.gas().primitive(U);
            f << c << ',' << a << ',' << x[0] << ',' << x[1] << ',' << x[2];
            for (double x : U)
              f << ',' << x;
            for (double x : p.velocity)
              f << ',' << x;
            f << ',' << p.T << ',' << p.p;
            for (double y : p.Y)
              f << ',' << y;
            f << '\n';
          }
      });
}
void Output::write_vtu(const DGOperator::Vector &v, const std::string &name, double time) const
{
  const auto fields = names(mechanism);
  const unsigned subdiv = std::max(1u, op.degree()), side = subdiv + 1;
  const unsigned points_per_cell = side * side * side, subcells = subdiv * subdiv * subdiv;
  const unsigned np = op.n_cells() * points_per_cell, ne = op.n_cells() * subcells;
  parallel::collective(
      [&]
      {
        const std::string filename =
            directory + "/" + name + "." + rank_name(parallel::rank()) + ".vtu";
        std::ofstream f(filename);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f << std::setprecision(17);
        f << "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
             "byte_order=\"LittleEndian\"><UnstructuredGrid>\n";
        f << "<FieldData><DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" "
             "format=\"ascii\">"
          << time << "</DataArray></FieldData>\n";
        f << "<Piece NumberOfPoints=\"" << np << "\" NumberOfCells=\"" << ne
          << "\">\n<Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" "
             "format=\"ascii\">\n";
        std::vector<State> values;
        values.reserve(np);
        for (unsigned c = 0; c < op.n_cells(); ++c)
          for (unsigned k = 0; k < side; ++k)
            for (unsigned j = 0; j < side; ++j)
              for (unsigned i = 0; i < side; ++i)
              {
                const Point u(double(i) / subdiv, double(j) / subdiv, double(k) / subdiv);
                const auto x = op.grid().point(op.first_global_cell() + c, u);
                f << x[0] << ' ' << x[1] << ' ' << x[2] << '\n';
                State U = op.sample(v, c, u);
                const auto p = op.gas().primitive(U);
                for (double z : p.velocity)
                  U.push_back(z);
                U.push_back(p.T);
                U.push_back(p.p);
                for (double y : p.Y)
                  U.push_back(y);
                values.push_back(std::move(U));
              }
        f << "</DataArray></Points><Cells>\n<DataArray type=\"Int64\" Name=\"connectivity\" "
             "format=\"ascii\">\n";
        for (unsigned c = 0; c < op.n_cells(); ++c)
          for (unsigned k = 0; k < subdiv; ++k)
            for (unsigned j = 0; j < subdiv; ++j)
              for (unsigned i = 0; i < subdiv; ++i)
              {
                const unsigned n = c * points_per_cell + i + side * (j + side * k);
                f << n << ' ' << n + 1 << ' ' << n + 1 + side << ' ' << n + side << ' '
                  << n + side * side << ' ' << n + side * side + 1 << ' '
                  << n + side * side + side + 1 << ' ' << n + side * side + side << '\n';
              }
        f << "</DataArray><DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";
        for (unsigned i = 1; i <= ne; ++i)
          f << 8ull * i << ' ';
        f << "</DataArray><DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
        for (unsigned i = 0; i < ne; ++i)
          f << "12 ";
        f << "</DataArray></Cells><PointData>\n";
        auto allnames = fields;
        for (const auto *n : {"u", "v", "w", "T", "p"})
          allnames.push_back(n);
        for (const auto &s : mechanism.all_species())
          allnames.push_back("Y_" + s.name);
        for (unsigned k = 0; k < allnames.size(); ++k)
        {
          f << "<DataArray type=\"Float64\" Name=\"" << allnames[k] << "\" format=\"ascii\">\n";
          for (const auto &U : values)
            f << U[k] << ' ';
          f << "\n</DataArray>\n";
        }
        f << "</PointData></Piece></UnstructuredGrid></VTKFile>\n";
        if (parallel::rank() == 0)
        {
          std::ofstream master(directory + "/" + name + ".pvtu");
          master.exceptions(std::ios::badbit | std::ios::failbit);
          master << "<?xml version=\"1.0\"?><VTKFile type=\"PUnstructuredGrid\" version=\"0.1\" "
                    "byte_order=\"LittleEndian\"><PUnstructuredGrid GhostLevel=\"0\"><PPointData>";
          for (const auto &n : allnames)
            master << "<PDataArray type=\"Float64\" Name=\"" << n << "\"/>";
          master << "</PPointData><PPoints><PDataArray type=\"Float64\" "
                    "NumberOfComponents=\"3\"/></PPoints>";
          for (unsigned r = 0; r < parallel::size(); ++r)
            master << "<Piece Source=\"" << name << '.' << rank_name(r) << ".vtu\"/>";
          master << "</PUnstructuredGrid></VTKFile>\n";
        }
      });
}
void Output::snapshot(const DGOperator::Vector &u, const std::string &name, double time) const
{
  if (!snapshots_enabled)
    return;
  write_vtu(u, name, time);
  if (csv_enabled)
    write_csv(u, name);
}
void Output::enable_tgv(const TaylorGreenSettings &settings)
{
  tgv = settings;
  tgv_enabled = true;
  parallel::collective(
      [&]
      {
        if (parallel::rank() != 0)
          return;
        std::ofstream f(directory + "/tgv_history.csv");
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f << "step,time,time_star,dt,kinetic_energy,kinetic_energy_star,enstrophy,enstrophy_star,"
             "viscous_dissipation,viscous_dissipation_star,solenoidal_dissipation,dilatational_"
             "dissipation,pressure_dilatation,pressure_dilatation_star,mean_heat_release,rho_min,T_"
             "min,T_max,max_mach,enstrophy_lifted,enstrophy_lifted_star,"
             "enstrophy_lifting_self,enstrophy_lifting_self_star,enstrophy_lifting_cross,enstrophy_lifting_cross_star,"
             "enstrophy_density_weighted,enstrophy_density_weighted_star,"
             "enstrophy_lifted_density_weighted,enstrophy_lifted_density_weighted_star,"
             "viscous_dissipation_lifted,viscous_dissipation_lifted_star,"
             "pressure_dilatation_lifted,pressure_dilatation_lifted_star,"
             "solenoidal_dissipation_lifted,solenoidal_dissipation_lifted_star,"
             "dilatational_dissipation_lifted,dilatational_dissipation_lifted_star\n";
      });
}
void Output::record(const DGOperator::Vector &u, unsigned step, double time, double dt,
                    unsigned rejected, const StepStatistics &s) const
{
  const auto inventory = op.integral(u);
  const auto diagnostic =
      tgv_enabled ? taylor_green_statistics(op, mechanism, u) : TaylorGreenStatistics{};
  double tmin = std::numeric_limits<double>::infinity(), tmax = 0;
  if (tgv_enabled)
  {
    tmin = diagnostic.min_temperature;
    tmax = diagnostic.max_temperature;
  }
  else
    parallel::collective(
        [&]
        {
          for (unsigned c = 0; c < op.n_cells(); ++c)
            for (const auto &b : op.element().chemistry)
            {
              const auto p = op.gas().primitive(op.sample(u, c, b.point));
              tmin = std::min(tmin, p.T);
              tmax = std::max(tmax, p.T);
            }
        });
  if (!tgv_enabled)
  { tmin = parallel::minimum(tmin); tmax = parallel::maximum(tmax); }
  const auto &i = s.implicit;
  double maxima[] = {double(i.newton_iterations), double(i.gmres_iterations), double(i.jacobian_products),
                     double(i.preconditioner_builds), s.total_seconds};
  double sums[] = {double(i.chemistry_cells), double(i.chemistry_linear_solves)};
  parallel::maximum(maxima, 5); parallel::sum(sums, 2);
  const double newton = maxima[0], gmres = maxima[1], products = maxima[2], builds = maxima[3],
               elapsed = maxima[4], cells = sums[0], solves = sums[1];
  parallel::collective(
      [&]
      {
        if (parallel::rank() != 0)
          return;
        std::ofstream f(directory + "/history.csv", std::ios::app);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f << std::setprecision(17);
        f << step << ',' << time << ',' << dt << ',' << rejected << ',' << newton << ',' << gmres
          << ',' << products << ',' << builds << ',' << cells << ',' << solves << ',' << elapsed
          << ',' << tmin << ',' << tmax;
        for (double x : inventory)
          f << ',' << x;
        const double tau = tgv_enabled ? tgv.length_scale / tgv.velocity_scale : 1.;
        f << ',' << s.limits.advection << ',' << s.limits.diffusion << ',' << s.limits.chemistry
          << ',' << s.limits.combined << ',' << time / tau << ',' << dt / tau << ','
          << s.wall_seconds << '\n';
      });
  if (tgv_enabled)
    parallel::collective(
        [&]
        {
          if (parallel::rank() != 0)
            return;
          std::ofstream f(directory + "/tgv_history.csv", std::ios::app);
          f.exceptions(std::ios::badbit | std::ios::failbit);
          const double tau = tgv.length_scale / tgv.velocity_scale,
                       Kref = tgv.reference_density * tgv.velocity_scale * tgv.velocity_scale;
          const double Eref = Kref / tau, Oref = tgv.velocity_scale * tgv.velocity_scale /
                                                 (tgv.length_scale * tgv.length_scale);
          f << std::setprecision(17) << step << ',' << time << ',' << time / tau << ',' << dt << ','
            << diagnostic.kinetic_energy << ',' << diagnostic.kinetic_energy / Kref << ','
            << diagnostic.enstrophy << ',' << diagnostic.enstrophy / Oref << ','
            << diagnostic.viscous_dissipation << ',' << diagnostic.viscous_dissipation / Eref << ','
            << diagnostic.solenoidal_dissipation << ',' << diagnostic.dilatational_dissipation
            << ',' << diagnostic.pressure_dilatation << ',' << diagnostic.pressure_dilatation / Eref
            << ',' << diagnostic.heat_release << ',' << diagnostic.min_density << ','
            << diagnostic.min_temperature << ',' << diagnostic.max_temperature << ','
            << diagnostic.max_mach << ',' << diagnostic.enstrophy_lifted << ',' << diagnostic.enstrophy_lifted / Oref
            << ',' << diagnostic.enstrophy_lifting_self << ',' << diagnostic.enstrophy_lifting_self / Oref
            << ',' << diagnostic.enstrophy_lifting_cross << ',' << diagnostic.enstrophy_lifting_cross / Oref
            << ',' << diagnostic.enstrophy_density_weighted << ','
            << diagnostic.enstrophy_density_weighted / (tgv.reference_density * Oref)
            << ',' << diagnostic.enstrophy_lifted_density_weighted << ','
            << diagnostic.enstrophy_lifted_density_weighted / (tgv.reference_density * Oref)
            << ',' << diagnostic.viscous_dissipation_lifted << ',' << diagnostic.viscous_dissipation_lifted / Eref
            << ',' << diagnostic.pressure_dilatation_lifted << ',' << diagnostic.pressure_dilatation_lifted / Eref
            << ',' << diagnostic.solenoidal_dissipation_lifted << ',' << diagnostic.solenoidal_dissipation_lifted / Eref
            << ',' << diagnostic.dilatational_dissipation_lifted << ',' << diagnostic.dilatational_dissipation_lifted / Eref
            << '\n';
        });
}
void Output::status(bool completed, double time, unsigned steps, unsigned rejected, double seconds,
                    const std::string &error) const
{
  const auto &correction=op.correction_totals();
  double counts[]={double(correction.checked_cells),double(correction.species_cells),
      double(correction.dependent_cells),double(correction.clipped_nodes),
      double(correction.thermodynamic_cells),double(correction.certified_cells),
      double(correction.density_cells),double(correction.full_state_cells)};
  parallel::sum(counts,8);
  double maxima[]={correction.max_mass_fraction_undershoot,correction.max_clip_mass_fraction_change,
      correction.max_post_clip_mean_error,correction.max_precorrection_mean_error};
  parallel::maximum(maxima,4);
  const double species_factor=parallel::minimum(correction.min_species_factor),
               thermal_factor=parallel::minimum(correction.min_thermal_factor),
               density_factor=parallel::minimum(correction.min_density_factor),
               full_state_factor=parallel::minimum(correction.min_full_state_factor);
  parallel::collective(
      [&]
      {
        if (parallel::rank() != 0)
          return;
        std::ofstream f(directory + "/status.json");
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f << std::setprecision(17);
        f << "{\n  \"completed\": " << (completed ? "true" : "false") << ",\n  \"time\": " << time
          << ",\n  \"steps\": " << steps << ",\n  \"rejected_steps\": " << rejected
          << ",\n  \"wall_seconds\": " << seconds << ",\n  \"mpi_ranks\": " << parallel::size()
          << ",\n  \"error\": " << quote(error) << "\n}\n";
        std::ofstream correction_file(directory+"/correction_statistics.json");
        correction_file.exceptions(std::ios::badbit|std::ios::failbit);
        correction_file<<std::setprecision(17)
          <<"{\"scope\":\"Completed cell repairs including initial state and rejected stage attempts\","
          <<"\"correction\":"<<quote(positivity::method_name(op.correction_method()))<<','
          <<"\"checked_cells\":"<<counts[0]<<",\"species_cells\":"<<counts[1]
          <<",\"dependent_cells\":"<<counts[2]<<",\"clipped_nodes\":"<<counts[3]
          <<",\"thermodynamic_cells\":"<<counts[4]<<",\"certified_cells\":"<<counts[5]
          <<",\"density_cells\":"<<counts[6]<<",\"full_state_cells\":"<<counts[7]
          <<",\"min_species_factor\":"<<species_factor<<",\"min_thermal_factor\":"<<thermal_factor
          <<",\"min_density_factor\":"<<density_factor<<",\"min_full_state_factor\":"<<full_state_factor
          <<",\"max_mass_fraction_undershoot\":"<<maxima[0]
          <<",\"max_clip_mass_fraction_change\":"<<maxima[1]
          <<",\"max_post_clip_mean_error\":"<<maxima[2]
          <<",\"max_precorrection_mean_error\":"<<maxima[3]<<"}\n";
      });
}
} // namespace reactive
