#include "Parameters.h"
#include "InitialCondition.h"
#include "TimeIntegrator.h"
#include "Output.h"
#include <cantera/thermo/ThermoPhase.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

int main(int argc, char **argv)
{
  using namespace reactive;
  parallel::Session mpi(argc, argv);
  if (argc < 2 || argc % 2 != 0 || std::string(argv[1]) == "--help")
  {
    std::cout << "Usage: reactive_euler_3d case.prm [--viscous-gradients "
                 "conservative_chain_rule|nodal_primitive] [--fluid-quadrature gll|gauss] "
                 "[--fluid-gauss-points N] [--chemistry-gauss-points N]\n"
                 "[--correction aswin|ching]\n"
                 "Gauss counts are per direction; 0 selects fluid 2p+4 or chemistry p+1.\n"
                 "Paths in case.prm are relative to the "
                 "working "
                 "directory.\n";
    return argc == 2 ? 0 : 1;
  }
  double time = 0;
  unsigned steps = 0, rejected = 0;
  std::unique_ptr<Output> output;
  const auto start = std::chrono::steady_clock::now();
  const auto seconds = [&]
  { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
  try
  {
    Parameters p;
    Mechanism m;
    parallel::collective(
        [&]
        {
          p.read(argv[1]);
          for (int i = 2; i < argc; i += 2)
          {
            const std::string key = argv[i], value = argv[i + 1];
            if (key == "--viscous-gradients")
              p.viscous_gradients = parse_viscous_gradient(value);
            else if (key == "--correction")
              p.correction = positivity::parse_method(value);
            else if (key == "--fluid-quadrature")
            {
              p.fluid_quadrature = value;
              if (value == "gll") p.fluid_gauss_points = 0;
            }
            else if (key == "--fluid-gauss-points" || key == "--chemistry-gauss-points")
            {
              std::size_t parsed = 0;
              const auto count = std::stoul(value, &parsed);
              if (parsed != value.size() || count > 32)
                throw std::runtime_error("Invalid Gauss point count");
              if (key == "--fluid-gauss-points")
              {
                p.fluid_gauss_points = count;
                p.fluid_quadrature = "gauss";
              }
              else p.chemistry_gauss_points = count;
            }
            else
              throw std::runtime_error("Unknown executable option");
          }
          p.validate_quadrature();
          m.load(p.mechanism);
        });
    Physics gas(m, p.reacting);
    parallel::collective(
        [&]
        {
          if (p.property_model == "constant")
          {
            auto &reference = m.thermo();
            if (p.composition_basis == "mole")
              reference.setState_TPX(p.temperature, p.pressure, p.composition);
            else
              reference.setState_TPY(p.temperature, p.pressure, p.composition);
            State Y(m.n_species());
            reference.getMassFractions(Y.data());
            gas.use_constant_properties(p.temperature, reference.density(), Y);
          }
        });
    Transport transport(m, gas);
    Boundary boundary(gas);
    std::unique_ptr<InitialCondition> initial;
    parallel::collective(
        [&]
        {
          initial = std::make_unique<InitialCondition>(p, m, gas);
          for (unsigned f = 0; f < 6; ++f)
          {
            boundary.faces[f].fluid = p.fluid_boundary[f];
            boundary.faces[f].viscous = p.transport_boundary[f];
            boundary.faces[f].data = [&, f](const Point &x, double)
            {
              auto U = (*initial)(x);
              if (p.boundary_pressure[f] > 0)
              {
                const auto v = gas.primitive(U);
                U = gas.conservative_from_pressure(v.rho, v.velocity, p.boundary_pressure[f], v.Y);
              }
              return U;
            };
          }
        });
    DGOperator op(gas, boundary, p.degree, p.mesh, p.diffusion ? &transport : nullptr, p.br2_eta,
                  p.flux, p.viscous_gradients, p.fluid_points(), p.chemistry_points(), p.correction);
    op.set_correction_diagnostic_directory(p.output);
    DGOperator::Vector solution;
    op.project_initial(solution, [&](const Point &x) { return (*initial)(x); });
    op.enforce_positivity(solution);
    TimeIntegrator integrator(op, p.method);
    output = std::make_unique<Output>(op, m, p.output, p.snapshots, p.csv_snapshots);
    if (p.initial == "taylor_green")
      output->enable_tgv(p.tgv);
    parallel::collective(
        [&]
        {
          if (parallel::rank() == 0)
          {
            const auto target = std::filesystem::path(p.output) / "input.prm";
            if (std::filesystem::weakly_canonical(argv[1]) !=
                std::filesystem::weakly_canonical(target))
              std::filesystem::copy_file(argv[1], target,
                                         std::filesystem::copy_options::overwrite_existing);
            std::ofstream f(p.output + "/configuration.json");
            f.exceptions(std::ios::badbit | std::ios::failbit);
            f << "{\"dimension\":3,\"degree\":" << p.degree
              << ",\"components\":" << op.n_components() << ",\"cells\":" << op.global_n_cells()
              << ",\"integrator\":\"" << time_method_name(p.method) << "\",\"flux\":\""
              << flux_type_name(p.flux) << "\",\"viscous_gradients\":\""
              << viscous_gradient_name(p.viscous_gradients)
              << "\",\"transport_storage\":\"packed_reusable\",\"mass\":\"exact\",\"initial_"
                 "projection\":\"nodal\",\"correction\":\"" << positivity::method_name(p.correction) << "\","
                 "\"correction_implementation\":\"" << positivity::implementation_name(p.correction) << "\","
                 "\"correction_preserves_precorrection_means\":" << (p.correction==positivity::Method::ching?"true":"false") << ','
              << "\"correction_entropy_limiter\":false,\"correction_changes_stage_organization\":false,"
                 "\"br2_flux_switching\":false,\"paper_full_scheme_reproduced\":false,"
                 "\"fluid_quadrature\":\"" << p.fluid_quadrature
              << "\",\"fluid_gauss_points_per_direction\":" << p.fluid_points()
              << ",\"fluid_operator\":\""
              << (p.fluid_points() ? "full_mass_overintegrated_weak" : "matched_full_mass_nodal")
              << "\",\"chemistry_quadrature\":\""
              << (p.chemistry_points() == p.degree + 1 ? "gauss_p_plus_1" : "gauss")
              << "\",\"chemistry_gauss_points_per_direction\":" << p.chemistry_points()
              << ",\"chemistry_point_coordinates\":"
              << (op.chemistry_is_collocated() ? "true" : "false") << ",\"br2_eta\":" << p.br2_eta
              << ",\"snapshots\":" << (p.snapshots ? "true" : "false")
              << ",\"csv_snapshots\":" << (p.csv_snapshots ? "true" : "false")
              << ",\"history_every_steps\":" << p.history_every << ",\"property_model\":\""
              << p.property_model << "\"";
            if (p.initial == "taylor_green")
              f << ",\"tgv_diagnostics\":{\"schema_version\":2,"
                   "\"raw_gradient\":\"conservative_chain_rule\","
                   "\"lifted_gradient\":\"raw_plus_central_velocity_trace_lifting\","
                   "\"lifting_mass\":\"exact_full\",\"lifting_quadrature\":\"selected_fluid_faces\","
                   "\"lifting_br2_penalty_scaled\":false,\"periodic_faces_exchanged\":true,"
                   "\"enstrophy_weighting\":\"unweighted_and_density_weighted\","
                   "\"exact_discrete_energy_budget\":false}";
            if (gas.properties().enabled)
            {
              const auto &c = gas.properties();
              f << std::setprecision(17) << ",\"constant_properties\":{\"R\":" << c.R
                << ",\"cv\":" << c.cv << ",\"cp\":" << c.cp << ",\"gamma\":" << c.cp / c.cv
                << ",\"energy_offset\":" << c.energy_offset << ",\"viscosity\":" << c.viscosity
                << ",\"conductivity\":" << c.conductivity
                << ",\"Pr\":" << c.viscosity * c.cp / c.conductivity
                << ",\"reference_temperature\":" << c.reference_temperature
                << ",\"reference_density\":" << c.reference_density
                << ",\"species_diffusion\":false}";
            }
            f << "}\n";
          }
        });
    output->status(false, time, steps, rejected, seconds());
    output->snapshot(solution, "initial", time);
    output->record(solution, 0, 0, 0, 0, {});
    std::cout << "3D Q" << p.degree << ", " << op.global_n_cells() << " hexahedra, "
              << parallel::size() << " ranks, " << time_method_name(p.method) << '\n';
    double retry_cap = std::numeric_limits<double>::infinity();
    while (time < p.final_time && steps < p.max_steps)
    {
      const auto limits =
          p.dt > 0 ? TimeStepLimits{}
                   : integrator.timestep_limits(solution, p.cfl, p.diffusion_cfl, p.chemistry_cfl);
      double dt =
          std::min(p.dt > 0 ? p.dt : std::min(limits.combined, p.dt_max), p.final_time - time);
      if (p.dt <= 0)
        dt = std::min(dt, retry_cap);
      const auto saved = solution;
      bool accepted = false;
      std::string failure;
      for (unsigned attempt = 0; attempt <= p.max_retries; ++attempt)
      {
        if (!(dt > 0 && time + dt > time))
          throw std::runtime_error("Time step underflow");
        solution = saved;
        try
        {
          integrator.step(solution, time, dt);
          accepted = true;
          break;
        }
        catch (const std::exception &e)
        {
          failure = e.what();
          solution = saved;
          ++rejected;
          if (p.dt > 0)
            break;
          dt *= .5;
          retry_cap = dt;
          if (parallel::rank() == 0)
            std::cerr << "Retry at t=" << time << " dt=" << dt << ": " << failure << std::endl;
        }
      }
      if (!accepted)
        throw std::runtime_error("Step rejected: " + failure);
      time += dt;
      if (std::isfinite(retry_cap))
        retry_cap = 1.05 * dt;
      ++steps;
      if (steps % p.history_every == 0 || time >= p.final_time)
      {
        auto statistics = integrator.last_step_statistics();
        statistics.limits = limits;
        statistics.wall_seconds = seconds();
        output->record(solution, steps, time, dt, rejected, statistics);
      }
      if (steps % p.output_every == 0)
      {
        std::ostringstream name;
        name << "step_" << std::setw(8) << std::setfill('0') << steps;
        output->snapshot(solution, name.str(), time);
        output->status(false, time, steps, rejected, seconds());
        std::cout << "step=" << steps << " t=" << std::setprecision(12) << time << " dt=" << dt
                  << " dt_adv=" << limits.advection << " dt_diff=" << limits.diffusion
                  << " rejected=" << rejected << std::endl;
      }
    }
    if (time < p.final_time)
      throw std::runtime_error("Maximum step count reached before final time");
    output->snapshot(solution, "final", time);
    output->status(true, time, steps, rejected, seconds());
    std::cout << "Completed at t=" << time << " in " << steps << " steps\n";
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << e.what() << '\n';
    if (output)
      try
      {
        output->status(false, time, steps, rejected, seconds(), e.what());
      }
      catch (...)
      {
      }
    return 1;
  }
}
