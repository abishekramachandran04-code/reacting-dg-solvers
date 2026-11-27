// Initial interpolation/diagnostic audit only: no residual or time-integrator calls.
#include "Parameters.h"
#include "InitialCondition.h"
#include "TaylorGreenDiagnostics.h"
#include "VelocityLifting.h"
#include <cantera/thermo/ThermoPhase.h>
#include <cantera/transport/Transport.h>
#include <deal.II/base/quadrature_lib.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

using namespace reactive;

namespace
{
TensorGrid audit_grid(const ElementMatrices &element, const dealii::QGauss<1> &line,
                      const dealii::QGauss<3> &quadrature)
{
  TensorGrid grid;
  const unsigned count=line.size();
  for (unsigned d=0;d<3;++d)
  {
    grid.values[d].reinit(count,element.degree()+1);
    grid.gradients[d].reinit(count,element.degree()+1);
  }
  for (unsigned i=0;i<count;++i)
  {
    const double x=line.point(i)[0];
    const auto b=element.evaluate(Point(x,x,x));
    for (unsigned d=0;d<3;++d)
      for (unsigned a=0;a<=element.degree();++a)
      {
        grid.values[d](i,a)=b.line_values[d][a];
        grid.gradients[d](i,a)=b.line_gradients[d][a];
      }
  }
  grid.point_index.resize(quadrature.size());
  for (unsigned q=0;q<quadrature.size();++q)
  {
    unsigned index[3]{};
    for (unsigned d=0;d<3;++d)
    {
      while (index[d]<count && std::abs(line.point(index[d])[0]-quadrature.point(q)[d])>1e-14)
        ++index[d];
      if (index[d]==count) throw std::runtime_error("Audit tensor coordinates mismatch");
    }
    grid.point_index[(index[0]*count+index[1])*count+index[2]]=q;
  }
  return grid;
}
}

int main(int argc,char **argv)
{
  parallel::Session mpi(argc,argv);
  const auto start=std::chrono::steady_clock::now();
  try
  {
    if (argc!=4) throw std::runtime_error("Usage: reactive_3d_tgv_initial case.prm audit_points output.json");
    Parameters settings;
    Mechanism mechanism;
    const unsigned points=std::stoul(argv[2]);
    parallel::collective([&]
    {
      settings.read(argv[1]);
      if (settings.reacting || settings.initial!="taylor_green" ||
          settings.tgv.thermodynamics!="uniform_temperature" || settings.property_model!="cantera")
        throw std::runtime_error("Initial audit requires nonreacting uniform-temperature Cantera TGV");
      if (points<settings.degree+2 || points>32) throw std::runtime_error("Invalid audit quadrature count");
      const double side=2*std::acos(-1.)*settings.tgv.length_scale;
      for (unsigned d=0;d<3;++d)
        if (!settings.mesh.periodic[d] || settings.mesh.cells[d]!=settings.mesh.cells[0] ||
            std::abs(settings.mesh.lower[d])>1e-12*side ||
            std::abs(settings.mesh.upper[d]-side)>1e-12*side)
          throw std::runtime_error("Analytic audit requires the periodic cubic domain [0,2*pi*L0]^3");
      mechanism.load(settings.mechanism);
    });
    Physics gas(mechanism,false);
    Transport transport(mechanism,gas);
    Boundary boundary(gas);
    InitialCondition initial(settings,mechanism,gas);
    auto &phase=mechanism.thermo();
    if (settings.composition_basis=="mole")
      phase.setState_TPX(settings.temperature,settings.pressure,settings.composition);
    else
      phase.setState_TPY(settings.temperature,settings.pressure,settings.composition);
    const double mu0=mechanism.transport().viscosity();
    const double U0=settings.tgv.velocity_scale,L0=settings.tgv.length_scale,rho0=settings.tgv.reference_density;
    if (std::abs(phase.density()/rho0-1)>1e-10)
      throw std::runtime_error("Analytic audit requires the reference density to match the Cantera base state");
    const double gradient_scale=U0/L0,energy_scale=rho0*U0*U0,dissipation_scale=energy_scale*gradient_scale;
    const double reynolds=rho0*U0*L0/mu0;
    DGOperator op(gas,boundary,settings.degree,settings.mesh,&transport,settings.br2_eta,
                  settings.flux,settings.viscous_gradients,settings.fluid_points(),settings.chemistry_points(),settings.correction);
    DGOperator::Vector solution;
    op.project_initial(solution,[&](const Point &x){return initial(x);});
    op.enforce_positivity(solution);
    const double corrected_cells=parallel::sum(double(op.positivity_statistics().species_cells));
    const auto production=taylor_green_statistics(op,mechanism,solution);
    const State lifting=periodic_velocity_gradient_lifting(op,solution);
    dealii::QGauss<1> line(points);
    dealii::QGauss<3> quadrature(points);
    const auto grid=audit_grid(op.element(),line,quadrature);
    // volume,K,Omega(raw/lifted),div2(raw/lifted),eps_s(raw/lifted),eps_d(raw/lifted),
    // velocity error squared, gradient error squared, density error squared, temperature error squared
    double sums[14]{};
    double Tmin=std::numeric_limits<double>::infinity(),Tmax=-Tmin,max_temperature_error=0;
    parallel::collective([&]
    {
      State values(quadrature.size()*op.n_components()),corrections(quadrature.size()*9),scratch;
      Gradient gradients;
      for (auto &g:gradients) g.resize(values.size());
      Primitive v;
      for (unsigned c=0;c<op.n_cells();++c)
      {
        op.element().sample_grid(solution.begin()+op.index(c,0,0),op.n_components(),grid,
            op.grid().spacing(),values.data(),{{gradients[0].data(),gradients[1].data(),gradients[2].data()}},scratch);
        op.element().sample_grid(lifting.data()+static_cast<std::size_t>(c)*9*op.basis_size(),9,grid,
            op.grid().spacing(),corrections.data(),{{nullptr,nullptr,nullptr}},scratch);
        for (unsigned q=0;q<quadrature.size();++q)
        {
          const unsigned offset=q*op.n_components();
          gas.primitive_into(values.data()+offset,op.n_components(),v);
          const double mu=mechanism.transport().viscosity(),weight=op.grid().volume()*quadrature.weight(q);
          const auto x=op.grid().point(op.first_global_cell()+c,quadrature.point(q));
          const double X=x[0]/L0,Y=x[1]/L0,Z=x[2]/L0;
          const double sx=std::sin(X),cx=std::cos(X),sy=std::sin(Y),cy=std::cos(Y),sz=std::sin(Z),cz=std::cos(Z);
          const Velocity truth{{U0*sx*cy*cz,-U0*cx*sy*cz,0}};
          const double exact[3][3]={{cx*cy*cz,-sx*sy*cz,-sx*cy*sz},
                                   {sx*sy*cz,-cx*cy*cz,cx*sy*sz},{0,0,0}};
          double du[3][3]{},lifted[3][3]{},velocity_error=0,gradient_error=0;
          for (unsigned i=0;i<3;++i)
          {
            velocity_error+=std::pow((v.velocity[i]-truth[i])/U0,2);
            for (unsigned j=0;j<3;++j)
            {
              du[i][j]=(gradients[j][offset+1+i]-v.velocity[i]*gradients[j][offset])/v.rho;
              lifted[i][j]=du[i][j]+corrections[q*9+3*j+i];
              gradient_error+=std::pow(du[i][j]/gradient_scale-exact[i][j],2);
            }
          }
          const double divergence=du[0][0]+du[1][1]+du[2][2],
                       divergence_lifted=lifted[0][0]+lifted[1][1]+lifted[2][2];
          const Velocity curl{{du[2][1]-du[1][2],du[0][2]-du[2][0],du[1][0]-du[0][1]}},
                         curl_lifted{{lifted[2][1]-lifted[1][2],lifted[0][2]-lifted[2][0],lifted[1][0]-lifted[0][1]}};
          const double rho_exact=rho0*taylor_green_pressure(x,settings.pressure,settings.tgv)/settings.pressure;
          const double integrals[]={1,.5*v.rho*dot(v.velocity,v.velocity),.5*dot(curl,curl),.5*dot(curl_lifted,curl_lifted),
              divergence*divergence,divergence_lifted*divergence_lifted,mu*dot(curl,curl),mu*dot(curl_lifted,curl_lifted),
              4./3*mu*divergence*divergence,4./3*mu*divergence_lifted*divergence_lifted,
              velocity_error,gradient_error,std::pow((v.rho-rho_exact)/rho0,2),std::pow(v.T-settings.temperature,2)};
          for (unsigned k=0;k<14;++k) sums[k]+=weight*integrals[k];
          Tmin=std::min(Tmin,v.T);Tmax=std::max(Tmax,v.T);
          max_temperature_error=std::max(max_temperature_error,std::abs(v.T-settings.temperature));
        }
      }
    });
    parallel::sum(sums,14);
    Tmin=parallel::minimum(Tmin);Tmax=parallel::maximum(Tmax);
    max_temperature_error=parallel::maximum(max_temperature_error);
    for (unsigned k=1;k<14;++k) sums[k]/=sums[0];
    parallel::collective([&]
    {
      if (parallel::rank()!=0) return;
      std::ofstream out(argv[3]);out.exceptions(std::ios::failbit|std::ios::badbit);out<<std::setprecision(17);
      out<<"{\"time\":0,\"steps\":0,\"cells_per_axis\":"<<settings.mesh.cells[0]<<",\"degree\":"<<settings.degree
         <<",\"scalar_dofs\":"<<static_cast<unsigned long long>(op.global_n_cells())*op.basis_size()
         <<",\"ranks\":"<<parallel::size()<<",\"fluid_gauss_points\":"<<settings.fluid_points()
         <<",\"chemistry_gauss_points\":"<<settings.chemistry_points()<<",\"audit_gauss_points\":"<<points
         <<",\"species_corrected_cells\":"<<corrected_cells<<",\"reynolds\":"<<reynolds
         <<",\"analytic\":{\"kinetic_energy_star\":0.125,\"enstrophy_star\":0.375,\"solenoidal_dissipation_star\":"<<.75/reynolds
         <<",\"dilatational_dissipation_star\":0,\"divergence_l2_star\":0,\"temperature\":"<<settings.temperature<<"},"
         <<"\"production\":{\"kinetic_energy_star\":"<<production.kinetic_energy/energy_scale
         <<",\"enstrophy_star\":"<<production.enstrophy/(gradient_scale*gradient_scale)
         <<",\"enstrophy_lifted_star\":"<<production.enstrophy_lifted/(gradient_scale*gradient_scale)
         <<",\"solenoidal_dissipation_lifted_star\":"<<production.solenoidal_dissipation_lifted/dissipation_scale
         <<",\"dilatational_dissipation_lifted_star\":"<<production.dilatational_dissipation_lifted/dissipation_scale<<"},"
         <<"\"audit\":{\"kinetic_energy_star\":"<<sums[1]/energy_scale
         <<",\"enstrophy_star\":"<<sums[2]/(gradient_scale*gradient_scale)
         <<",\"enstrophy_lifted_star\":"<<sums[3]/(gradient_scale*gradient_scale)
         <<",\"divergence_l2_star\":"<<std::sqrt(sums[4])/gradient_scale
         <<",\"divergence_lifted_l2_star\":"<<std::sqrt(sums[5])/gradient_scale
         <<",\"solenoidal_dissipation_star\":"<<sums[6]/dissipation_scale
         <<",\"solenoidal_dissipation_lifted_star\":"<<sums[7]/dissipation_scale
         <<",\"dilatational_dissipation_star\":"<<sums[8]/dissipation_scale
         <<",\"dilatational_dissipation_lifted_star\":"<<sums[9]/dissipation_scale
         <<",\"velocity_relative_l2_error\":"<<std::sqrt(sums[10]/.25)
         <<",\"gradient_l2_error_star\":"<<std::sqrt(sums[11])
         <<",\"density_relative_l2_error\":"<<std::sqrt(sums[12])
         <<",\"temperature_l2_error_K\":"<<std::sqrt(sums[13])
         <<",\"temperature_max_error_K\":"<<max_temperature_error<<",\"T_min\":"<<Tmin<<",\"T_max\":"<<Tmax<<"},"
         <<"\"wall_seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"}\n";
    });
    std::cout<<"Initial-state audit complete: n="<<settings.mesh.cells[0]<<" p="<<settings.degree<<", zero timesteps\n";
    return 0;
  }
  catch (const std::exception &error) {std::cerr<<error.what()<<'\n';return 1;}
}
