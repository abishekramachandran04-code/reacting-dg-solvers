#include "Limiter.h"
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>
#include <array>
#include <cmath>

namespace reactive {
namespace {
double evaluate(const State &c,double x) {
  double y=0;for(auto i=c.rbegin();i!=c.rend();++i)y=y*x+*i;return y;
}
double beta(const State &c) {
  dealii::QGauss<1> q(c.size()+1);double b=0;
  for(unsigned derivative=1;derivative<c.size();++derivative)
    for(unsigned k=0;k<q.size();++k) {
      double d=0;
      for(unsigned n=derivative;n<c.size();++n) {
        double a=c[n];for(unsigned l=0;l<derivative;++l)a*=n-l;
        d+=a*std::pow(q.point(k)[0],n-derivative);
      }
      b+=q.weight(k)*d*d;
    }
  return b;
}
State interpolate(const std::vector<State> &nodes,const State &x,double at) {
  State result(nodes[0].size(),0);
  for(unsigned a=0;a<x.size();++a) {
    double l=1;for(unsigned b=0;b<x.size();++b)if(a!=b)l*=(at-x[b])/(x[a]-x[b]);
    for(unsigned k=0;k<result.size();++k)result[k]+=l*nodes[a][k];
  }
  return result;
}
}
void Limiter::apply_ihme(DGOperator::Vector &solution,double time) const {
  const auto &model=op.ihme_model();const unsigned p=op.degree(),nc=op.n_components();
  if(p==0)return;
  const auto &x=op.ihme_reference_nodes();
  dealii::FullMatrix<double> inverse(p+1,p+1);
  for(unsigned a=0;a<=p;++a)for(unsigned b=0;b<=p;++b)inverse(a,b)=std::pow(x[a],b);
  inverse.gauss_jordan();
  const auto old=solution;
#ifdef REACTIVE_WITH_MPI
  op.exchange_halos(old);
  parallel::collective([&] {
#endif
  for(unsigned j=0;j<op.n_cells();++j) {
    if(!troubled(old,j,time))continue;
    ++statistics_.troubled_cells;
    const auto center=op.mean(old,j);
    const auto old_nodes=op.ihme_cell_nodes(old,j);
    double pressure_mean=0;
    for(unsigned a=0;a<=p;++a)for(unsigned b=0;b<=p;++b)
      pressure_mean+=inverse(b,a)/(b+1)*op.gas().primitive(old_nodes[a]).p;
    const auto reference=model.pressure_state(center,pressure_mean);
    const auto base=op.gas().primitive(reference);
    const auto frozen=model.freeze(reference);
    const double c=std::sqrt(frozen.gamma*base.p/base.rho),Z=base.rho*c;
    const auto to_char=[&](const State &U) {
      State d=U;for(unsigned k=0;k<nc;++k)d[k]-=center[k];
      const double du=(d[1]-base.u*d[0])/base.rho;
      const double dp=(frozen.gamma-1)*(d[2]-base.u*d[1]+.5*base.u*base.u*d[0]-model.chemical_energy(d));
      State w(nc,0);w[0]=dp-Z*du;w[1]=d[0]-dp/(c*c);w.back()=dp+Z*du;
      for(unsigned k=0;k+1<base.Y.size();++k)w[2+k]=(d[3+k]-base.Y[k]*d[0])/base.rho;
      return w;
    };
    const auto from_char=[&](const State &w) {
      const double dp=.5*(w[0]+w.back()),du=(w.back()-w[0])/(2*Z),dr=w[1]+dp/(c*c);
      State d(nc,0);d[0]=dr;d[1]=base.u*dr+base.rho*du;
      for(unsigned k=0;k+1<base.Y.size();++k)d[3+k]=base.Y[k]*dr+base.rho*w[2+k];
      d[2]=dp/(frozen.gamma-1)+base.u*d[1]-.5*base.u*base.u*dr+model.chemical_energy(d);
      for(unsigned k=0;k<nc;++k)d[k]+=center[k];
      return d;
    };
    std::array<std::vector<State>,3> samples;
    for(auto &v:samples)v.resize(p+1);
    const double h=op.x_right(j)-op.x_left(j);
    for(unsigned r=0;r<3;++r) {
      std::vector<State> neighbor(p+1);
      for(unsigned a=0;a<=p;++a) {
        const auto U=r==0?old_nodes[a]:op.ihme_neighbor_sample(old,j,r-1,x[a],time);
        neighbor[a]=model.ghost_energy(U,frozen);
      }
      double ratio=1;
#ifdef REACTIVE_WITH_MPI
      if(r>0)ratio=h/op.neighbor_h(j,r-1);
#else
      if(r==1 && (j>0 || op.is_periodic())) {unsigned k=j?j-1:op.n_cells()-1;ratio=h/(op.x_right(k)-op.x_left(k));}
      if(r==2 && (j+1<op.n_cells() || op.is_periodic())) {unsigned k=j+1<op.n_cells()?j+1:0;ratio=h/(op.x_right(k)-op.x_left(k));}
#endif
      for(unsigned a=0;a<=p;++a) {
        const double at=r==0?x[a]:r==1?1+ratio*x[a]:ratio*(x[a]-1);
        samples[r][a]=to_char(interpolate(neighbor,x,at));
      }
    }
    std::array<std::vector<State>,3> coefficients;
    std::array<State,3> indicators;
    for(unsigned r=0;r<3;++r) {
      coefficients[r].assign(nc,State(p+1,0));indicators[r].resize(nc);
      for(unsigned k=0;k<nc;++k) {
        auto &poly=coefficients[r][k];
        for(unsigned a=0;a<=p;++a)for(unsigned b=0;b<=p;++b)poly[a]+=inverse(a,b)*samples[r][b][k];
        // Recenter every candidate on the current cell's characteristic mean.
        double mean=0;for(unsigned a=0;a<=p;++a)mean+=poly[a]/(a+1);poly[0]-=mean;
        indicators[r][k]=beta(poly);
      }
    }
    std::vector<State> proposed(p+1,State(nc)),old_effective(p+1);
    for(unsigned a=0;a<=p;++a) {
      State w(nc,0);
      for(unsigned k=0;k<nc;++k) {
        double scale=1;for(unsigned r=0;r<3;++r)scale=std::max(scale,std::abs(samples[r][a][k]));
        double sum=0;const double eps=1e-12*scale*scale;
        for(unsigned r=0;r<3;++r) {
          const double weight=(r==0?.998:.001)/std::pow(eps+indicators[r][k],2);
          sum+=weight;w[k]+=weight*evaluate(coefficients[r][k],x[a]);
        }
        w[k]/=sum;
      }
      proposed[a]=from_char(w);old_effective[a]=model.ghost_energy(old_nodes[a],frozen);
    }
    bool accepted=false;double theta=1;
    for(unsigned attempt=0;attempt<32 && !accepted;++attempt) {
      try {
        std::vector<State> nodes(p+1);
        for(unsigned a=0;a<=p;++a) {
          State trial=old_effective[a];for(unsigned k=0;k<nc;++k)trial[k]+=theta*(proposed[a][k]-trial[k]);
          nodes[a]=model.physical_state(trial,frozen);
        }
        op.ihme_set_cell_nodes(solution,j,nodes,true);
        accepted=true;
        for(const auto &U:op.ihme_cell_nodes(solution,j))if(!op.gas().admissible(U))accepted=false;
      } catch(const std::exception &) {accepted=false;}
      if(!accepted) {op.ihme_set_cell_nodes(solution,j,old_nodes,false);theta*=.5;++statistics_.backtracks;}
    }
    if(!accepted)op.ihme_set_cell_nodes(solution,j,old_nodes,false);
  }
#ifdef REACTIVE_WITH_MPI
  });
#endif
  op.enforce_positivity(solution);
}
}
