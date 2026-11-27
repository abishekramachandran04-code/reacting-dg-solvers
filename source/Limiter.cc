#include "Limiter.h"
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace reactive
{
namespace
{
std::vector<double> candidate(const std::vector<double> &data,
                              const std::vector<double> &edges,
                              unsigned int start,unsigned int p)
{
  dealii::FullMatrix<double> M(p+1,p+1);
  for (unsigned int row=0;row<=p;++row)
    {
      const double a=edges[start+row],b=edges[start+row+1];
      for (unsigned int n=0;n<=p;++n)
        M(row,n)=(std::pow(b,n+1)-std::pow(a,n+1))/((n+1)*(b-a));
    }
  M.gauss_jordan();
  dealii::Vector<double> d(p+1),x(p+1);
  for (unsigned int i=0;i<=p;++i) d[i]=data[start+i];
  M.vmult(x,d);
  std::vector<double> coefficients(p+1);
  for (unsigned int i=0;i<=p;++i) coefficients[i]=x[i];
  return coefficients;
}
double polynomial(const std::vector<double> &a,double xi)
{
  double value=0;
  for (unsigned int n=a.size();n>0;--n) value=value*xi+a[n-1];
  return value;
}
double smoothness(const std::vector<double> &a)
{
  const unsigned int p=a.size()-1;
  const dealii::QGauss<1> q(std::max(2u,p+1));
  double beta=0;
  for (unsigned int derivative=1;derivative<=p;++derivative)
    for (unsigned int point=0;point<q.size();++point)
      {
        const double z=q.point(point)[0];
        double value=0;
        for (unsigned int n=derivative;n<=p;++n)
          {
            double factor=1;
            for (unsigned int m=0;m<derivative;++m) factor*=n-m;
            value+=a[n]*factor*std::pow(z,n-derivative);
          }
        beta+=q.weight(point)*value*value;
      }
  return beta;
}
std::vector<std::vector<double>> linear_weights(
  const std::vector<double> &edges,
  const dealii::QGaussLobatto<1> &points,unsigned int p)
{
  std::vector<std::vector<double>> gamma(points.size(),
    std::vector<double>(p+1,0.0));
  std::vector<double> binomial(p+1);
  double weight=std::pow(0.5,static_cast<int>(p));
  for (unsigned int r=0;r<=p;++r)
    {
      binomial[r]=weight;
      if (r<p) weight*=static_cast<double>(p-r)/(r+1);
    }
  for (unsigned int q=0;q<points.size();++q)
    {
      const double x=points.point(q)[0];
      dealii::FullMatrix<double> coefficients(2*p+1,p+1);
      dealii::Vector<double> optimal(2*p+1);
      for (unsigned int data_index=0;data_index<2*p+1;++data_index)
        {
          std::vector<double> unit(2*p+1,0.0);
          unit[data_index]=1;
          optimal[data_index]=polynomial(
            candidate(unit,edges,0,2*p),x);
          for (unsigned int r=0;r<=p;++r)
            coefficients(data_index,r)=polynomial(
              candidate(unit,edges,r,p),x);
        }
      dealii::FullMatrix<double> gram(p+1,p+1);
      dealii::Vector<double> rhs(p+1),solution(p+1);
      for (unsigned int a=0;a<=p;++a)
        for (unsigned int b=0;b<2*p+1;++b)
          {
            rhs[a]+=coefficients(b,a)*optimal[b];
            for (unsigned int c=0;c<=p;++c)
              gram(a,c)+=coefficients(b,a)*coefficients(b,c);
          }
      bool usable=true;
      try { gram.gauss_jordan(); gram.vmult(solution,rhs); }
      catch (const std::exception &) { usable=false; }
      double sum=0,error=0,scale=1;
      if (usable)
        {
          for (unsigned int r=0;r<=p;++r)
            {
              if (!std::isfinite(solution[r]) || solution[r]<-1e-10)
                usable=false;
              sum+=solution[r];
            }
          for (unsigned int b=0;b<2*p+1;++b)
            {
              double reconstructed=0;
              for (unsigned int r=0;r<=p;++r)
                reconstructed+=coefficients(b,r)*solution[r];
              error=std::max(error,std::abs(reconstructed-optimal[b]));
              scale=std::max(scale,std::abs(optimal[b]));
            }
          if (error>1e-9*scale || std::abs(sum-1)>1e-8)
            usable=false;
        }
      for (unsigned int r=0;r<=p;++r)
        gamma[q][r]=usable?std::max(0.0,solution[r])/sum:binomial[r];
    }
  return gamma;
}
State difference(const State &a,const State &b)
{
  State d(a.size());
  for (unsigned int k=0;k<a.size();++k) d[k]=a[k]-b[k];
  return d;
}
}
bool Limiter::troubled(const DGOperator::Vector &solution,unsigned int j,
                      double time) const
{
  const auto &gas=op.gas();
  const auto m=gas.primitive(op.mean(solution,j));
  auto jump=[&](const State &U) {
    const auto v=gas.primitive(U);
    double val=std::max(std::abs(v.p-m.p)/(v.p+m.p),
                        std::abs(v.rho-m.rho)/(v.rho+m.rho));
    for (unsigned int k=0;k<v.Y.size();++k)
      val=std::max(val,std::abs(v.Y[k]-m.Y[k]));
    return val;
  };
  if (jump(op.sample(solution,j,0))>jump_threshold ||
      jump(op.sample(solution,j,1))>jump_threshold) return true;
  if ((j>0 || op.is_periodic()) &&
      jump(op.sample(solution,j==0?op.n_cells()-1:j-1,1))>jump_threshold)
    return true;
  if ((j+1<op.n_cells() || op.is_periodic()) &&
      jump(op.sample(solution,j+1==op.n_cells()?0:j+1,0))>jump_threshold)
    return true;
  if (!op.is_periodic() && j==0 &&
      jump(op.boundary_ghost(solution,0,time))>jump_threshold) return true;
  if (!op.is_periodic() && j+1==op.n_cells() &&
      jump(op.boundary_ghost(solution,1,time))>jump_threshold) return true;
  return false;
}
void Limiter::apply(DGOperator::Vector &solution,double time) const
{
  statistics_={};
  if (!enabled) return;
  if(method==LimiterMethod::ihme_weno) {apply_ihme(solution,time);return;}
  const unsigned int p=op.degree();
  if (p==0) return;
  const dealii::QGaussLobatto<1> target_q(p+2);
  const dealii::QGauss<1> sub_q(std::max(2u,p+1));
  const DGOperator::Vector old=solution; // all troubled cells use the same stage state
  const unsigned int nc=op.n_components();
  for (unsigned int j=0;j<op.n_cells();++j)
    {
      if (!troubled(old,j,time)) continue;
      const State center=op.mean(old,j);
      const Primitive base=op.gas().primitive(center);
      const double Z=base.rho*base.c;
      std::vector<State> virtual_means(2*p+1,State(nc,0.0));
      virtual_means[p]=center;
      const double h=op.x_right(j)-op.x_left(j);
      const unsigned int left_neighbor=j==0?
        (op.is_periodic()?op.n_cells()-1:j):j-1;
      const unsigned int right_neighbor=j+1==op.n_cells()?
        (op.is_periodic()?0:j):j+1;
      const double h_left=op.x_right(left_neighbor)-op.x_left(left_neighbor);
      const double h_right=op.x_right(right_neighbor)-op.x_left(right_neighbor);
      std::vector<double> edges(2*p+2);
      for (unsigned int sub=0;sub<=p;++sub)
        edges[sub]=(static_cast<double>(sub)/p-1)*h_left/h;
      edges[p+1]=1;
      for (unsigned int sub=1;sub<=p;++sub)
        edges[p+1+sub]=1+static_cast<double>(sub)/p*h_right/h;
      for (unsigned int s=0;s<2;++s)
        {
          const bool left=s==0;
          const unsigned int neighbor=left?left_neighbor:right_neighbor;
          for (unsigned int sub=0;sub<p;++sub)
            {
              State avg(nc,0.0);
              for (unsigned int n=0;n<sub_q.size();++n)
                {
                  const double unit=(sub+sub_q.point(n)[0])/p;
                  const State U=(neighbor==j)?
                    op.boundary_ghost(old,left?0:1,time):
                    op.sample(old,neighbor,unit);
                  for (unsigned int k=0;k<nc;++k)
                    avg[k]+=sub_q.weight(n)*U[k];
                }
              virtual_means[left?sub:p+1+sub]=avg;
            }
        }
      const auto gamma=linear_weights(edges,target_q,p);
      // Local linear characteristic variables: acoustic -, entropy, composition,
      // acoustic +. Use one frozen reference for every virtual subcell.
      auto to_char=[&](const State &U) {
        const State d=difference(U,center);
        const double dr=d[0];
        const double du=(d[1]-base.u*dr)/base.rho;
        State dY(base.Y.size(),0.0);
        for (unsigned int k=0;k<dY.size()-1;++k)
          dY[k]=(d[3+k]-base.Y[k]*dr)/base.rho;
        for (unsigned int k=0;k<dY.size()-1;++k) dY.back()-=dY[k];
        double e_mix=0,deY=0,dR=0;
        for (unsigned int k=0;k<dY.size();++k)
          {
            const double ek=op.gas().species_internal_energy(k,base.T);
            const double Rk=op.gas().species_gas_constant(k);
            e_mix+=base.Y[k]*ek;
            deY+=dY[k]*ek;
            dR+=dY[k]*Rk;
          }
        const double de=(d[2]-base.u*d[1]-
                         (e_mix-0.5*base.u*base.u)*dr)/base.rho;
        const double dT=(de-deY)/base.cv;
        const double dp=base.R*base.T*dr+
                        base.rho*base.T*dR+base.rho*base.R*dT;
        State w(nc,0.0);
        w[0]=dp-Z*du;
        w[1]=dr-dp/(base.c*base.c);
        for (unsigned int k=0;k<dY.size()-1;++k) w[2+k]=dY[k];
        w.back()=dp+Z*du;
        return w;
      };
      auto from_char=[&](const State &w) {
        const double dp=0.5*(w[0]+w.back());
        const double du=(w.back()-w[0])/(2*Z);
        const double dr=w[1]+dp/(base.c*base.c);
        State dY(base.Y.size(),0.0);
        for (unsigned int k=0;k<dY.size()-1;++k) dY[k]=w[2+k];
        for (unsigned int k=0;k<dY.size()-1;++k) dY.back()-=dY[k];
        double dR=0,deY=0,e_mix=0;
        for (unsigned int k=0;k<dY.size();++k)
          {
            const double ek=op.gas().species_internal_energy(k,base.T);
            dR+=dY[k]*op.gas().species_gas_constant(k);
            deY+=dY[k]*ek;
            e_mix+=base.Y[k]*ek;
          }
        const double dT=(dp-base.R*base.T*dr-base.rho*base.T*dR)/
                         (base.rho*base.R);
        const double de=base.cv*dT+deY;
        State U=center;
        U[0]+=dr;
        U[1]+=base.u*dr+base.rho*du;
        U[2]+=(e_mix+0.5*base.u*base.u)*dr+
               base.rho*de+base.rho*base.u*du;
        for (unsigned int k=0;k<dY.size()-1;++k)
          U[3+k]+=base.Y[k]*dr+base.rho*dY[k];
        return U;
      };
      std::vector<State> wdata(2*p+1);
      for (unsigned int a=0;a<wdata.size();++a)
        wdata[a]=to_char(virtual_means[a]);
      std::vector<State> reconstructed(target_q.size(),State(nc,0.0));
      for (unsigned int k=0;k<nc;++k)
        {
          std::vector<double> data(2*p+1);
          for (unsigned int a=0;a<data.size();++a) data[a]=wdata[a][k];
          std::vector<std::vector<double>> polys(p+1);
          std::vector<double> beta(p+1);
          for (unsigned int r=0;r<=p;++r)
            {
              polys[r]=candidate(data,edges,r,p);
              beta[r]=smoothness(polys[r]);
            }
          double scale=1;
          for (const double value:data) scale=std::max(scale,std::abs(value));
          const double epsilon=1e-12*scale*scale;
          for (unsigned int q=0;q<target_q.size();++q)
            {
              const double xi=target_q.point(q)[0];
              double sum=0,value=0;
              for (unsigned int r=0;r<=p;++r)
                {
                  const double nonlinear=gamma[q][r]/
                    std::pow(epsilon+beta[r],2);
                  sum+=nonlinear;
                  value+=nonlinear*polynomial(polys[r],xi);
                }
              reconstructed[q][k]=value/sum;
            }
        }
      for (auto &w:reconstructed) w=from_char(w);
      op.project_cell(solution,j,target_q,reconstructed,true);
    }
  op.enforce_positivity(solution);
}
} // namespace reactive
