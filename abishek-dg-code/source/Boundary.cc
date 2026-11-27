#include "Boundary.h"
#include <stdexcept>

namespace reactive
{
State CharacteristicBoundary::ghost(unsigned int side,const State &interior,double) const
{
  if (side>1) throw std::runtime_error("Boundary side must be 0 or 1");
  if (modes[side]==BoundaryMode::prescribed) return reference(side);
  if (modes[side]==BoundaryMode::extrapolate) return interior;
  if (modes[side]==BoundaryMode::pressure_outlet)
    return physics.pressure_outlet(interior,reference(side),side==0?-1.0:1.0);
  const Primitive ref=physics.primitive(side==0?left_reference:right_reference);
  const Primitive in=physics.primitive(interior);
  const double normal=side==0?-1.0:1.0;
  const double Z=ref.rho*ref.c;
  const double dp=in.p-ref.p, du=in.u-ref.u;
  double wm=dp-Z*du, wp=dp+Z*du;
  double w0=in.rho-ref.rho-dp/(ref.c*ref.c);
  State wy(ref.Y.size(),0.0);
  for (unsigned int k=0;k<wy.size();++k) wy[k]=in.Y[k]-ref.Y[k];
  // Use current interior eigenvalue signs so entropy/species data switch
  // direction when a nominal outlet experiences backflow.
  if ((in.u-in.c)*normal<0) wm=0;
  if ((in.u+in.c)*normal<0) wp=0;
  if (in.u*normal<0)
    {
      w0=0;
      for (double &a:wy) a=0;
    }
  const double pressure=ref.p+0.5*(wm+wp);
  const double velocity=ref.u+(wp-wm)/(2*Z);
  const double density=ref.rho+w0+0.5*(wm+wp)/(ref.c*ref.c);
  State Y(ref.Y.size());
  for (unsigned int k=0;k<Y.size();++k) Y[k]=ref.Y[k]+wy[k];
  // The dependent species is constrained by sum Y = 1.
  double sum=0;
  for (unsigned int k=0;k<Y.size()-1;++k) sum+=Y[k];
  Y.back()=1-sum;
  return physics.conservative_from_pressure(density,velocity,pressure,Y);
}
} // namespace reactive
