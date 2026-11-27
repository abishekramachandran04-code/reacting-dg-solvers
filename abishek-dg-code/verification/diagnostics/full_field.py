"""Offline reconstruction of saved conservative DG polynomials; no flow solve."""
from pathlib import Path
import numpy as np


def load(path):
    with Path(path).open() as stream:names=stream.readline().strip().split(',')
    return np.atleast_1d(np.loadtxt(path,delimiter=',',skiprows=1,dtype=[(n,'f8') for n in names]))


class Thermodynamics:
    def __init__(self,mechanism):
        import cantera as ct
        gas=ct.Solution(str(mechanism))
        self.names=gas.species_names
        coeff=np.array([s.thermo.coeffs for s in gas.species()])
        if coeff.shape!=(gas.n_species,15):
            raise ValueError('This offline postprocessor requires NASA-7 species, as in the saved LiDryer mechanism')
        self.mid=coeff[:,0];self.high=coeff[:,1:8];self.low=coeff[:,8:15]
        self.R=ct.gas_constant/gas.molecular_weights
        self.Tmin=max(s.thermo.min_temp for s in gas.species())
        self.Tmax=min(s.thermo.max_temp for s in gas.species())

    def energy_cv(self,T,Y):
        t=T[:,None]
        a=np.where((t>self.mid)[...,None],self.high[None,:,:],self.low[None,:,:])
        e=(((((a[:,:,4]/5*t+a[:,:,3]/4)*t+a[:,:,2]/3)*t+a[:,:,1]/2)*t+a[:,:,0]-1)*t+a[:,:,5])*self.R
        cv=((((a[:,:,4]*t+a[:,:,3])*t+a[:,:,2])*t+a[:,:,1])*t+a[:,:,0]-1)*self.R
        return np.sum(Y*e,axis=1),np.sum(Y*cv,axis=1)

    def recover(self,U):
        shape=U.shape[:-1];U=U.reshape((-1,U.shape[-1]))
        rho=U[:,0];u=U[:,1]/rho
        independent=U[:,3:]/rho[:,None]
        Y=np.column_stack([independent,1-independent.sum(axis=1)])
        target=U[:,2]/rho-.5*u*u
        T=np.full(len(U),1000.)
        for iteration in range(35):
            e,cv=self.energy_cv(T,Y)
            if np.any(cv<=0) or not np.all(np.isfinite(e)):
                raise ValueError('Nonphysical energy/heat capacity in reconstructed state')
            delta=(e-target)/cv
            if np.max(abs(delta))<2.e-10:break
            T-=np.clip(delta,-.5*T,.5*T)
        e,cv=self.energy_cv(T,Y)
        if np.max(abs((e-target)/cv))>1.e-7:
            raise ValueError('Offline NASA energy inversion did not converge')
        pressure=rho*T*(Y@self.R)
        valid=(rho>0)&np.all(Y>=-1e-12,axis=1)&(T>=self.Tmin*(1-1e-9))&(T<=self.Tmax*(1+1e-9))
        result={key:value.reshape(shape) for key,value in dict(rho=rho,u=u,m=U[:,1],rhoE=U[:,2],T=T,p=pressure,valid=valid).items()}
        result.update({'Y_'+name:Y[:,k].reshape(shape) for k,name in enumerate(self.names)})
        return result


class Field:
    def __init__(self,path,degree,thermo):
        self.saved=load(path);self.p=degree;self.thermo=thermo
        self.cells=int(self.saved['cell'].max())+1
        a=self.saved.reshape((self.cells,-1));self.a=a
        self.left=a['x'][:,0];self.right=a['x'][:,-1]
        V=np.polynomial.legendre.legvander(2*a['xi'][0]-1,degree)
        fields=[a['rho'],a['rho']*a['u'],a['rhoE']]
        fields.extend(a['rho']*a['Y_'+name] for name in thermo.names[:-1])
        U=np.stack(fields,axis=-1)
        self.coeff=np.einsum('aq,cqk->cak',np.linalg.pinv(V),U)
        fitted=np.einsum('qa,cak->cqk',V,self.coeff)
        self.fit_error=float(np.max(abs(fitted-U)/np.maximum(1.,np.max(abs(U),axis=(0,1)))))
        if self.fit_error>1e-10:raise ValueError('Saved fields are not consistent with the stated DG degree')

    def at(self,xi):
        xi=np.asarray(xi);V=np.polynomial.legendre.legvander(2*xi-1,self.p)
        U=np.einsum('qa,cak->cqk',V,self.coeff)
        result=self.thermo.recover(U)
        result['x']=self.left[:,None]+(self.right-self.left)[:,None]*xi
        result['xi']=np.broadcast_to(xi,result['x'].shape)
        return result

    def recovery_check(self):
        computed=self.at(self.a['xi'][0])
        errors={key:float(np.max(abs(computed[key]-self.a[key]))) for key in ['rho','u','rhoE','T','p']}
        if errors['T']>2e-6 or errors['p']>5e-4:
            raise ValueError('Offline recovery disagrees with saved Cantera states: '+str(errors))
        return dict(max_scaled_conservative_fit_error=self.fit_error,saved_state_recovery_max_errors=errors)

    def exact_species_minima(self):
        from numpy.polynomial import legendre as L
        minimum=1.;where=None;violations=[];rho_min=np.inf
        for j,c in enumerate(self.coeff):
            rho=c[:,0]
            points=[-1.,1.]
            for root in L.legroots(L.legder(rho)):
                if abs(root.imag)<1e-9 and -1<root.real<1:points.append(float(root.real))
            rho_min=min(rho_min,float(L.legval(points,rho).min()))
            species=[c[:,k] for k in range(3,c.shape[1])]
            species.append(rho-np.sum(c[:,3:],axis=1))
            for name,q in zip(self.thermo.names,species):
                derivative=L.legsub(L.legmul(L.legder(q),rho),L.legmul(q,L.legder(rho)))
                pts=[-1.,1.]
                for root in L.legroots(derivative):
                    if abs(root.imag)<1e-8 and -1<root.real<1:pts.append(float(root.real))
                values=L.legval(pts,q)/L.legval(pts,rho);i=int(np.argmin(values));value=float(values[i])
                if value<minimum:
                    minimum=value;where=dict(cell=j,xi=.5*(pts[i]+1),species=name)
                if value < -1e-12:violations.append(dict(cell=j,xi=.5*(pts[i]+1),species=name,Y_min=value))
        return dict(minimum_mass_fraction=minimum,minimum_location=where,rho_min=float(rho_min),
                    minima_below_admissibility_tolerance=len(violations),violations=violations)

    def reference_cell_averages(self,x):
        x=np.asarray(x);dx=float(np.mean(np.diff(x)))
        edges=np.r_[x[0]-.5*dx,.5*(x[1:]+x[:-1]),x[-1]+.5*dx]
        if len(x)%self.cells:raise ValueError('Reference grid must align with the current uniform DG mesh')
        cell=np.arange(len(x))//(len(x)//self.cells)
        nodes,weights=np.polynomial.legendre.leggauss(self.p+1)
        z=edges[:-1,None]+.5*(edges[1:]-edges[:-1])[:,None]*(nodes+1)
        xi=(z-self.left[cell,None])/(self.right-self.left)[cell,None]
        V=np.polynomial.legendre.legvander(2*xi-1,self.p)
        U=np.einsum('nqa,nak->nqk',V,self.coeff[cell])
        Ubar=np.einsum('q,nqk->nk',.5*weights,U)
        result=self.thermo.recover(Ubar);result['x']=x
        return result


def broken_curve(x,y):
    """Keep each element separate; never draw a bridge across a DG jump."""
    if x.ndim==1:return x,y
    blank=np.full((len(x),1),np.nan)
    return np.concatenate([x,blank],axis=1).ravel(),np.concatenate([y,blank],axis=1).ravel()
