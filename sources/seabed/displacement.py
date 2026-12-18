# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Dislocation geometry, elastic displacement and water-depth corrections."""
import csv
from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
from scipy.fft import rfft2, irfft2, rfftfreq, fftfreq, next_fast_len
from scipy.io import netcdf_file
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'early'
BATHY = ROOT.parent / 'model' / 'grids'
CASES = ('USGS_v1', 'KK_USGSGRID', 'KK_BEST', 'KK_S4')
TT = ROOT / 'results' / 'seabed'
R = 6371000.
os.environ.setdefault('CUTDE_USE_BACKEND', 'cpp')
LON0, LAT0 = 125.1, 5.6
DEG = np.pi / 180
COMPONENTS = ['east', 'north', 'up']


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class Grid:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray  # latitude increasing south to north, longitude increasing eastward

    @classmethod
    def read(cls, path):
        with netcdf_file(path, 'r', mmap=False) as nc:
            nx,ny = nc.variables['dimension'][:]
            x=np.linspace(*nc.variables['x_range'][:],nx)
            y=np.linspace(*nc.variables['y_range'][:],ny)
            z=nc.variables['z'][:].reshape(ny,nx)[::-1].astype(float)
            return cls(x,y,z)

    def sample(self,lat,lon):
        return RegularGridInterpolator((self.y,self.x),self.z,bounds_error=False,fill_value=0)(
            (lat,lon))

def xy(lon,lat):
    return (lon-LON0)*R*DEG*np.cos(LAT0*DEG),(lat-LAT0)*R*DEG

def source(case):
    if case=='USGS_v1':
        d=np.loadtxt(RUNS/case/'complete_inversion.fsp',comments='%')
        lat,lon,_,_,depth,slip,rake=d[:,:7].T
        L=np.full_like(lat,6.);W=L.copy()
        strike=np.full_like(lat,161.);dip=np.full_like(lat,45.)
        top=depth-W*np.sin(dip*DEG)/2
    else:
        lon,lat,depth,top,strike,dip,rake,L,W,slip=np.loadtxt(RUNS/case/'slip.csv', delimiter=',', skiprows=1).T
    return np.column_stack([lon,lat,depth,top,strike,dip,rake,L,W,slip])

def patches(model,variant='declared'):
    lon,lat,depth,top,strike,dip,rake,length,width,slip=model.T.copy()
    e,n=xy(lon,lat); depth=depth*1000; length*=1000;width*=1000
    if variant=='counterclockwise_strike':strike=-strike
    if variant=='opposite_dip_side':strike=(strike+180)%360
    if variant=='negative_rake':rake=-rake
    if variant=='depth_below_local_seabed':
        seabed=Grid.read(BATHY/'bathy.SD02.grd')
        depth+=np.maximum(0,seabed.sample(lat,lon))
    if variant in ['mapped_top_midpoint','mapped_top_upstrike_corner']:
        # Treat listed geographic locations as a top-edge point, keeping the
        # tabulated top depth. Move from that point down the plane to its centre.
        e+=width/2*np.cos(dip*DEG)*np.cos(strike*DEG)
        n-=width/2*np.cos(dip*DEG)*np.sin(strike*DEG)
        depth=top*1000+width/2*np.sin(dip*DEG)
        if variant=='mapped_top_upstrike_corner':
            e+=length/2*np.sin(strike*DEG);n+=length/2*np.cos(strike*DEG)
    if variant=='top_depth_as_center': depth=top*1000
    p=np.column_stack([n,e,depth,strike,dip,-length/2,length/2,-width/2,width/2])
    d=np.column_stack([slip*np.cos(rake*DEG),slip*np.sin(rake*DEG),np.zeros(len(slip))])
    use=slip!=0
    return np.ascontiguousarray(p[use]),np.ascontiguousarray(d[use])

def triangles(p,d):
    n,e,dep,strike,dip,al1,al2,aw1,aw2=p.T
    s=np.column_stack([np.sin(strike*DEG),np.cos(strike*DEG),np.zeros(len(p))])
    u=np.column_stack([-np.cos(strike*DEG)*np.cos(dip*DEG),
                        np.sin(strike*DEG)*np.cos(dip*DEG),np.sin(dip*DEG)])
    cent=np.column_stack([e,n,-dep])
    a=cent+al1[:,None]*s+aw1[:,None]*u;b=cent+al2[:,None]*s+aw1[:,None]*u
    c=cent+al2[:,None]*s+aw2[:,None]*u;v=cent+al1[:,None]*s+aw2[:,None]*u
    tri=np.concatenate((np.stack([a,b,c],axis=1),np.stack([a,c,v],axis=1)))
    return np.ascontiguousarray(tri),np.ascontiguousarray(np.vstack((d,d)))

def evaluate(lons,lats,system,kind):
    east,north=xy(lons,lats)
    if kind=='pyrocko':
        from pyrocko.modelling import okada_ext
        recv=np.column_stack([north,east,np.zeros_like(east)])
        v=okada_ext.okada(*system,recv,30e9,30e9,nthreads=1,rotate_sdn=0,stack_sources=1)
        return np.column_stack([v[:,1],v[:,0],-v[:,2]])
    from cutde.halfspace import disp_free
    recv=np.column_stack([east,north,np.zeros_like(east)])
    tri,slips=system
    return disp_free(recv,tri,slips,.25)

def dtt_grid(case):
    path=RUNS/case/'uplift.dtt3'
    with path.open() as f:
        nx,ny,nt,x0,y0,t0,dx,dy,dt=[float(f.readline().split()[0]) for _ in range(9)]
        vals=np.loadtxt(f).reshape(int(nt),int(ny),int(nx))
    assert nt==2 and not vals[0].any() and dt==1
    return Grid(x0+np.arange(int(nx))*dx,y0+np.arange(int(ny))*dy,vals[-1,::-1])

def rms(x):
    return float(np.sqrt(np.mean(x*x)))

def summary(a):
    return dict(min_m=float(np.min(a)),max_m=float(np.max(a)),rms_m=rms(a))

def compare(row,a,b):
    delta=a-b
    return dict(row,points=a.size,calculated_min_m=a.min(),calculated_max_m=a.max(),reference_min_m=b.min(),
                reference_max_m=b.max(),difference_min_m=delta.min(),difference_max_m=delta.max(),
                difference_rms_m=rms(delta),relative_l2=rms(delta)/rms(b),
                correlation=np.corrcoef(a.ravel(),b.ravel())[0,1])

def smooth(z,x,y,H):
    # The constant-depth transfer function is sech(H |k|). Pad both axes with
    # the edge value for at least 15 water depths, then crop to the physical grid.
    dy=(y[1]-y[0])*R*DEG;dx=(x[1]-x[0])*R*DEG*np.cos(LAT0*DEG)
    pad=max(24,int(np.ceil(15*H/min(dx,dy))))
    p=np.pad(z,pad,mode='edge')
    ny,nx=next_fast_len(p.shape[0]),next_fast_len(p.shape[1])
    k=np.hypot(2*np.pi*rfftfreq(nx,dx)[None,:],2*np.pi*fftfreq(ny,dy)[:,None])
    decay=np.exp(-H*k)
    trans=2*decay/(1+decay*decay)
    return irfft2(rfft2(p,s=(ny,nx))*trans,s=(ny,nx))[pad:pad+len(y),pad:pad+len(x)]

def water_terms(case,field,regional,outer,outerb):
    x,y,z=regional.x,regional.y,regional.z
    h=Grid.read(BATHY/'bathy.SD02.grd').z
    dx=(x[1]-x[0])*R*DEG*np.cos(y[:,None]*DEG)
    dy=(y[1]-y[0])*R*DEG
    hx=np.gradient(h,axis=1)/dx;hy=np.gradient(h,axis=0)/dy
    u,v,w=field.transpose(2,0,1)
    wet=h>0
    inside=wet.copy()
    inside[1:-1,1:-1]&=wet[1:-1,2:]&wet[1:-1,:-2]&wet[:-2,1:-1]&wet[2:,1:-1]
    inside[[0,-1],:]=False;inside[:,[0,-1]]=False
    mild=inside&(np.hypot(hx,hy)<=1/3)
    slope=u*hx+v*hy
    # JAGURS takes the mean wet depth within the bounding rectangle containing
    # values exceeding 10% of either signed extremum on the outer grid.
    q=outer.z
    jj,ii=np.where((q>=.1*q.max())|(q<=.1*q.min()))
    box=outerb.z[jj.min():jj.max()+1,ii.min():ii.max()+1]
    H=box[box>0].mean()
    zone=wet&(abs(w)>=.1*np.max(abs(w[wet])))
    rows=[]
    def row(name,mask,val,depth):
        ref=w[mask];f=val[mask];q=summary(f)
        return dict(source=case,quantity=name,domain=tag,wet_cells=int(mask.sum()),H_m=depth,**q,
                    peak_relative_to_vertical=np.max(abs(f))/np.max(abs(ref)),
                    rms_relative_to_vertical=rms(f)/rms(ref))
    for tag,mask in [('all wet',wet),('wet stencil',inside),('wet stencil slope at most 1/3',mild),
                     ('wet source above 10 percent',zone),('wet mild stencil deeper than 100 m',mild&(h>100))]:
        for name,val in [('vertical',w),('horizontal',slope),('vertical plus horizontal',w+slope)]:
            rows.append(row(name,mask,val,''))
    for factor in [.5,1.,2.]:
        smoothw=smooth(w,x,y,H*factor)
        for tag,mask in [('all wet',wet),('wet source above 10 percent',zone)]:
            for name,val in [('filtered vertical',smoothw),('filter change',smoothw-w)]:
                rows.append(row(name,mask,val,H*factor))
    return rows

def fsp_compare(case, model):
    if case != 'USGS_v1':
        return []
    data = np.loadtxt(RUNS / case / 'surface_deformation.disp')
    xyz=evaluate(data[:,0],data[:,1],patches(model),'pyrocko')
    a_grid=dtt_grid(case)
    inside=((data[:,0]>=a_grid.x[0])&(data[:,0]<=a_grid.x[-1])&
            (data[:,1]>=a_grid.y[0])&(data[:,1]<=a_grid.y[-1]))
    rows=[compare(dict(source=case,grid='official us7000srb1_1',component=c),
                  xyz[:,i],data[:,3+i]) for i,c in enumerate(COMPONENTS)]
    rows.append(compare(dict(source=case,grid='supplied dtt3 vs official within coverage',component='up'),
                        a_grid.sample(data[inside,1],data[inside,0]),data[inside,5]))
    return rows

def convention_checks(case,model,dtt):
    jj,ii=np.mgrid[0:len(dtt.y):6,0:len(dtt.x):6]
    core=(abs(dtt.z[jj,ii])>.01)
    lon,lat,reference=dtt.x[ii[core]],dtt.y[jj[core]],dtt.z[jj[core],ii[core]]
    conventions=[]
    for variant in ['declared','mapped_top_midpoint','mapped_top_upstrike_corner','top_depth_as_center',
                    'depth_below_local_seabed','negative_rake','counterclockwise_strike','opposite_dip_side']:
        pred=evaluate(lon,lat,patches(model,variant),'pyrocko')[:,2]
        conventions.append(compare(dict(source=case,convention=variant,points=len(pred)),pred,reference))
    return conventions,lon,lat
