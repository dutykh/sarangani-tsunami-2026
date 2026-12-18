// Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
// Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

#include <algorithm>
#include <cmath>
#include <vector>

// Cell-centred leapfrog long-wave equation, reflecting shoreline, 20-cell exterior sponge.
// Discrete face conductance times the signed elevation difference gives mass flux tendency.
extern "C" void propagate(const float *h,const float *init,int ny,int nx,double y0,double deg,double dt,
                          int nt,int stride,const int *gauges,int ng,float *out) {
    const int n=ny*nx;
    const double rad=std::acos(-1.)/180., dy=6371000.*deg*rad;
    std::vector<float> east(n),north(n),south(n),damp(n),a(init,init+n),b(init,init+n),c(n);
    for(int j=0;j<ny;++j) {
        const double lat=(y0+j*deg)*rad,dx=dy*std::cos(lat);
        for(int i=0;i<nx;++i) {
            const int q=j*nx+i;
            auto face=[&](int r){return h[q]>0&&h[r]>0 ? 2.*h[q]*h[r]/(h[q]+h[r]) : 0.;};
            if(i+1<nx) east[q]=9.81*face(q+1)*dt*dt/(dx*dx);
            if(j+1<ny) north[q]=9.81*face(q+nx)*dt*dt*std::cos(lat+deg*rad/2)/(dy*dy*std::cos(lat));
            if(j>0) south[q]=9.81*face(q-nx)*dt*dt*std::cos(lat-deg*rad/2)/(dy*dy*std::cos(lat));
            const double d=std::min({i,j,nx-1-i,ny-1-j});
            damp[q]=static_cast<float>(dt/70.*std::pow(std::max(0.,1.-d/20.),2));
        }
    }
    for(int step=0;step<=nt;++step) {
        if(step%stride==0) for(int i=0;i<ng;++i) out[(step/stride)*ng+i]=b[gauges[i]];
        if(step==nt) break;
        for(int j=1;j<ny-1;++j) {
            for(int i=1;i<nx-1;++i) {
                int q=j*nx+i;
                float L=east[q]*(b[q+1]-b[q])+east[q-1]*(b[q-1]-b[q])
                      +north[q]*(b[q+nx]-b[q])+south[q]*(b[q-nx]-b[q]);
                if(step==0) c[q]=b[q]+.5f*L;
                else c[q]=(2*b[q]-(1-damp[q])*a[q]+L)/(1+damp[q]);
            }
        }
        a.swap(b);b.swap(c);
    }
}
