// Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
// Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

// Latitude increases with the row. The depth input is positive in the ocean.
// A point freezes exactly once. Queue duplicates contain obsolete trial values.
extern "C" int march(const float *h, int ny, int nx, double lat0, double degree,
                     const int32_t *seeds, int nseed, float *t) {
    constexpr double rad = 3.14159265358979323846 / 180.;
    constexpr double g = 9.81;
    const double dy = 6371000. * rad * degree;
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<double> dx(ny);
    for (int j=0; j<ny; ++j) dx[j]=dy*std::cos(rad*(lat0+j*degree));
    const int n = ny*nx;
    std::fill(t,t+n,inf);
    std::vector<uint8_t> done(n);
    using Trial = std::pair<float,int>;
    std::priority_queue<Trial,std::vector<Trial>,std::greater<Trial>> queue;
    for (int s=0; s<nseed; ++s) {
        const int i=seeds[s];
        if(i<0 || i>=n || h[i]<=0) return -1;
        t[i]=0.f;
        queue.emplace(0.f,i);
    }
    auto frozen=[&](int i){ return done[i] ? t[i] : inf; };
    auto update=[&](int p,int j,int i) {
        if(done[p] || !(h[p]>0.f)) return;
        const double a=std::min(i>0 ? frozen(p-1) : inf, i+1<nx ? frozen(p+1) : inf);
        const double b=std::min(j>0 ? frozen(p-nx) : inf, j+1<ny ? frozen(p+nx) : inf);
        const double invc=1./std::sqrt(g*h[p]);
        const double sx=dx[j]*invc, sy=dy*invc;
        double v=std::min(a+sx,b+sy);
        if(v>std::max(a,b)) {
            const double ix=1./(sx*sx), iy=1./(sy*sy), diff=a-b;
            // Difference form avoids cancellation in large absolute arrival times.
            v=b+(ix*diff+std::sqrt(std::max(0.,ix+iy-ix*iy*diff*diff)))/(ix+iy);
        }
        if(static_cast<float>(v)<t[p]) {
            t[p]=static_cast<float>(v);
            queue.emplace(t[p],p);
        }
    };
    int accepted=0;
    while(!queue.empty()) {
        const auto [val,p]=queue.top();
        queue.pop();
        if(done[p] || val!=t[p]) continue;
        done[p]=1;
        ++accepted;
        const int j=p/nx,i=p-j*nx;
        if(i>0) update(p-1,j,i-1);
        if(i+1<nx) update(p+1,j,i+1);
        if(j>0) update(p-nx,j-1,i);
        if(j+1<ny) update(p+nx,j+1,i);
    }
    return accepted;
}
