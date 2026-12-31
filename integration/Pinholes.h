#pragma once
#include <algorithm>
#include <vector>

namespace ml {
// Work on the per-layer render copy. Cached predictions stay unmodified.
// Only the top-left start of an enclosed run can seed a repair. Temporarily
// mark visits opaque and undo them on rejection, avoiding a full label image.
inline bool fillTinyHoles(std::vector<unsigned char>& alpha,int w,int h,
                          const std::vector<int>& protectedPixels) {
    if(w<3 || h<3 || alpha.size()!=size_t(w)*h) return false;
    const double scale=std::clamp(std::max(w,h)/1920.,.75,2.);
    const int limit=int(24*scale*scale+.5), span=int(7*scale+.5);
    struct Pixel { int index; unsigned char value; };
    Pixel queue[96];
    bool changed=false;
    for(int y=1;y<h-1;++y){
        const int end=(y+1)*w-1;
        for(int i=y*w+1;i<end;++i){
            if(alpha[i]>=200 || alpha[i-1]<200 || alpha[i-w]<200 ||
               alpha[i-w-1]<200 || alpha[i-w+1]<200) continue;
            int count=1,lo=i%w,hi=lo;
            queue[0]={i,alpha[i]};
            alpha[i]=255;
            bool ok=true, dark=false;
            for(int k=0;k<count && ok;++k){
                int p=queue[k].index;
                dark|=queue[k].value<160;
                if(!protectedPixels.empty() &&
                   std::binary_search(protectedPixels.begin(),protectedPixels.end(),p)){
                    ok=false;break;
                }
                for(int dy=-1;dy<=1 && ok;++dy)for(int dx=-1;dx<=1;++dx){
                    int j=p+dy*w+dx;
                    if(alpha[j]>=200) continue;
                    int x=j%w;
                    lo=std::min(lo,x);hi=std::max(hi,x);
                    if(count>=limit || !x || x==w-1 || j<y*w || j>=(h-1)*w ||
                       hi-lo>=span || j/w-y>=span){
                        ok=false;break;
                    }
                    queue[count++]={j,alpha[j]};
                    alpha[j]=255;
                }
            }
            if(ok && dark) changed=true;
            else for(int k=0;k<count;++k)alpha[queue[k].index]=queue[k].value;
        }
    }
    return changed;
}
}
