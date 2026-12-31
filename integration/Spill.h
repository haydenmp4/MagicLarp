// Called with premultiplied float RGBA, a top-down full-resolution matte,
// and the source pixel at (x,y). Positive matte y goes against image pitch.
// This same function runs on the CPU and on the host's CUDA stream.
#ifdef __CUDACC__
__device__
#endif
inline void cleanSpill(float* out,const float* src,int pitch,const unsigned char* mask,
                       int w,int h,int x,int y,int inv){
    if(out[3]<=0.f || src[3]<.001f || x<0 || y<0 || x>=w || y>=h)return;
    const unsigned char* m=mask+y*w+x;
    const int lo=x<2?-x:-2, hi=x+2<w?2:w-1-x;
    const int up=y<2?-y:-2, down=y+2<h?2:h-1-y;
    // Most pixels need only four byte reads. Also inspect the solid side
    // of a hard selection where the original backdrop may still be visible.
    int gx=int(m[hi])-m[lo],gy=int(m[down*w])-m[up*w];
    if(gx==0 && gy==0)return;
    if(inv){gx=-gx;gy=-gy;}
    const int ax=gx<0?-gx:gx,ay=gy<0?-gy:gy;
    if(ax+ay<80)return;
    const int dx=2*ax<ay?0:gx>0?1:-1;
    const int dy=2*ay<ax?0:gy>0?1:-1;
    const int step=dy*w+dx;
    // Stop at another contour. Never borrow a colour across a narrow
    // opening or across a transparent region of the source.
    int inward=0,outward=0;
    for(int k=1;k<=3;k++){
        int u=x+k*dx,v=y+k*dy;
        if(u<0||v<0||u>=w||v>=h)break;
        int a=inv?255-m[k*step]:m[k*step];
        if(a<100)break;
        if(a>=220)inward=k;
    }
    for(int k=1;k<=3;k++){
        int u=x-k*dx,v=y-k*dy;
        if(u<0||v<0||u>=w||v>=h)break;
        int a=inv?255-m[-k*step]:m[-k*step];
        if(a<=35)outward=k;
        else if(outward)break;
    }
    if(inward<2 || !outward)return;
    const long long offset=4*dx-(long long)dy*(pitch/4);
    const float* fg=src+offset*inward;
    const float* bg=src-offset*outward;
    if(fg[3]<.05f || bg[3]<.05f)return;
    // Estimate the component along the local foreground-to-background
    // colour vector. Leave unrelated highlights and texture alone.
    float axis[3],len=0.f,dot=0.f,dist=0.f;
    for(int c=0;c<3;c++){
        float f=fg[c]/fg[3],d=src[c]/src[3]-f;
        axis[c]=bg[c]/bg[3]-f;
        len+=axis[c]*axis[c];dot+=axis[c]*d;dist+=d*d;
    }
    if(len<.0004f || dot<=0.f || dot>1.15f*len)return;
    float mix=dot/len;
    float residual=dist-dot*mix;
    float confidence=1.f-residual/(.0004f+.12f*dist);
    if(confidence<=0.f)return;
    if(confidence>1.f)confidence=1.f;
    if(mix>1.f)mix=1.f;
    for(int c=0;c<3;c++){
        const float target=fg[c]*out[3]/fg[3];
        const float value=out[c]-axis[c]*mix*confidence*out[3];
        if(value<out[c] && target<out[c])out[c]=value<target?target:value;
        if(value>out[c] && target>out[c])out[c]=value>target?target:value;
    }
}
