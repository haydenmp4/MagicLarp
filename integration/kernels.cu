// Compiled ahead of time by make_ptx.py. Host buffers are bottom-up float RGBA.
struct Area { int x,y,w,h,pitch; };
struct Dot { int x,y,add; };
__device__ float* pixel(char* image,Area a,int x,int y){
    return (float*)(image+(long long)(y-a.y)*a.pitch)+4*(x-a.x);
}
extern "C" __global__ void pack(char* image,Area a,unsigned char* dst,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    bool proxy=w!=a.w;
    int sx=proxy?(int)((x+.5)*a.w/w)-1:x;
    int sy=proxy?a.h-(int)((y+.5)*a.h/h):a.h-1-y;
    auto p=pixel(image,a,sx+a.x,sy+a.y);
    for(int c=0;c<3;++c){
        float v=p[c];
        if(proxy){auto q=pixel(image,a,sx+a.x,sy-1+a.y);v=(v+p[4+c]+q[c]+q[4+c])*.25f;}
        dst[(y*w+x)*3+c]=(unsigned char)(fminf(1.f,fmaxf(0.f,v))*255.f+.5f);
    }
}
__device__ int sample(const unsigned char* mask,int x,int y,int w,int h,int pw,int ph){
    if(w==pw && h==ph)return mask[y*w+x];
    float sx=fminf(pw-1,fmaxf(0,(x+.5f)*pw/w-.5f)),sy=fminf(ph-1,fmaxf(0,(y+.5f)*ph/h-.5f));
    int a=int(sx),b=min(a+1,pw-1),t=int(sy)*pw,d=min(int(sy)+1,ph-1)*pw;
    int fx=int((sx-a)*256+.5f),fy=int((sy-int(sy))*256+.5f);
    int top=mask[t+a]*(256-fx)+mask[t+b]*fx,bot=mask[d+a]*(256-fx)+mask[d+b]*fx;
    return (top*(256-fy)+bot*fy+32768)>>16;
}
struct Gaussian { int radius; float weights[97]; };
extern "C" __global__ void expandAlpha(const unsigned char* a,unsigned char* out,int w,int h,int pw,int ph){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x<w&&y<h)out[y*w+x]=sample(a,x,y,w,h,pw,ph);
}
extern "C" __global__ void antialiasAlpha(const unsigned char* a,unsigned char* out,int w,int h,int amount){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int l=max(0,x-1),r=min(w-1,x+1),t=max(0,y-1)*w,m=y*w,b=min(h-1,y+1)*w;
    int sum=a[t+l]+2*a[t+x]+a[t+r]+2*(a[m+l]+2*a[m+x]+a[m+r])+a[b+l]+2*a[b+x]+a[b+r];
    out[m+x]=(unsigned char)coverageAA(a[m+x],sum,amount);
}
extern "C" __global__ void blurAlpha(const unsigned char* a,unsigned char* out,int w,int h,Gaussian g,int vertical){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    float v=g.weights[0]*a[y*w+x];
    for(int k=1;k<=g.radius;k++){
        int i=vertical?max(0,y-k)*w+x:y*w+max(0,x-k);
        int j=vertical?min(h-1,y+k)*w+x:y*w+min(w-1,x+k);
        v+=g.weights[k]*(a[i]+a[j]);
    }
    out[y*w+x]=(unsigned char)(v+.5f);
}
extern "C" __global__ void composite(char* src,Area in,char* out,Area dest,Area rect,
    const unsigned char* mask,int pw,int ph,int mode,int inv,float opacity,int tintIndex,int indicator,int rating,float decontam,int fringe,int cleanup){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=rect.w||y>=rect.h)return;
    x+=rect.x;y+=rect.y;
    auto dst=pixel(out,dest,x,y);
    int u=x-in.x,v=in.h-1-(y-in.y);
    if(u<0||v<0||u>=in.w||v>=in.h){for(int c=0;c<4;++c)dst[c]=0;return;}
    auto p=pixel(src,in,x,y);
    if(mode==3){for(int c=0;c<4;++c)dst[c]=p[c];return;}
    #define A(i,j) sample(mask,i,j,in.w,in.h,pw,ph)
    int value=A(u,v);
    float a=value/255.f;
    if(inv)a=1-a;
    if(mode==0 || mode==5){
        for(int c=0;c<4;++c)dst[c]=p[c]*a;
        if(cleanup)cleanSpill(dst,p,in.pitch,mask,in.w,in.h,u,v,inv);
        if(decontam&&a>0&&a<1&&p[3]>0){
            float best=a;
            float* interior=nullptr;
            for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
                int xx=u+dx*fringe,yy=v+dy*fringe;
                if(xx<0||xx>=in.w||yy<0||yy>=in.h)continue;
                float b=A(xx,yy)/255.f;
                if(inv)b=1-b;
                if(b>best){best=b;interior=pixel(src,in,x+dx*fringe,y-dy*fringe);}
            }
            if(interior&&interior[3]>.001f)for(int c=0;c<3;c++)
                dst[c]+=(interior[c]*dst[3]/interior[3]-dst[c])*decontam*(best-a);
        }
        if(mode==5){
            float bg=((u/14+v/14)&1)?.55f:.27f;
            for(int c=0;c<3;++c)dst[c]+=(1-dst[3])*bg;
            dst[3]=1;
        }
        return;
    }
    if(mode==1){for(int c=0;c<3;++c)dst[c]=a;dst[3]=1;return;}
    if(mode==9){
        float gray=.2126f*p[0]+.7152f*p[1]+.0722f*p[2];
        float neutral=fminf(1.f,opacity*1.25f);
        for(int c=0;c<3;++c){
            float fabric=p[c]*(1-neutral)+gray*neutral;
            dst[c]=opacity==0?p[c]:p[c]*(1-a)+a*fabric*(1-opacity);
        }
        dst[3]=p[3];return;
    }
    if(mode==8){
        for(int c=0;c<3;++c)dst[c]=p[c]*(1-a);
        dst[3]=1;return;
    }
    if(mode==6 || mode==7){
        float uncertainty=1-fabsf(2*a-1),score=(1-uncertainty)*rating/100;
        dst[0]=mode==6?1-score:uncertainty;
        dst[1]=mode==6?score:uncertainty;dst[2]=mode==6?0:uncertainty;dst[3]=1;return;
    }
    if(indicator>=0 && u<60 && v<10){
        dst[0]=indicator<80?1.f:.05f;dst[1]=indicator<50?.09f:.85f;dst[2]=.08f;dst[3]=1;return;
    }
    bool border=value>=128 && ((u>0&&A(u-1,v)<128)||(u+1<in.w&&A(u+1,v)<128)||
                              (v>0&&A(u,v-1)<128)||(v+1<in.h&&A(u,v+1)<128));
    const float colors[][3]={{.04f,.39f,1.f},{1,.45f,.02f},{.12f,.94f,.27f},{.6f,.2f,1},{1,.12f,.55f},{1,.025f,.025f},{1,.92f,.01f},{0,.95f,1},{1,1,1},{0,0,0}};
    const float* tint=colors[tintIndex&15];
    const float* edge=colors[tintIndex>>4];
    for(int c=0;c<3;++c){
        float color=mode==4?p[c]:p[c]*(1-a*opacity)+tint[c]*(a*opacity);
        dst[c]=border?color+(edge[c]-color)*fminf(1.f,2.f*opacity):color;
    }
    dst[3]=p[3];
}
__device__ float coverage(float d){return fminf(1,fmaxf(0,d+.5f));}
extern "C" __global__ void dot(char* out,Area a,Area rect,int cx,int cy,int add,float r){
    int x=blockIdx.x*blockDim.x+threadIdx.x+cx-41,y=blockIdx.y*blockDim.y+threadIdx.y+cy-41;
    if(x<rect.x||y<rect.y||x>=rect.x+rect.w||y>=rect.y+rect.h)return;
    auto p=pixel(out,a,x,y);
    float dx=abs(x-cx),dy=abs(y-cy),dist=sqrtf(dx*dx+dy*dy);
    float alpha=coverage(r*1.12f-dist),rim=coverage(r-dist);
    if(!alpha)return;
    float sign=fminf(r*.52f-dx,r*.12f-dy);
    if(add)sign=fmaxf(sign,fminf(r*.52f-dy,r*.12f-dx));
    float ink=coverage(fmaxf(sign,dist-r*.82f)),color[]={add?.02f:.9f,add?.61f:.09f,.22f};
    for(int c=0;c<3;++c)p[c]+=alpha*((1-rim)*.03f+rim*(ink+(1-ink)*color[c])-p[c]);
    p[3]+=alpha*(1-p[3]);
}
