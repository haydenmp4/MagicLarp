#pragma once
#include <ofxGPURender.h>
namespace ml {
struct Driver {
    HMODULE lib=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    template<class T>T get(const char* name){return lib?reinterpret_cast<T>(GetProcAddress(lib,name)):nullptr;}
#define API(method,symbol,...) using method##Type=int(*)(__VA_ARGS__);method##Type method=get<method##Type>("cu" #symbol)
    API(init,Init,unsigned);
    API(current,CtxGetCurrent,void**);
    API(push,CtxPushCurrent_v2,void*);
    API(pop,CtxPopCurrent_v2,void**);
    API(module,ModuleLoadData,void**,const void*);
    API(unload,ModuleUnload,void*);
    API(function,ModuleGetFunction,void**,void*,const char*);
    API(alloc,MemAlloc_v2,void**,size_t);
    API(release,MemFree_v2,void*);
    API(pin,MemAllocHost_v2,void**,size_t);
    API(unpin,MemFreeHost,void*);
    API(upload,MemcpyHtoDAsync_v2,void*,const void*,size_t,void*);
    API(download,MemcpyDtoHAsync_v2,void*,const void*,size_t,void*);
    API(sync,StreamSynchronize,void*);
    API(launch,LaunchKernel,void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
#undef API
    bool supported()const{return init&&current&&push&&pop&&module&&unload&&function&&alloc&&release&&pin&&unpin&&upload&&download&&sync&&launch;}
};
inline Driver& driver(){static Driver d;return d;}
inline void gpu(int error){if(error)throw std::runtime_error("Magic Larp CUDA error "+std::to_string(error));}
struct Area{int x,y,w,h,pitch;};
// Identical three-sigma Gaussian on host and device. Filter the final alpha
// after object composition so the saved prediction is independent of feather.
struct Gaussian {
    int radius;
    float weights[97]{};
    explicit Gaussian(int amount):radius(std::clamp(amount,0,32)*3){
        if(!radius)return;
        double sum=0;
        for(int i=0;i<=radius;i++){
            weights[i]=float(std::exp(-.5*i*i/(amount*amount)));
            sum+=(i?2:1)*weights[i];
        }
        for(int i=0;i<=radius;i++)weights[i]/=float(sum);
    }
};
inline void featherAlpha(Bytes& alpha,int w,int h,const Gaussian& g){
    Bytes temp(alpha.size());
    std::vector<float> row(w);
    for(int vertical=0;vertical<2;++vertical){
        for(int y=0;y<h;++y){
            const auto* line=alpha.data()+size_t(y)*w;
            for(int x=0;x<w;x++)row[x]=line[x]*g.weights[0];
            for(int k=1;k<=g.radius;k++){
                if(vertical){
                    const auto* a=alpha.data()+size_t(std::max(0,y-k))*w;
                    const auto* b=alpha.data()+size_t(std::min(h-1,y+k))*w;
                    for(int x=0;x<w;x++)row[x]+=g.weights[k]*(a[x]+b[x]);
                }else{
                    for(int x=0;x<w;x++)row[x]+=g.weights[k]*(line[std::max(0,x-k)]+line[std::min(w-1,x+k)]);
                }
            }
            for(int x=0;x<w;x++)temp[size_t(y)*w+x]=(unsigned char)(row[x]+.5f);
        }
        alpha.swap(temp);
    }
}
#include "EdgeAA.h"
#include "Spill.h"
inline void antialias(Bytes& alpha,int w,int h,int amount){
    if(!amount || w<=0 || h<=0)return;
    // Preserve the previous source row while overwriting the current row.
    Bytes prev(alpha.begin(),alpha.begin()+w),current(w);
    for(int y=0;y<h;++y){
        auto dst=alpha.data()+size_t(y)*w;
        std::memcpy(current.data(),dst,w);
        const auto* next=y+1<h?dst+w:current.data();
        auto column=[&](int x){return prev[x]+2*current[x]+next[x];};
        int mid=column(0),left=mid;
        for(int x=0;x<w;++x){
            int right=x+1<w?column(x+1):mid;
            dst[x]=(unsigned char)coverageAA(current[x],left+2*mid+right,amount);
            left=mid;mid=right;
        }
        prev.swap(current);
    }
}
struct Gpu {
    void *ctx=nullptr,*stream=nullptr,*module=nullptr,*pack=nullptr,*compose=nullptr,*dot=nullptr;
    void *scratch=nullptr,*pinned=nullptr,*blur=nullptr,*expand=nullptr,*aaKernel=nullptr;
    size_t capacity=0;
    void close()noexcept{
        if(!ctx)return;
        auto& d=driver();
        if(!d.push(ctx)){
            if(scratch)d.release(scratch);
            if(pinned)d.unpin(pinned);
            if(module)d.unload(module);
            void* old=nullptr;d.pop(&old);
        }
        scratch=pinned=module=ctx=nullptr;capacity=0;
    }
    ~Gpu(){close();}
    void begin(void* supplied){
        auto& d=driver();
        void* active=nullptr;
        if(!d.supported()||d.current(&active)||!active)throw std::runtime_error("CUDA context missing");
        stream=supplied;
        if(ctx==active)return;
        close();
        ctx=active;
        static const char code[]=
#include "Kernels.inc"
        ;
        try {
            gpu(d.module(&module,code));
            gpu(d.function(&pack,module,"pack"));
            gpu(d.function(&compose,module,"composite"));
            gpu(d.function(&dot,module,"dot"));
            gpu(d.function(&blur,module,"blurAlpha"));
            gpu(d.function(&expand,module,"expandAlpha"));
            gpu(d.function(&aaKernel,module,"antialiasAlpha"));
        }catch(...){close();throw;}
    }
    void reserve(size_t n){
        if(capacity>=n)return;
        auto& d=driver();
        if(scratch)d.release(scratch);
        if(pinned)d.unpin(pinned);
        capacity=0;scratch=pinned=nullptr;
        gpu(d.alloc(&scratch,n));
        gpu(d.pin(&pinned,n));
        capacity=n;
    }
    template<class... Args> void launch(void* kernel,int w,int h,Args... args){
        void* kernelArgs[]={&args...};
        gpu(driver().launch(kernel,(w+15)/16,(h+15)/16,1,16,16,1,0,stream,kernelArgs,nullptr));
    }
    Bytes rgb(void* pixels,Area a,int w,int h){
        size_t n=size_t(w)*h*3;
        reserve(n);
        launch(pack,w,h,pixels,a,scratch,w,h);
        gpu(driver().download(pinned,scratch,n,stream));
        gpu(driver().sync(stream));
        return Bytes((unsigned char*)pinned,(unsigned char*)pinned+n);
    }
    unsigned char* matteBuffer(size_t pixels,size_t output,int feather){
        reserve(std::max(pixels+1,feather?std::max(pixels,output)+output:pixels));
        return static_cast<unsigned char*>(pinned);
    }
    void startComposite(void* src,Area in,void* dst,Area out,Area rect,const Bytes& mask,
                        int pw,int ph,int mode,int inv,float opacity,int tint,int review,int score,float decontam,int fringe,int feather,int aa,int cleanup,bool staged){
        void* matte=scratch;
        if(mode!=3){
            const size_t n=size_t(in.w)*in.h;
            // Frozen playback can supply a larger plate than the Edit proxy.
            // The first pass must not overwrite samples it has yet to read.
            const size_t pixels=size_t(pw)*ph;
            const size_t plane=std::max(n,pixels);
            if(!staged){
                if(mask.size()!=pixels)throw std::runtime_error("Unexpected mask dimensions");
                std::memcpy(matteBuffer(pixels,n,feather||aa||(cleanup&&(pw!=in.w||ph!=in.h))),mask.data(),pixels);
            }
            matte=scratch;
            gpu(driver().upload(scratch,pinned,pixels,stream));
            if(feather||aa||(cleanup&&(pw!=in.w||ph!=in.h))){
                void* tmp=static_cast<unsigned char*>(scratch)+plane;
                if(pw!=in.w||ph!=in.h){
                    launch(expand,in.w,in.h,matte,tmp,in.w,in.h,pw,ph);
                    std::swap(tmp,matte);
                    pw=in.w;ph=in.h;
                }
                if(aa){
                    launch(aaKernel,pw,ph,matte,tmp,pw,ph,aa);
                    std::swap(tmp,matte);
                }
                if(feather){
                    Gaussian g(feather);
                    launch(blur,pw,ph,matte,tmp,pw,ph,g,0);
                    launch(blur,pw,ph,tmp,matte,pw,ph,g,1);
                }
            }
        }
        launch(compose,rect.w,rect.h,src,in,dst,out,rect,matte,pw,ph,mode,inv,opacity,tint,review,score,decontam,fringe,cleanup);
    }
    void finish(){gpu(driver().sync(stream));}
};
}
