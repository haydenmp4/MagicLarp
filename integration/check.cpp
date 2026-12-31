#include <algorithm>
// Minimal CPU OpenFX host for exercising the built DLL and installed SAM worker.
#define NOMINMAX
#include <windows.h>
#include <ofxImageEffect.h>
#include <ofxInteract.h>
#include <ofxDrawSuite.h>
#include <GL/gl.h>
#include <cmath>
#include <chrono>
#include <thread>
#include <map>
#include <string>
#include <vector>
#include <cassert>
#include <iostream>
#include <cstdarg>
#include <cstring>
#include "Bridge.h"
#include "Pinholes.h"
#include "Disk.h"
#include <unordered_map>
#include "Playback.h"
#include "Cuda.h"
struct TestGPU {
    void* stream=nullptr;
    void* buffers[3]{};
    void start(){
        auto& d=ml::driver();
        ml::gpu(d.init(0));
        void* ctx=nullptr;
        ml::gpu(d.get<int(*)(void**,int)>("cuDevicePrimaryCtxRetain")(&ctx,0));
        ml::gpu(d.push(ctx));
        ml::gpu(d.get<int(*)(void**,unsigned)>("cuStreamCreate")(&stream,1));
        std::cout<<"Testing CUDA stream"<<std::endl;
    }
    void* bind(int i,std::vector<float>& host){
        auto& d=ml::driver();
        size_t n=host.size()*sizeof(float);
        if(!buffers[i])ml::gpu(d.alloc(&buffers[i],n));
        if(i!=0){
            ml::gpu(d.get<int(*)(void*,void*,size_t)>("cuMemcpyHtoD_v2")(buffers[i],host.data(),n));
            ml::gpu(d.sync(nullptr));
        }
        return buffers[i];
    }
    void read(std::vector<float>& dst){
        auto& d=ml::driver();
        ml::gpu(d.sync(stream));
        ml::gpu(d.get<int(*)(void*,void*,size_t)>("cuMemcpyDtoH_v2")(dst.data(),buffers[0],dst.size()*4));
    }
    ~TestGPU(){
        if(stream){
            auto& d=ml::driver();
            for(auto p:buffers)if(p)d.release(p);
            d.get<int(*)(void*)>("cuStreamDestroy_v2")(stream);
            void* old=nullptr;d.pop(&old);
            d.get<int(*)(int)>("cuDevicePrimaryCtxRelease_v2")(0);
        }
    }
} deviceTest;

using P=OfxPropertySetHandle;
using E=OfxImageEffectHandle;
using C=OfxImageClipHandle;
using S=OfxParamSetHandle;
using H=OfxParamHandle;
int W=480, B=270;
double cpuMs(){
    FILETIME start,end,user,kernel;
    assert(GetProcessTimes(GetCurrentProcess(),&start,&end,&kernel,&user));
    auto ms=[](FILETIME value){return (double(value.dwHighDateTime)*4294967296.+value.dwLowDateTime)/10000.;};
    return ms(kernel)+ms(user);
}
int motion(int frame){return 80-std::abs(std::abs(frame)%160-80);}
int requestSpan=0;
thread_local bool swapSubject=false;
struct Props {
    std::map<std::string,void*> ptr;
    std::map<std::string,std::string> strings;
    std::map<std::string,int> numbers;
    double time=0;
    bool stringParam=false;
    double penX=125,penY=165;
    std::vector<float> rgba;
    P id(){return (P)this;}
    void image(int index) {
        rgba.resize(W*B*4);
        for(int y=0;y<B;y++) for(int x=0;x<W;x++){
            const int a=x*480/W-(105+2*motion(index)), b=370-x*480/W, c=y*270/B-165;
            const bool orange=a*a+c*c<45*45, green=b*b+c*c<45*45;
            auto p=rgba.data()+4*(y*W+x);
            p[0]=orange?.95f:green?.28f:.1f;
            p[1]=orange?.55f:green?.8f:.16f;
            p[2]=orange?.1f:green?.6f:.25f;
            p[3]=1;
        }
        ptr[kOfxImagePropData]=rgba.data();
        numbers[kOfxImagePropRowBytes]=W*16;
        strings[kOfxImageEffectPropPixelDepth]=kOfxBitDepthFloat;
        strings[kOfxImageEffectPropComponents]=kOfxImageComponentRGBA;
    }
};
Props host;
thread_local Props effect, args, out, dst;
thread_local std::map<std::string,Props> clips,controls;
thread_local std::map<int,Props> frames;
OfxPropertySuiteV1 props{};
OfxParameterSuiteV1 params{};
OfxImageEffectSuiteV1 effects{};
OfxInteractSuiteV1 interaction{};
OfxDrawSuiteV1 drawing{};
int redraws=0,polygons=0;
thread_local int cancelAfter=-1,received=0,released=0,invalidImage=0;
OfxPluginEntryPoint* duringEdit=nullptr;
void* viewerHandle=nullptr;
OfxPlugin* changeDuringFetch=nullptr;
bool editing=false,dirty=false;
std::map<int,std::string> slaves;
OfxPointD center{};
// Exercise legacy viewer drawing in an offscreen Windows bitmap. No window
// or running Resolve instance is needed for a real GL readback.
void checkGL(OfxPluginEntryPoint* callback,Props& overlay) {
    HDC dc=CreateCompatibleDC(nullptr);
    assert(dc);
    BITMAPINFO info{};
    info.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth=W;
    info.bmiHeader.biHeight=B;
    info.bmiHeader.biPlanes=1;
    info.bmiHeader.biBitCount=32;
    void* pixels=nullptr;
    auto bitmap=CreateDIBSection(dc,&info,DIB_RGB_COLORS,&pixels,nullptr,0);
    assert(bitmap);
    auto old=SelectObject(dc,bitmap);
    PIXELFORMATDESCRIPTOR pfd{};
    pfd.nSize=sizeof(pfd);
    pfd.nVersion=1;
    pfd.dwFlags=PFD_DRAW_TO_BITMAP|PFD_SUPPORT_OPENGL|PFD_GENERIC_FORMAT;
    pfd.iPixelType=PFD_TYPE_RGBA;
    pfd.cColorBits=32;
    auto format=ChoosePixelFormat(dc,&pfd);
    if(format && SetPixelFormat(dc,format,&pfd)) {
        auto context=wglCreateContext(dc);
        assert(context && wglMakeCurrent(dc,context));
        glViewport(0,0,W,B);
        glOrtho(0,W,0,B,-1,1);
        glClear(GL_COLOR_BUFFER_BIT);
        assert(callback(kOfxInteractActionDraw,&overlay,args.id(),nullptr)==0);
        unsigned char sample[4]{};
        glReadPixels(125,165,1,1,GL_RGBA,GL_UNSIGNED_BYTE,sample);
        assert(sample[0]>240 && sample[1]>240 && sample[2]>240);
        glReadPixels(128,168,1,1,GL_RGBA,GL_UNSIGNED_BYTE,sample);
        assert(sample[0]<30 && sample[1]>125 && glGetError()==GL_NO_ERROR);
        std::cout<<"Live GL marker verified before first render"<<std::endl;
        wglMakeCurrent(nullptr,nullptr);
        wglDeleteContext(context);
    } else std::cout<<"GL bitmap format unavailable"<<std::endl;
    SelectObject(dc,old);
    DeleteObject(bitmap);
    DeleteDC(dc);
}
int getValue(H p,...) {
    va_list a; va_start(a,p);
    if(((Props*)p)->stringParam) *va_arg(a,char**)=((Props*)p)->strings[kOfxParamPropDefault].data();
    else *va_arg(a,int*)=((Props*)p)->numbers[kOfxParamPropDefault];
    va_end(a);return 0;
}
int getTimed(H p,double time,...) {
    va_list a; va_start(a,time);
    if(((Props*)p)->stringParam) *va_arg(a,char**)=((Props*)p)->strings[kOfxParamPropDefault].data();
    else *va_arg(a,int*)=((Props*)p)->numbers[kOfxParamPropDefault];
    va_end(a);return 0;
}
int setValue(H p,...) {
    va_list a; va_start(a,p);
    if(((Props*)p)->stringParam) ((Props*)p)->strings[kOfxParamPropDefault]=va_arg(a,const char*);
    else {
        auto& control=*(Props*)p;
        int next=va_arg(a,int);
        // Simulate an image cache that ignores string-only changes.
        if(&control==&controls.at("selectionRevision") &&
           control.numbers[kOfxParamPropEvaluateOnChange] &&
           control.strings[kOfxParamPropCacheInvalidation]==kOfxParamInvalidateAll &&
           control.numbers[kOfxParamPropDefault]!=next) dirty=true;
        control.numbers[kOfxParamPropDefault]=next;
    }
    va_end(a);return 0;
}
static void checkSpill(){
    // Premultiplied, partially transparent input. Try light, dark and
    // chromatic spill over both black and white output backgrounds.
    constexpr int w=16,h=12;
    const float back[][3]={{.02f,.96f,.11f},{1,.06f,.02f},{1,1,1},{0,0,0}};
    const float fg[3]={.32f,.28f,.17f};
    double before=0,after=0;
    for(auto& bg:back)for(int inv:{0,1})for(int vertical:{0,1}){
        ml::Bytes mask(w*h);
        float source[h*w*4]{};
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            int d=(vertical?y:x)-6;
            int a=d<0?0:d==0?128:255;
            mask[y*w+x]=(unsigned char)(inv?255-a:a);
            float mix=d<0?1.f:d==0?.7f:d==1?.4f:0;
            auto p=source+4*((h-1-y)*w+x);
            p[3]=.65f;
            for(int c=0;c<3;c++)p[c]=p[3]*(fg[c]*(1-mix)+bg[c]*mix);
        }
        for(int d:{0,1,2,3}){
            int x=vertical?6:6+d,y=vertical?6+d:6;
            auto p=source+4*((h-1-y)*w+x);
            float result[4],raw[4],a=d?1.f:128/255.f;
            for(int c=0;c<4;c++)raw[c]=result[c]=p[c]*a;
            ml::cleanSpill(result,p,w*16,mask.data(),w,h,x,y,inv);
            assert(result[3]==raw[3]);
            for(float canvas:{0.f,1.f})for(int c=0;c<3;++c){
                float background=(1-result[3])*canvas;
                float ideal=fg[c]*result[3]+background;
                before+=std::abs((raw[c]+background)-ideal);
                after+=std::abs((result[c]+background)-ideal);
                assert(std::abs(result[c]-fg[c]*result[3])<.0001f);
            }
        }
        // A one-pixel line has no reliable interior to borrow from.
        std::fill(mask.begin(),mask.end(),(unsigned char)(inv?255:0));
        mask[6*w+6]=inv?0:255;
        auto p=source+4*((h-1-6)*w+6);
        float line[4];std::copy_n(p,4,line);
        ml::cleanSpill(line,p,w*16,mask.data(),w,h,6,6,inv);
        assert(std::equal(p,p+4,line));
    }
    assert(after<before*.001);
    std::cout<<"Controlled edge RGB error "<<before<<" -> "<<after<<std::endl;
}

static void checkSnapshots(){
    // A unique test key keeps this fixture independent of user snapshots.
    auto key=ml::hash("test-"+std::to_string(GetCurrentProcessId())+"-"+std::to_string(GetTickCount64()));
    ml::Playback p;
    ml::PageCache cache;
    std::vector<std::string> sums;
    for(int i=-10;i<11;i++){
        auto data=std::make_shared<ml::Bytes>(1024*64,static_cast<unsigned char>(i+10));
        sums.push_back(ml::hash(*data));
        p.remember(key,i,{data,512,256},128*1024);
    }
    assert(p.recent.size()==2 && p.overflow.slots.size()==19);
    size_t count=0;
    auto id=cache.freeze(p,key,"",count);
    assert(count==21 && id.size()==64);
    cache.purge();
    assert(!cache.get("../bad",key,0).alpha && !cache.get(id,"wrong",0).alpha);
    for(int i=10;i>=-10;--i){
        auto loaded=cache.get(id,key,i);
        assert(loaded.alpha && ml::hash(*loaded.alpha)==sums[i+10]);
    }
    assert(cache.freeze(p,key,id,count)==id);
    p.remember(key,15,{std::make_shared<ml::Bytes>(800,static_cast<unsigned char>(33)),100,100},128*1024);
    auto more=cache.freeze(p,key,id,count);
    assert(count==22 && more!=id && !more.empty());
    cache.purge();
    assert(!cache.get(id,key,15).alpha && cache.get(more,key,15).alpha);
    auto dir=ml::snapshot::directory(false);
    auto file=dir/(id+".mlf");
    // Test corruption and truncation only on the uniquely keyed fixture.
    {std::fstream f(file,std::ios::binary|std::ios::in|std::ios::out);f.put('X');assert(f);}
    cache.purge();
    assert(!cache.get(id,key,-10).alpha && cache.get(id,key,10).alpha);
    ml::fs::resize_file(file,3);
    cache.purge();
    assert(!cache.get(id,key,10).alpha);
    assert(ml::fs::remove(file));
    assert(ml::fs::remove(dir/(more+".mlf")));
    cache.purge();
    assert(!cache.get(more,key,15).alpha);
    std::cout<<"Spill, negative frames, extension, old project, corruption, truncation and missing files passed"<<std::endl;
}

int main(int argc,char** argv) {
    if(argc==2 && !strcmp(argv[1],"snapshots")){checkSnapshots();return 0;}
    checkSpill();
    assert(argc>=2);
    std::cout<<"PID "<<GetCurrentProcessId()<<std::endl;
    auto dll=LoadLibraryA(argv[1]);
    assert(dll);
    auto plugin=((OfxPlugin*(*)(int))GetProcAddress(dll,"OfxGetPlugin"))(0);
    assert(plugin && std::string(plugin->pluginIdentifier)=="org.maskflow.SAM21");
    if(ml::setting("CHECK_CUDA",0,0,1)){
        deviceTest.start();
        args.numbers[kOfxImageEffectPropCudaEnabled]=1;
        args.ptr[kOfxImageEffectPropCudaStream]=deviceTest.stream;
    }
    host.numbers[kOfxImageEffectPropTemporalClipAccess]=1;
    props.propSetInt=[](P p,const char* k,int,int v){((Props*)p)->numbers[k]=v;return 0;};
    props.propGetInt=[](P p,const char* k,int,int* v){*v=((Props*)p)->numbers[k];return 0;};
    static thread_local std::map<int,std::string> pickChoices;
    props.propSetString=[](P p,const char* k,int i,const char* v){
        if(!strcmp(k,kOfxInteractPropSlaveToParam)) slaves[i]=v;
        if(!strcmp(k,kOfxParamPropChoiceOption) && controls.count("pick") && p==controls.at("pick").id())
            pickChoices[i]=v;
        ((Props*)p)->strings[k]=v;return 0;
    };
    props.propGetString=[](P p,const char* k,int,char** v){*v=((Props*)p)->strings[k].data();return 0;};
    props.propSetPointer=[](P p,const char* k,int,void* v){((Props*)p)->ptr[k]=v;return 0;};
    props.propSetDoubleN=[](P,const char*,int n,const double* spans){
        requestSpan=0;
        for(int i=0;i<n;i+=2) requestSpan+=int(spans[i+1]-spans[i])+1;
        return 0;
    };
    props.propGetPointer=[](P p,const char* k,int,void** v){*v=((Props*)p)->ptr[k];return 0;};
    props.propGetDouble=[](P p,const char* k,int index,double* v){
        if(!strcmp(k,kOfxImageEffectPropFrameRange)){*v=index?15.:5.;return 0;}
        if(!strcmp(k,kOfxInteractPropPixelScale)) *v=1.;
        else *v=!strcmp(k,kOfxInteractPropPenPosition)?(index?((Props*)p)->penY:((Props*)p)->penX):((Props*)p)->time;
        return 0;
    };
    props.propGetIntN=[](P,const char*,int,int* v){v[0]=v[1]=0;v[2]=W;v[3]=B;return 0;};
    effects.getPropertySet=[](E e,P* p){*p=(P)e;return 0;};
    effects.getParamSet=[](E e,S* s){*s=(S)e;return 0;};
    effects.clipDefine=[](E,const char* name,P* p){*p=clips[name].id();return 0;};
    effects.clipGetHandle=[](E,const char* name,C* c,P*){*c=(C)&clips.at(name);return 0;};
    effects.clipGetPropertySet=[](C c,P* p){*p=(P)c;return 0;};
    effects.clipGetImage=[](C c,double t,const OfxRectD*,P* p){
        if(invalidImage==1){*p=nullptr;return 0;}
        ++received;
        if(c==(C)&clips.at("Output")) {
            *p=dst.id();
            if(deviceTest.stream)dst.ptr[kOfxImagePropData]=deviceTest.bind(0,dst.rgba);
        }
        else {
            auto& src=frames[int(t)];src.image(swapSubject?int(t)+50:int(t));*p=src.id();
            src.strings[kOfxImagePropUniqueIdentifier]=(swapSubject?"changed":"original")+std::to_string(int(t));
            if(deviceTest.stream)src.ptr[kOfxImagePropData]=deviceTest.bind(t==args.time?1:2,src.rgba);
            if(invalidImage==2) src.numbers[kOfxImagePropRowBytes]=W*16-4;
            if(invalidImage==3) src.ptr[kOfxImagePropData]=nullptr;
            if(changeDuringFetch) {
                auto pluginToNotify=changeDuringFetch;
                changeDuringFetch=nullptr;
                Props change;
                change.strings[kOfxPropName]="Source";
                assert(pluginToNotify->mainEntry(kOfxActionInstanceChanged,&effect,change.id(),nullptr)==0);
            }
        }
        return 0;
    };
    effects.clipReleaseImage=[](P image){assert(image);++released;
        if(deviceTest.stream && image==dst.id())deviceTest.read(dst.rgba);return 0;};
    effects.clipGetRegionOfDefinition=[](C,double,OfxRectD* r){*r={0,0,double(W),double(B)};return 0;};
    interaction.interactGetPropertySet=[](OfxInteractHandle h,P* p){*p=(P)h;return 0;};
    interaction.interactRedraw=[](OfxInteractHandle){++redraws;return kOfxStatFailed;};
    drawing.setColour=[](OfxDrawContextHandle,const OfxRGBAColourF*){return 0;};
    drawing.draw=[](OfxDrawContextHandle ctx,OfxDrawPrimitive type,const OfxPointD* v,int n){
        assert(ctx && type==kOfxDrawPrimitivePolygon && n>=4);
        center={(v[0].x+v[n/2].x)/2,(v[0].y+v[n/2].y)/2};
        ++polygons;
        return 0;
    };
    effects.abort=[](E){return int(cancelAfter>=0 && cancelAfter--==0);};
    params.paramDefine=[](S,const char* type,const char* name,P* p){
        controls[name].stringParam=!strcmp(type,kOfxParamTypeString);
        *p=controls[name].id();return 0;
    };
    params.paramGetHandle=[](S,const char* name,H* h,P* p){*h=(H)&controls.at(name);if(p)*p=(P)*h;return 0;};
    params.paramGetValue=getValue;
    params.paramGetValueAtTime=getTimed;
    params.paramSetValue=setValue;
    params.paramEditBegin=[](S,const char*){assert(!editing);editing=true;return 0;};
    params.paramEditEnd=[](S){
        assert(editing);
        if(duringEdit){
            auto nested=duringEdit;
            duringEdit=nullptr;
            assert(nested(kOfxInteractActionPenDown,viewerHandle,args.id(),nullptr)==kOfxStatReplyDefault);
        }
        editing=false;return 0;
    };
    OfxHost api{host.id(),[](P,const char* name,int)->const void*{
        if(!strcmp(name,kOfxImageEffectSuite)) return &effects;
        if(!strcmp(name,kOfxPropertySuite)) return &props;
        if(!strcmp(name,kOfxParameterSuite)) return &params;
        if(!strcmp(name,kOfxInteractSuite)) return &interaction;
        if(!strcmp(name,kOfxDrawSuite)) return &drawing;
        return nullptr;
    }};
    plugin->setHost(&api);
    auto call=[&](const char* a){
        int status=plugin->mainEntry(a,&effect,args.id(),out.id());
        if(status){std::cerr<<a<<" failed "<<status<<std::endl;exit(1);}
    };
    call(kOfxActionLoad);
    call(kOfxActionDescribe);
    call(kOfxImageEffectActionDescribeInContext);
    call(kOfxActionCreateInstance);
    auto set=[](const char* k,int v){controls.at(k).numbers[kOfxParamPropDefault]=v;};
    if(argc>2 && !strcmp(argv[2],"retireWarm")){
        for(int i=0;i<80;i++){
            call(kOfxActionDestroyInstance);
            call(kOfxActionCreateInstance);
        }
        call(kOfxActionBeginInstanceEdit);
        Sleep(30);
        call(kOfxActionDestroyInstance);
        call(kOfxActionUnload);
        std::cout<<"Cancelled 80 pending launches and closed during startup"<<std::endl;
        return 0;
    }
    if(argc>2 && !strcmp(argv[2],"startup")){
        assert(!deviceTest.stream);
        W=1920;B=1080;dst.image(0);
        set("quality",argc>3?atoi(argv[3]):0);
        set("aiModel",ml::setting("CHECK_MODEL",0,0,5));
        Props viewer;
        viewer.ptr[kOfxPropEffectInstance]=&effect;
        auto overlay=(OfxPluginEntryPoint*)effect.ptr.at(kOfxImageEffectPluginPropOverlayInteractV2);
        if(argc>5)Sleep(std::clamp(atoi(argv[5]),0,180000));
        auto start=std::chrono::steady_clock::now();
        auto elapsed=[&]{return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();};
        plugin->mainEntry(kOfxActionBeginInstanceEdit,&effect,args.id(),out.id());
        assert(overlay(kOfxActionCreateInstance,&viewer,nullptr,nullptr)==0);
        std::cout<<"Open editor ms "<<elapsed()<<std::endl;
        call(kOfxImageEffectActionRender);
        assert(dst.rgba==frames[0].rgba);
        if(argc>4)Sleep(std::clamp(atoi(argv[4]),0,180000));
        for(int i=0;i<2;i++){
            args.penX=(105+12*i)*4;args.penY=165*4;
            start=std::chrono::steady_clock::now();
            assert(overlay(kOfxInteractActionPenDown,&viewer,args.id(),out.id())==0);
            assert(overlay(kOfxInteractActionPenUp,&viewer,args.id(),out.id())==0);
            double pen=elapsed();
            assert(controls.at("view").numbers[kOfxParamPropDefault]==2);
            call(kOfxImageEffectActionRender);
            std::cout<<"Click "<<i+1<<" pen ms "<<pen<<" through mask ms "<<elapsed()<<std::endl;
            assert(dst.rgba[(660*W+350)*4+2]>.35f && received==released);
        }
        assert(overlay(kOfxActionDestroyInstance,&viewer,nullptr,nullptr)==0);
        plugin->mainEntry(kOfxActionEndInstanceEdit,&effect,args.id(),out.id());
        call(kOfxActionDestroyInstance);call(kOfxActionUnload);
        return 0;
    }
    if(argc>2 && !strcmp(argv[2],"multi")){
        assert(!deviceTest.stream);
        W=1920; B=1080;
        auto node=[&](int index){
            call(kOfxImageEffectActionDescribeInContext);
            call(kOfxActionCreateInstance);
            dst.image(0);
            set("active",1);set("view",0);set("x",index==1?77:22);set("y",39);
            set("quality",index==2?3:0);
            for(int i=0;i<=80;++i){
                args.time=i;
                call(kOfxImageEffectActionRender);
                assert(received==released);
                auto row=dst.rgba.data()+4*W*165*4;
                assert((row[16*(105+2*i)+3]>.9f)==(index!=1));
                assert((row[16*370+3]>.9f)==(index==1));
                auto n=frames.extract(i);n.key()=i+1;frames.insert(std::move(n));
            }
            call(kOfxActionDestroyInstance);
        };
        auto start=GetTickCount64();
        std::thread a(node,0),b(node,1),c(node,2);
        a.join();b.join();c.join();
        call(kOfxActionDestroyInstance);
        call(kOfxActionUnload);
        std::cout<<"3 concurrent nodes, 243 tracked frames ms "<<GetTickCount64()-start<<std::endl;
        return 0;
    }
    if(argc>2) {
        bool uhd=ml::setting("CHECK_UHD",0,0,1)!=0;
        W=uhd?3840:1920;B=uhd?2160:1080;
        const int fullW=W,fullH=B;
        dst.image(0);
        set("active",1);set("view",0);set("x",22);set("y",39);
        bool freeze=!strcmp(argv[2],"freeze");
        bool pages=!strcmp(argv[2],"pages")||freeze;
        if(pages)set("view",2);
        if(argc>3) set("quality",atoi(argv[3]));
        set("aiModel",ml::setting("CHECK_MODEL",0,0,5));
        set("accuracy",ml::setting("CHECK_ACCURACY",5,1,10));
        std::cout<<"Quality "<<controls["quality"].numbers[kOfxParamPropDefault]<<std::endl;
        if(!strcmp(argv[2],"restore") || !strcmp(argv[2],"missing")){
            assert(argc>=6);
            std::ifstream state(argv[5]);
            std::string token;
            state>>token;
            assert(token.size()==64);
            std::vector<std::string> expected;
            std::string sum;
            while(state>>sum)expected.push_back(sum);
            assert(int(expected.size())==atoi(argv[4]));
            call(kOfxActionDestroyInstance);
            controls.at("freezeId").strings[kOfxParamPropDefault]=token;
            call(kOfxActionCreateInstance);
            if(!strcmp(argv[2],"missing")){
                args.time=1;
                call(kOfxImageEffectActionGetFramesNeeded);
                assert(requestSpan==2);
                std::cout<<"Unavailable frame falls back to live rendering"<<std::endl;
            }else{
                assert(controls.at("freezePlayback").strings[kOfxPropLabel]=="Frozen frames    "+std::to_string(expected.size()+1));
                auto start=GetTickCount64();
                for(int fi=int(expected.size());fi>0;--fi){
                    args.time=fi;
                    if(fi==int(expected.size()/2))call(kOfxActionPurgeCaches);
                    call(kOfxImageEffectActionGetFramesNeeded);
                    assert(requestSpan==1);
                    int before=received;
                    call(kOfxImageEffectActionRender);
                    assert(received-before==2 && received==released);
                    ml::Bytes alpha(W*B);
                    for(int j=0;j<W*B;++j)alpha[j]=(unsigned char)(dst.rgba[j*4+3]*255+.5f);
                    assert(ml::hash(alpha)==expected[fi-1]);
                    frames.erase(fi);
                }
                std::cout<<expected.size()<<" cold reopened masks match byte-for-byte, reverse and purge passed in "
                    <<GetTickCount64()-start<<" ms"<<std::endl;
                args.time=double(expected.size()+1);
                call(kOfxImageEffectActionGetFramesNeeded);assert(requestSpan==2);
                args.time=1;
                set("tolerance",20);
                call(kOfxImageEffectActionGetFramesNeeded);assert(requestSpan==2);
                set("tolerance",50);
                call(kOfxImageEffectActionGetFramesNeeded);assert(requestSpan==1);
            }
            call(kOfxActionDestroyInstance);call(kOfxActionUnload);
            return 0;
        }
        auto cold=GetTickCount64();
        call(kOfxImageEffectActionRender);
        std::cout<<"First mask ms "<<GetTickCount64()-cold<<std::endl;
        if(!strcmp(argv[2],"feather")){
            const auto original=dst.rgba;
            set("feather",8);
            call(kOfxImageEffectActionRender);
            float edge=dst.rgba[4*(660*W+600)+3];
            assert(edge>.12f && edge<.88f);
            set("feather",0);
            call(kOfxImageEffectActionRender);
            assert(dst.rgba==original && received==released);
            std::cout<<"1080p feather round trip passed, alpha "<<edge<<std::endl;
            call(kOfxActionDestroyInstance);call(kOfxActionUnload);
            return 0;
        }
        if(!strcmp(argv[2],"idle")) {
            std::cout<<"Checking a 65-second idle interval"<<std::endl;
            Sleep(65000);
            args.time=480;
            call(kOfxImageEffectActionGetFramesNeeded);
            assert(requestSpan==2);
            int before=received;
            call(kOfxImageEffectActionRender);
            assert(received-before<=3 && received==released);
            assert(dst.rgba[(165*4*W+105*4)*4+3]>.9f);
            std::cout<<"Resumed after idle"<<std::endl;
            call(kOfxActionDestroyInstance);
            call(kOfxActionUnload);
            return 0;
        }
        int count=argc>4?std::clamp(atoi(argv[4]),1,1440):12;
        bool reverse=!strcmp(argv[2],"reverse");
        auto button=[&](const char* id){
            args.strings[kOfxPropName]=id;args.strings[kOfxPropChangeReason]=kOfxChangeUserEdited;
            call(kOfxActionInstanceChanged);
        };
        std::vector<std::string> digests;
        for(int pass=0;pass<(freeze?4:pages?3:2);++pass){
            if(pages && pass==1){
                if(freeze){
                    button("freezePlayback");
                    assert(!controls.at("freezeId").strings[kOfxParamPropDefault].empty());
                    assert(controls.at("freezeId").numbers.at(kOfxParamPropPersistant)==1);
                    call(kOfxActionPurgeCaches);
                }
                call(kOfxActionDestroyInstance);call(kOfxActionCreateInstance);
                set("view",0);
            }
            if(freeze&&pass==3){
                if(argc>5){
                    std::ofstream state(argv[5]);
                    state<<controls.at("freezeId").strings[kOfxParamPropDefault]<<"\n";
                    for(auto& sum:digests)state<<sum<<"\n";
                    state.close();
                    assert(state);
                }
                set("tinyHoles",0);
                call(kOfxImageEffectActionGetFramesNeeded);assert(requestSpan==2);
                set("tinyHoles",1);
                call(kOfxImageEffectActionGetFramesNeeded);assert(requestSpan==1);
                std::cout<<"Tiny hole switch isolates frozen masks"<<std::endl;
                set("tolerance",30);
                call(kOfxImageEffectActionGetFramesNeeded);assert(requestSpan==2);
                set("tolerance",50);
                W=960;B=540;dst.image(0);set("feather",4);
                call(kOfxImageEffectActionGetFramesNeeded);assert(requestSpan==1);
                call(kOfxImageEffectActionRender);
                assert(received==released && dst.rgba[(330*W+2*(105+2*motion(count)))*4+3]>.9f);
                W=fullW;B=fullH;dst.image(0);set("feather",0);
                int savedAccuracy=controls.at("accuracy").numbers[kOfxParamPropDefault];
                set("accuracy",savedAccuracy==10?1:10);
                call(kOfxImageEffectActionGetFramesNeeded);assert(requestSpan==2);
                set("accuracy",savedAccuracy);
                call(kOfxImageEffectActionGetFramesNeeded);assert(requestSpan==1);
                button("thawPlayback");
                assert(controls.at("freezeId").strings[kOfxParamPropDefault].empty());
                // Replay the same input order as pass zero, including the
                // reference. Fast flow uses the previous requested AI frame.
                args.time=0;
                call(kOfxImageEffectActionRender);
                assert(received==released);
            }
            auto start=GetTickCount64();
            double cpu=cpuMs();
            double sum=0;
            std::vector<double> ms;
            for(int i=1;i<=count;++i) {
                auto tick=std::chrono::steady_clock::now();
                int fi=reverse && pass?count-i+1:i;
                args.time=fi;
                call(kOfxImageEffectActionGetFramesNeeded);
                if(freeze && pass)assert(requestSpan==(pass==3?2:1));
                int before=received;
                call(kOfxImageEffectActionRender);
                if(freeze && (pass==1 || pass==2))assert(received-before==2);
                assert(received==released);
                ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tick).count());
                // The test host keeps one reusable source buffer, even for long shots.
                auto node=frames.extract(fi);
                node.key()=reverse && pass?fi-1:i<count?i+1:(reverse?count:1);
                frames.insert(std::move(node));
                int hit=0,total=0;
                ml::Bytes alphaBytes;
                if(freeze && (pass==1||pass==3))alphaBytes.resize(W*B);
                for(int y=0;y<B;++y) for(int x=0;x<W;++x) {
                    int a=x*480/W-(105+2*motion(fi)),c=y*270/B-165;
                    bool truth=a*a+c*c<45*45,alpha=pages&&!pass?dst.rgba[(y*W+x)*4+2]>.4f:dst.rgba[(y*W+x)*4+3]>.5f;
                    if(pages&&!pass&&x*480/W>300)alpha=false;
                    if(!alphaBytes.empty())alphaBytes[y*W+x]=(unsigned char)(dst.rgba[(y*W+x)*4+3]*255+.5f);
                    hit+=truth&&alpha;total+=truth||alpha;
                }
                sum+=double(hit)/total;
                if(freeze && pass==1)digests.push_back(ml::hash(alphaBytes));
                if(freeze && pass==3)assert(digests.at(i-1)==ml::hash(alphaBytes));
                assert(hit>.9*total || (pages&&!pass));
            }
            std::sort(ms.begin(),ms.end());
            std::cout<<"host CPU ms "<<cpuMs()-cpu<<" p50/p95 ms "<<ms[count/2]<<"/"<<ms[count*95/100]<<" ";
            std::cout<<B<<"p "<<(pass?"repeat":"fresh")<<" "<<count<<" frames ms "<<GetTickCount64()-start<<" mean IoU "<<sum/count<<" source frames requested at end "<<requestSpan<<std::endl;
        }
        if(freeze)std::cout<<"Frozen frames match live alpha, settings, proxy scaling and unfreeze passed"<<std::endl;
        call(kOfxActionDestroyInstance);
        call(kOfxActionUnload);
        return 0;
    }
    dst.image(0);
    call(kOfxImageEffectActionRender);
    assert(dst.rgba==frames[0].rgba);
    for(invalidImage=1;invalidImage<=3;++invalidImage) {
        assert(plugin->mainEntry(kOfxImageEffectActionRender,&effect,args.id(),out.id())==kOfxStatFailed);
        assert(received==released);
    }
    invalidImage=0;
    changeDuringFetch=plugin;
    call(kOfxImageEffectActionRender);
    assert(!changeDuringFetch && received==released);
    Props overlay;
    overlay.ptr[kOfxPropEffectInstance]=&effect;
    auto click=(OfxPluginEntryPoint*)effect.ptr.at(kOfxImageEffectPluginPropOverlayInteractV1);
    auto live=(OfxPluginEntryPoint*)effect.ptr.at(kOfxImageEffectPluginPropOverlayInteractV2);
    args.ptr[kOfxInteractPropDrawContext]=&overlay;
    assert(live(kOfxActionCreateInstance,&overlay,nullptr,nullptr)==0);
    assert(slaves.at(0)=="selectionRevision" && slaves.at(1)=="points");
    args.time=10;
    int clickCount=0;
    auto point=[&](int tool,int x,int y) {
        set("pick",tool);
        args.penX=x;args.penY=y;
        auto callback=clickCount++%2==0?live:click;
        dirty=false;
        assert(callback(kOfxInteractActionPenDown,&overlay,args.id(),out.id())==0);
        assert(dirty && redraws==0);
        auto saved=controls["points"].strings[kOfxParamPropDefault];
        assert(callback(kOfxInteractActionPenUp,&overlay,args.id(),out.id())==0);
        assert(redraws==0 && saved==controls["points"].strings[kOfxParamPropDefault]);
    };
    auto button=[&](const char* id) {
        args.strings[kOfxPropName]=id;
        args.strings[kOfxPropChangeReason]=kOfxChangeUserEdited;
        call(kOfxActionInstanceChanged);
    };
    auto& data=controls.at("points").strings[kOfxParamPropDefault];
    assert(effect.strings[kOfxPropLabel]=="Magic Larp");
    assert(controls.at("cleanup").numbers[kOfxParamPropDefault]==1);
    assert(controls.at("removeSelected").strings[kOfxPropLabel]=="Remove selected");
    assert(controls.at("removeSelected").strings.count(kOfxParamPropParent)==0);
    button("compareOriginal");
    button("removeSelected");
    assert(!controls["invert"].numbers[kOfxParamPropDefault] && data.empty());
    assert(controls["view"].numbers[kOfxParamPropDefault]==3);
    assert(pickChoices.size()==3 && pickChoices.at(0)=="Add dot" &&
           pickChoices.at(1)=="Remove dot" && pickChoices.at(2)=="Delete dot");
    assert(controls.at("accuracy").strings[kOfxParamPropParent]=="tracking");
    assert(controls.at("accuracy").numbers[kOfxParamPropDefault]==5);
    assert(controls.at("accuracy").numbers[kOfxParamPropMin]==1);
    assert(controls.at("accuracy").numbers[kOfxParamPropMax]==10);
    assert(controls.at("whole").strings[kOfxParamPropChoiceOption]=="Clothing / object part");
    assert(controls.at("whole").numbers[kOfxParamPropDefault]==0);
    assert(controls.at("tinyHoles").numbers[kOfxParamPropDefault]==1);
    assert(controls.at("tinyHoles").strings[kOfxParamPropParent]=="edges");
    assert(controls.at("holes").numbers[kOfxParamPropDefault]==0);
    {
        ml::Bytes a(64*64,255);
        a[64*4+4]=0; a[64*5+5]=134;
        a[64*4+15]=0; // explicit removal
        for(int i=0;i<6;++i)a[64*12+12+i]=0; // slit
        for(int i=0;i<5;++i)a[64*i+i+25]=0; // diagonal to border
        for(int y=30;y<45;++y)for(int x=18;x<34;++x)a[y*64+x]=0;
        for(int y=50;y<53;++y)for(int x=50;x<54;++x)a[y*64+x]=0;
        a[64*60+60]=180;
        auto want=a;
        want[64*4+4]=want[64*5+5]=255;
        for(int y=50;y<53;++y)for(int x=50;x<54;++x)want[y*64+x]=255;
        assert(ml::fillTinyHoles(a,64,64,{64*4+15}) && a==want);
        assert(!ml::fillTinyHoles(a,64,64,{64*4+15}) && a==want);
        std::cout<<"Tiny holes, protected dots, gaps and border checks passed"<<std::endl;
    }
    assert(controls.at("autoEdge").numbers[kOfxParamPropDefault]==1);
    assert(controls.at("autoEdge").strings[kOfxParamPropParent]=="edges");
    assert(controls.at("antiAlias").numbers[kOfxParamPropDefault]==70);
    assert(controls.at("antiAlias").strings[kOfxParamPropParent]=="edges");
    // Fractional coverage on a diagonal, with intact interiors and thin lines.
    ml::Bytes diagonal(81);
    for(int y=0;y<9;y++)for(int x=0;x<=y;x++)diagonal[y*9+x]=255;
    ml::antialias(diagonal,9,9,100);
    assert(diagonal[40]>128 && diagonal[40]<255 && diagonal[41]>0 && diagonal[41]<128);
    assert(diagonal[36]==255 && diagonal[44]==0);
    ml::Bytes thinLine={0,255,0};
    ml::antialias(thinLine,3,1,100);
    assert(thinLine[1]>=190 && thinLine[0]<64);
    set("quality",0);
    viewerHandle=&overlay;
    duringEdit=live;
    point(0,125,165);
    assert(controls["view"].numbers[kOfxParamPropDefault]==2);
    assert(!duringEdit);
    assert(controls["ref"].numbers[kOfxParamPropDefault]==10);
    assert(controls["active"].numbers[kOfxParamPropDefault]==1);
    assert(data=="+260417388889");
    assert(controls.at("ref").numbers[kOfxParamPropSecret]==1);
    auto& caption=controls.at("setReference").strings[kOfxPropLabel];
    assert(caption=="Set Reference Frame   10");
    args.time=14;
    button("setReference");
    assert(caption=="Set Reference Frame   14" && data=="+260417388889");
    args.time=10;
    assert(caption=="Set Reference Frame   14");
    button("setReference");
    assert(caption=="Set Reference Frame   10");
    // The point must already be visible before SAM or a UI toggle.
    assert(live(kOfxInteractActionDraw,&overlay,args.id(),nullptr)==0);
    assert(polygons==5 && std::abs(center.x-125)<.01 && std::abs(center.y-165)<.01);
    assert(click(kOfxInteractActionDraw,&overlay,args.id(),nullptr)==0);
    checkGL(click,overlay);
    // Abort repeatedly while the worker is requesting the reference frame.
    // The next complete render must still deliver the correct mask.
    for(int i=0;i<20;++i) {
        cancelAfter=2;
        call(kOfxImageEffectActionRender);
        assert(cancelAfter==-1 && received==released);
    }
    call(kOfxImageEffectActionRender);
    assert(live(kOfxInteractActionDraw,&overlay,args.id(),nullptr)==0 && polygons==5);
    auto row=dst.rgba.data()+4*W*165;
    assert(row[4*145+2]>.5f && row[4*145+3]==1);
    bool contour=false;
    int edgeX=0;
    for(int x=150;x<190;++x) if(row[4*x]>.98f && row[4*x+1]<.05f && row[4*x+2]<.05f){contour=true;edgeX=x;}
    assert(contour);
    set("previewColor",8);set("outlineColor",8);
    call(kOfxImageEffectActionRender);
    assert(row[4*145+1]>.5f && row[4*145+2]>.5f);
    assert(row[4*edgeX+1]>.98f && row[4*edgeX+2]>.98f);
    set("view",4);set("outlineColor",9);
    call(kOfxImageEffectActionRender);
    assert(row[4*edgeX]<.01f && row[4*edgeX+1]<.01f && row[4*edgeX+2]<.01f);
    set("opacity",5);set("dots",0);
    button("resetPreview");
    assert(controls.at("previewColor").numbers[kOfxParamPropDefault]==0);
    assert(controls.at("outlineColor").numbers[kOfxParamPropDefault]==0);
    assert(controls.at("opacity").numbers[kOfxParamPropDefault]==55);
    assert(controls.at("dots").numbers[kOfxParamPropDefault]==1);
    assert(controls.at("view").numbers[kOfxParamPropDefault]==4);
    for(int v:{0,1,2,4,5,6,7,8,9}){
        set("view",v);
        button("compareOriginal");
        assert(controls.at("view").numbers[kOfxParamPropDefault]==3);
        button("compareOriginal");
        assert(controls.at("view").numbers[kOfxParamPropDefault]==v);
    }
    set("view",2);
    call(kOfxImageEffectActionRender);
    for(auto name:{"trackEnd","trackBoth","trackBack","trackStop","trackRequest"})
        assert(!controls.count(name));
    assert(controls.at("follow").numbers[kOfxParamPropDefault]==1);
    assert(dst.rgba[4*((B-1-105)*W+125)+1]>.95f);
    assert(row[4*370+2]>.59f && row[4*370+2]<.61f && row[4*370+3]==1);
    set("view",0);
    call(kOfxImageEffectActionRender);
    auto priorAlpha=dst.rgba;
    set("autoEdge",0);call(kOfxImageEffectActionRender);
    ml::Bytes baseMask(W*B);
    for(int i=0;i<W*B;i++){
        assert(priorAlpha[4*i+3]==dst.rgba[4*i+3]);
        baseMask[(B-1-i/W)*W+i%W]=(unsigned char)std::round(dst.rgba[4*i+3]*255);
    }
    auto& original=frames[10].rgba;
    int changedRGB=0;
    for(int i=0;i<W*B;i++){
        float check[4];
        std::copy_n(&dst.rgba[4*i],4,check);
        ml::cleanSpill(check,&original[4*i],16*W,baseMask.data(),W,B,i%W,B-1-i/W,0);
        if(std::abs(check[0]-dst.rgba[4*i])>.0001f)++changedRGB;
        for(int c=0;c<4;c++)assert(std::abs(check[c]-priorAlpha[4*i+c])<.0001f);
    }
    assert(changedRGB>0);
    std::cout<<"Cutout edge pixels corrected "<<changedRGB<<", alpha unchanged"<<std::endl;
    set("autoEdge",1);set("view",5);call(kOfxImageEffectActionRender);
    for(int i=0;i<W*B;i++){
        float bg=(((i%W)/14+(B-1-i/W)/14)&1)?.55f:.27f;
        for(int c=0;c<3;c++)assert(std::abs(dst.rgba[4*i+c]-priorAlpha[4*i+c]-(1-priorAlpha[4*i+3])*bg)<.0001f);
    }
    set("view",0);
    set("antiAlias",0);call(kOfxImageEffectActionRender);
    ml::Bytes expected(W*B);
    for(int i=0;i<W*B;i++)expected[i]=(unsigned char)std::round(dst.rgba[i*4+3]*255);
    ml::antialias(expected,W,B,70);
    for(int i=0;i<W*B;i++)assert(std::abs(priorAlpha[4*i+3]*255-expected[i])<.01);
    set("antiAlias",70);set("view",9);set("darken",100);
    call(kOfxImageEffectActionRender);
    assert(row[4*125]<.01f && row[4*125+3]==1.f && row[4*370+1]>.79f);
    set("darken",90);call(kOfxImageEffectActionRender);
    assert(row[4*125]>.02f && row[4*125]<.1f && std::abs(row[4*125]-row[4*125+2])<.001f);
    set("darken",0);call(kOfxImageEffectActionRender);
    assert(dst.rgba==frames[10].rgba);
    set("view",0);call(kOfxImageEffectActionRender);
    assert(dst.rgba==priorAlpha);
    std::cout<<"Anti-aliasing parity, one-pixel lines and darken selection passed"<<std::endl;
    if(ml::setting("CHECK_REOPEN",0,0,1)){
        call(kOfxActionDestroyInstance);call(kOfxActionCreateInstance);
    }
    point(0,370,165);set("view",0);
    call(kOfxImageEffectActionRender);
    for(size_t i=3;i<priorAlpha.size();i+=4)assert(dst.rgba[i]>=priorAlpha[i]);
    assert(row[4*370+3]>.5f);
    auto beforeRemove=dst.rgba;
    point(1,370,165);set("view",0);
    call(kOfxImageEffectActionRender);
    for(size_t i=3;i<beforeRemove.size();i+=4)assert(dst.rgba[i]<=beforeRemove[i]);
    assert(row[4*370+3]<.1f && row[4*125+3]>.9f);
    button("undoDot");
    button("undoDot");set("view",0);
    point(0,104,169);
    point(1,370,165);
    point(1,395,162);
    polygons=0;
    assert(live(kOfxInteractActionDraw,&overlay,args.id(),nullptr)==0);
    assert(polygons==18 && std::abs(center.x-395)<.01 && std::abs(center.y-162)<.01);
    assert(data.size()==52 && data[13]=='+' && data[26]=='-' && data[39]=='-');
    assert(controls["view"].numbers[kOfxParamPropDefault]==2);
    call(kOfxImageEffectActionRender);
    // OFX has a bottom-left origin. Top-down prompt row 105 maps to row 164.
    auto dots=dst.rgba.data()+4*W*(B-1-105);
    assert(dots[4*125+1]>.95f && dots[4*370+1]>.95f);
    assert(dots[4*128+1]>.55f && dots[4*373]>.85f);
    set("dots",0);
    call(kOfxImageEffectActionRender);
    assert(dots[4*125+1]<.6f && dots[4*370+1]<.85f);
    set("dots",1);
    auto four=data;
    button("removeSelected");
    button("removeSelected");
    assert(controls["view"].numbers[kOfxParamPropDefault]==0);
    assert(controls["invert"].numbers[kOfxParamPropDefault]==1);
    button("compareOriginal");
    call(kOfxImageEffectActionRender);
    assert(row[4*125+3]>.9f && row[4*370+3]>.9f);
    button("compareOriginal");
    assert(controls.at("invert").numbers[kOfxParamPropDefault]==1);
    assert(data==four);
    call(kOfxImageEffectActionRender);
    assert(row[4*125+3]<.1f && row[4*370+3]>.9f);
    assert(row[4*125]<.1f && row[4*370+1]>.75f);
    set("view",2);
    call(kOfxImageEffectActionRender);
    assert(row[4*145+2]>.5f && row[4*370+3]==1);
    button("keepSelected");
    assert(data==four && controls["invert"].numbers[kOfxParamPropDefault]==0);
    call(kOfxImageEffectActionRender);
    assert(row[4*125+3]>.9f && row[4*370+3]<.1f);
    auto soft=[](){
        int count=0;
        for(size_t i=3;i<dst.rgba.size();i+=4)
            if(dst.rgba[i]>.001f && dst.rgba[i]<.999f) ++count;
        return count;
    };
    assert(soft()>0);
    set("cleanup",0);
    call(kOfxImageEffectActionRender);
    assert(soft()>0); // Final edge coverage is independent of AI cleanup.
    set("antiAlias",0);
    call(kOfxImageEffectActionRender);
    assert(soft()==0);
    set("antiAlias",70);
    assert(controls.at("tolerance").numbers[kOfxParamPropDefault]==50);
    auto area=[&](int tolerance) {
        set("tolerance",tolerance);
        call(kOfxImageEffectActionRender);
        int pixels=0;
        for(size_t i=3;i<dst.rgba.size();i+=4) pixels+=dst.rgba[i]>.5f;
        return pixels;
    };
    int normal=area(50), narrow=area(0), wide=area(100);
    std::cout<<"Tolerance areas "<<narrow<<" "<<normal<<" "<<wide<<std::endl;
    assert(narrow<normal && normal<wide && area(50)==normal);
    set("cleanup",2);
    call(kOfxImageEffectActionRender);
    assert(soft()>0);
    set("cleanup",1);
    set("view",0);set("dots",0);set("pick",2);button("pick");
    assert(controls["view"].numbers[kOfxParamPropDefault]==2);
    assert(controls["dots"].numbers[kOfxParamPropDefault]==1);
    point(2,104,169);
    assert(data==four.substr(0,13)+four.substr(26));
    button("undoDot");
    assert(data==four.substr(0,13)+four.substr(26,13));
    set("pick",0);set("px",28);set("py",40);button("select");
    assert(data.substr(26)=="+280000400000");
    for(int i=0;i<512;++i) point(i%2,125+i%11,165);
    assert(data.size()==515*13);
    button("removeSelected");
    button("clearDots");
    polygons=0;
    assert(live(kOfxInteractActionDraw,&overlay,args.id(),nullptr)==0 && polygons==0);
    assert(!controls["invert"].numbers[kOfxParamPropDefault]);
    assert(data.empty() && !controls["active"].numbers[kOfxParamPropDefault]);
    call(kOfxImageEffectActionRender);
    assert(dst.rgba==frames[10].rgba);
    // An edit at the same time must invalidate the prior object's prediction.
    point(0,370,165);
    point(1,125,165);
    set("view",0);
    call(kOfxImageEffectActionRender);
    assert(row[4*370+3]>.9f && row[4*125+3]<.1f);
    button("undoDot");
    button("undoDot");
    assert(data.empty() && !controls["active"].numbers[kOfxParamPropDefault]);
    // Legacy migration, then restore a saved list into a fresh effect instance.
    set("active",1);set("x",26);set("y",39);set("exclude",1);set("nx",77);set("ny",39);
    point(0,145,165);
    assert(data.substr(0,26)=="+260000390000-770000390000");
    data=four;
    call(kOfxActionDestroyInstance);
    call(kOfxActionDestroyInstance);
    assert(live(kOfxInteractActionDraw,&overlay,args.id(),nullptr)==kOfxStatReplyDefault);
    assert(click(kOfxInteractActionPenDown,&overlay,args.id(),nullptr)==kOfxStatReplyDefault);
    for(int i=0;i<100;++i){
        call(kOfxActionCreateInstance);
        call(kOfxActionPurgeCaches);
        call(kOfxActionDestroyInstance);
    }
    call(kOfxActionCreateInstance);
    set("view",0);
    for(int i:{10,11,14,8,10,59}) {
        args.time=i;
        call(kOfxImageEffectActionGetFramesNeeded);
        assert(requestSpan==(i==10?1:2));
        int before=received;
        call(kOfxImageEffectActionRender);
        assert(received-before<=3 && received==released);
        row=dst.rgba.data()+4*W*165;
        std::cout<<"frame "<<i<<" alpha "<<row[4*(105+2*i)+3]<<" / "<<row[4*370+3]<<std::endl;
        assert(row[4*(105+2*i)+3]>.9f && row[4*370+3]<.1f);
    }
    set("feather",8);
    call(kOfxImageEffectActionRender);
    button("diagnostics");
    assert(controls.at("diagnostics").strings[kOfxPropLabel].find("RAM")!=std::string::npos);
    assert(row[4*223+3]>.95f && row[4*268+3]>.15f && row[4*268+3]<.85f && row[4*370+3]<.01f);
    set("feather",0);
    // An upstream change at the same time must invalidate a resident matte.
    swapSubject=true;
    call(kOfxImageEffectActionRender);
    assert(received==released);
    swapSubject=false;
    call(kOfxImageEffectActionRender);
    assert(row[4*(105+2*59)+3]>.9f);
    button("removeSelected");
    call(kOfxImageEffectActionRender);
    assert(row[4*(105+2*59)+3]<.1f && row[4*370+3]>.9f);
    set("view",1);
    call(kOfxImageEffectActionRender);
    assert(dst.rgba[4*(165*W+370)]>.9f);
    set("invert",0);set("view",0);
    args.time=23;
    call(kOfxImageEffectActionRender);
    auto savedBase=data;
    point(1,370,165);
    auto& keys=controls.at("corrections").strings[kOfxParamPropDefault];
    assert(data==savedBase && keys.find("23 ")==0 && keys.find("-770833")!=std::string::npos);
    set("view",0);
    call(kOfxImageEffectActionRender);
    assert(row[4*151+3]>.9f && row[4*370+3]<.1f);
    set("blendKeys",6);args.time=17;
    call(kOfxImageEffectActionGetFramesNeeded);assert(requestSpan==3);
    call(kOfxImageEffectActionRender);assert(row[4*139+3]>.8f);
    args.time=23;button("removeKey");assert(keys.empty()&&data==savedBase);
    set("object",1);point(0,370,165);
    assert(data==savedBase && controls.at("ref1").numbers[kOfxParamPropDefault]==23);
    set("view",0);
    call(kOfxImageEffectActionRender);
    assert(row[4*151+3]>.9f && row[4*370+3]>.9f);
    set("operation1",2);call(kOfxImageEffectActionRender);
    assert(row[4*151+3]<.1f && row[4*370+3]<.1f);
    set("operation1",0);set("visible1",0);set("object",0);
    // Previously saved strokes still render and can be undone.
    controls.at("ink").strings[kOfxParamPropDefault]="23 0 3 32 65 100 +579167388889+625000388889;";
    set("view",0);call(kOfxImageEffectActionRender);
    assert(row[4*290+3]>.9f);
    button("undoStroke");set("view",0);call(kOfxImageEffectActionRender);
    assert(row[4*290+3]<.1f);
    set("refine",1);set("hair",1);set("black",5);set("white",10);set("specks",8);
    set("sensitivity",60);set("minConfidence",85);
    for(int mode:{2,4,5,6,7,8}){
        set("view",mode);call(kOfxImageEffectActionRender);
        assert(std::isfinite(row[4*151]) && row[4*151+3]>.9f);
    }
    set("decontam",50);set("view",0);call(kOfxImageEffectActionRender);
    assert(row[4*151+3]>.9f);
    set("visible1",1);set("object",1);button("clearDots");set("object",0);button("clearDots");
    set("object",2);set("refine",0);set("hair",0);point(0,370,165);set("view",0);
    call(kOfxImageEffectActionRender);
    assert(row[4*370+3]>.9f && row[4*151+3]<.1f && controls["baseEmpty"].numbers[kOfxParamPropDefault]);
    std::cout<<"Frame corrections, object isolation, manual paint and preview checks passed"<<std::endl;
    call(kOfxActionDestroyInstance);
    assert(redraws==0 && received==released);
    std::cout<<clickCount<<" edits, 20 cancellations, 100 node cycles, no forced redraws or leaked images"<<std::endl;
    call(kOfxActionUnload);
    std::cout<<"Magic Larp OpenFX host test passed"<<std::endl;
}

