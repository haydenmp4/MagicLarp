// Magic Larp 3.14. Resolve owns clip decoding, timeline, project and final render.
#include "Bridge.h"
#include "Pinholes.h"
#include <map>
#include <set>
#include <sstream>

#include <ofxImageEffect.h>
#include <ofxInteract.h>
#include <ofxDrawSuite.h>
#include <GL/gl.h>
#include <ofxMessage.h>
#include <cstring>
#include <memory>
#include <atomic>
#include <unordered_map>
using Props=OfxPropertySetHandle;
using Effect=OfxImageEffectHandle;
using Param=OfxParamHandle;
using Clip=OfxImageClipHandle;

static OfxHost* host;
static OfxPropertySuiteV1* prop;
static OfxParameterSuiteV1* params;
static OfxImageEffectSuiteV1* fx;
static OfxInteractSuiteV1* interact;
static OfxDrawSuiteV1* drawSuite;
static OfxMessageSuiteV2* messages;
static bool temporal;

static void check(OfxStatus s) {
    if(s!=kOfxStatOK) throw std::runtime_error("Magic Larp could not access a required host property or frame.");
}
static Props properties(Effect e) {
    Props p=nullptr;
    check(fx->getPropertySet(e,&p));
    return p;
}
static double number(Props p,const char* key,int index=0) {
    double value=0;
    check(prop->propGetDouble(p,key,index,&value));
    if(!std::isfinite(value) || (std::strcmp(key,kOfxPropTime)==0 && std::abs(value)>1.e9))
        throw std::runtime_error("Invalid viewer coordinates or frame time");
    return value;
}
static void* pointer(Props p,const char* key) {
    void* result=nullptr;
    check(prop->propGetPointer(p,key,0,&result));
    return result;
}
static bool equal(const char* a,const char* b) { return a && std::strcmp(a,b)==0; }

static OfxParamSetHandle paramSet(Effect e) {
    OfxParamSetHandle set=nullptr;
    check(fx->getParamSet(e,&set));
    return set;
}
static Param parameter(Effect e,const char* name) {
    Param p=nullptr;
    check(params->paramGetHandle(paramSet(e),name,&p,nullptr));
    return p;
}
static int value(Effect e,const char* name) {
    int v=0;
    check(params->paramGetValue(parameter(e,name),&v));
    return v;
}
static int atTime(Effect e,const char* name,double t) {
    int v=0;
    check(params->paramGetValueAtTime(parameter(e,name),t,&v));
    return v;
}
static void set(Effect e,const char* name,int v) {
    check(params->paramSetValue(parameter(e,name),v));
}
static Clip clip(Effect e,const char* name) {
    Clip result=nullptr;
    check(fx->clipGetHandle(e,name,&result,nullptr));
    return result;
}
#include "Disk.h"
#include "Cuda.h"
#include "MatteCache.h"
#include "Playback.h"
static std::atomic<unsigned> sessionCounter{0};
static std::weak_ptr<Bridge> worker;
static int newSession(){return int(++sessionCounter%100000000)+1;}
static constexpr int slots=4;
static std::string key(const char* field,int i){return i?std::string(field)+std::to_string(i):field;}
static int get(Effect e,const char* field,int i){return value(e,key(field,i).c_str());}
static int selected(Effect e){return std::clamp(value(e,"object"),0,slots-1);}
struct Layer {
    ml::Packed lastMask;
    int lastFrame=0,lastAnchor=0,lastW=0,lastH=0,lastModel=0;
    std::string lastDots,lastSettings;
    int session=newSession();
    std::string refIdentity,refConfig,sourceKey;
    ml::Bytes referenceProxy;
    MatteCache mattes;
    void clear(){
        session=newSession();mattes.clear();refConfig.clear();referenceProxy.clear();lastMask.reset();
    }
};
struct Instance {
    ml::Playback playback;
    std::shared_ptr<Bridge> bridge;
    Layer layers[slots],alternate[slots];
    struct Snapshot {
        ml::Packed blob;
        int time=0,w=0,h=0,model=0;
        std::string dots,options;
    };
    Snapshot displayed[slots],edit[slots];
    std::mutex feedback;
    std::map<int,int> ratings[slots];
    int seedTime[slots]{};
    std::string seeds[slots];
    ml::Gpu device;
    std::mutex lock;
    Handle exportJob;
    std::atomic<int> sourceFrame{-1},lastCuda{0},lastHit{0};
    std::atomic<int> previewRevision{-1};
    std::atomic<bool> seenInput{false};
    std::atomic<bool> retired{false}, sourceChanged{false}, editing{false};
};
// Callbacks can overlap a node removal. Retire the handle immediately and
// let in-flight callbacks release the worker when they leave. Never call
// back into the host while holding the registry mutex.
static std::mutex registryLock;
static std::unordered_map<Effect,std::shared_ptr<Instance>> instances;
static std::shared_ptr<Instance> lookup(Effect e) {
    std::lock_guard<std::mutex> guard(registryLock);
    auto it=instances.find(e);
    return it==instances.end()?nullptr:it->second;
}
static std::shared_ptr<Instance> instance(Effect e) {
    auto data=lookup(e);
    if(!data || data->retired) throw std::runtime_error("Magic Larp node no longer available");
    return data;
}
static void retire(Effect e) {
    std::shared_ptr<Instance> data;
    {
        std::lock_guard<std::mutex> guard(registryLock);
        auto it=instances.find(e);
        if(it==instances.end()) return;
        data=std::move(it->second);
        data->retired=true;
        instances.erase(it);
    }
}
static void showReference(Effect e) {
    Param button=nullptr;
    Props p=nullptr;
    if(params->paramGetHandle(paramSet(e),"setReference",&button,&p)!=kOfxStatOK || !p) return;
    auto label="Set Reference Frame   "+std::to_string(get(e,"ref",selected(e)));
    prop->propSetString(p,kOfxPropLabel,0,label.c_str());
}
// Preserve OFX choice indices, including Ultra Fast at index 3.
static int engineCode(int q,int model){
    q=std::clamp(q,0,5);
    const int resolution[]={512,768,1024,384,1024,1024};
    const int automatic[]={2,2,2,1,4,4};
    const int detail[]={0,1,1,0,2,3};
    if(model==5)return resolution[q]; // exact 2.4 wire protocol
    int net=model>=1&&model<=4?model:automatic[q];
    return resolution[q]+2048*(net+8*detail[q]);
}
// Read host controls only during a host callback. Background work receives
// a model number, never the effect, its images or a parameter handle.
static void prepareEditor(Effect e,const std::shared_ptr<Instance>& data,int delay=1) noexcept {
    try {
        if(data && !data->retired && ml::setting("MAGICLARP_PREWARM",1,0,1) && !value(e,"active"))
            data->bridge->schedule(engineCode(value(e,"quality"),value(e,"aiModel")),delay);
    } catch(...) { /* Optional. A render can still start the worker. */ }
}
#include "Points.h"
// Snapshot identity excludes only display/finishing controls that can be applied
// to the same combined matte. A frozen plate deliberately follows timeline time.
static std::string playbackKey(Effect e){
    std::string s;
    auto add=[&](int v){s.append(reinterpret_cast<const char*>(&v),sizeof(v));};
    if(value(e,"tinyHoles"))add(3130);
    if(value(e,"aiModel")!=5){add(3120);add(value(e,"aiModel"));}
    int accuracy=value(e,"accuracy");
    if(accuracy!=5){add(320);add(accuracy);}
    for(auto id:{"quality","grow","cleanup","tolerance","chatter","identity","recovery","adaptive","whole",
        "refine","radius","detail","sharp","hair","reject","edgeTol","blurRecover","specks","holes",
        "black","white","sensitivity","minConfidence","thin","solo","blendKeys","baseEmpty"})add(value(e,id));
    if(temporal)add(value(e,"follow"));
    if(value(e,"solo"))add(selected(e));
    for(int i=0;i<slots;i++){
        for(auto id:{"visible","negative","operation","cleanMode","bias"})add(get(e,id,i));
        if(temporal)add(get(e,"ref",i));
        s+=packPoints(selection(e,0,false,i));s+='|';
        s+=textParam(e,key("corrections",i));s+='|';
        s+=textParam(e,key("ink",i));s+='|';
    }
    return ml::hash(s);
}
static void freezeLabel(Effect e,size_t count){
    Props p=nullptr;Param h=nullptr;
    auto title=count?"Frozen frames    "+std::to_string(count):"Freeze playback";
    if(params->paramGetHandle(paramSet(e),"freezePlayback",&h,&p)==0 && p)
        prop->propSetString(p,kOfxPropLabel,0,title.c_str());
}
static void restoreFreezeLabel(Effect e){
    auto token=textParam(e,"freezeId");
    if(!token.empty())freezeLabel(e,ml::pages().count(token,playbackKey(e)));
}
static ml::ReadyFrame frozenFrame(Effect e,double t,const std::string& token){
    if(token.empty() || t!=std::round(t))return {};
    return ml::pages().get(token,playbackKey(e),int(t));
}
#include "Export.h"
struct Image {
    Props image=nullptr;
    int bounds[4]{},stride=0;
    char* base=nullptr;
    Image(Clip c,double time) {
        check(fx->clipGetImage(c,time,nullptr,&image));
        if(!image) throw std::runtime_error("Frame unavailable");
        try {
            check(prop->propGetIntN(image,kOfxImagePropBounds,4,bounds));
            check(prop->propGetInt(image,kOfxImagePropRowBytes,0,&stride));
            char *depth=nullptr,*components=nullptr;
            check(prop->propGetString(image,kOfxImageEffectPropPixelDepth,0,&depth));
            check(prop->propGetString(image,kOfxImageEffectPropComponents,0,&components));
            base=static_cast<char*>(pointer(image,kOfxImagePropData));
            auto w=int64_t(bounds[2])-bounds[0],h=int64_t(bounds[3])-bounds[1];
            if(!base || !equal(depth,kOfxBitDepthFloat) || !equal(components,kOfxImageComponentRGBA)
                || w<=0 || h<=0 || w>8192 || h>8192 || std::abs(int64_t(stride))<16*w
                || stride%4 || reinterpret_cast<uintptr_t>(base)%alignof(float))
                throw std::runtime_error("Magic Larp expects an RGBA float frame up to 8192 pixels per side.");
        } catch(...) { fx->clipReleaseImage(image); throw; }
    }
    ~Image(){ fx->clipReleaseImage(image); }
    int width() const {return bounds[2]-bounds[0];}
    int height() const {return bounds[3]-bounds[1];}
    float* pixel(int x,int y) const {
        if(x<bounds[0] || x>=bounds[2] || y<bounds[1] || y>=bounds[3]) return nullptr;
        return reinterpret_cast<float*>(base+ptrdiff_t(y-bounds[1])*stride)+4*(x-bounds[0]);
    }
    ml::Area area()const{return {bounds[0],bounds[1],width(),height(),stride};}
    std::vector<unsigned char> rgb(int w,int h,int factor) const {
        if(width()!=w || height()!=h) throw std::runtime_error("Magic Larp source changed dimensions");
        std::vector<unsigned char> result(size_t(w/factor)*(h/factor)*3);
        if(factor>1) {
            // Sample a 2x2 footprint at each proxy pixel centre.
            auto out=result.data();
            int pw=w/factor, ph=h/factor;
            for(int y=0;y<ph;++y) {
                int sy=bounds[3]-int((y+.5)*h/ph);
                const float* a=pixel(bounds[0],sy);
                const float* b=pixel(bounds[0],sy-1);
                for(int x=0;x<pw;++x) {
                    int at=4*(int((x+.5)*w/pw)-1);
                    for(int c=at;c<at+3;++c) {
                        float avg=(a[c]+a[c+4]+b[c]+b[c+4])*.25f;
                        *out++=static_cast<unsigned char>(std::min(1.f,std::max(0.f,avg))*255.f+.5f);
                    }
                }
            }
            return result;
        }
        auto dst=result.data();
        for(int rowIndex=0;rowIndex<h;++rowIndex) {
            int y=bounds[3]-1-rowIndex;
            const float* row=pixel(bounds[0],y);
            for(int i=0;i<w;++i,row+=4)
                for(int c=0;c<3;++c)
                    *dst++=static_cast<unsigned char>(std::clamp(std::max(0.f,row[c]),0.f,1.f)*255.f+.5f);
        }
        return result;
    }
};

static void describeContext(Effect e) {
    for(auto name:{"Source","Output"}) {
        Props p=nullptr;
        check(fx->clipDefine(e,name,&p));
        prop->propSetString(p,kOfxImageEffectPropSupportedComponents,0,kOfxImageComponentRGBA);
        prop->propSetInt(p,kOfxImageEffectPropSupportsTiles,0,0);
        if(equal(name,"Source") && temporal) prop->propSetInt(p,kOfxImageEffectPropTemporalClipAccess,0,1);
    }
    auto define=[&](const char* id,const char* label,const char* type){
        Props p=nullptr;
        check(params->paramDefine(paramSet(e),type,id,&p));
        prop->propSetString(p,kOfxPropLabel,0,label);
        prop->propSetInt(p,kOfxParamPropAnimates,0,0);
        return p;
    };
    auto integer=[&](const char* id,const char* label,int def,int low,int high) {
        auto p=define(id,label,kOfxParamTypeInteger);
        prop->propSetInt(p,kOfxParamPropDefault,0,def);
        for(auto k:{kOfxParamPropMin,kOfxParamPropDisplayMin}) prop->propSetInt(p,k,0,low);
        for(auto k:{kOfxParamPropMax,kOfxParamPropDisplayMax}) prop->propSetInt(p,k,0,high);
        return p;
    };
    auto choice=[&](const char* id,const char* label,std::initializer_list<const char*> items,int def) {
        auto p=define(id,label,kOfxParamTypeChoice);
        int i=0;
        for(auto option:items) prop->propSetString(p,kOfxParamPropChoiceOption,i++,option);
        prop->propSetInt(p,kOfxParamPropDefault,0,def);
        return p;
    };
    auto hide=[&](Props p){prop->propSetInt(p,kOfxParamPropSecret,0,1);};
    auto group=[&](const char* id,const char* label) {
        auto p=define(id,label,kOfxParamTypeGroup);
        prop->propSetInt(p,kOfxParamPropGroupOpen,0,0);
    };
    auto child=[&](Props p,const char* parent){prop->propSetString(p,kOfxParamPropParent,0,parent);};
    auto tool=choice("pick","Selection tool",{"Add dot","Remove dot","Delete dot"},0);
    prop->propSetString(tool,kOfxParamPropHint,0,
        "Enable Open FX Overlay. Add dot includes missed areas. Remove dot cuts out the highlighted area you click. Delete dot erases an existing point.");
    auto subject=choice("whole","Subject type",{"Automatic","Whole subject","Person","Animal","Vehicle","Face","Clothing / object part"},0);
    prop->propSetString(subject,kOfxParamPropHint,0,
        "Choose Clothing / object part before the first dot to target a shirt or one part of an object. Click inside the fabric away from seams and logos.");
    auto view=choice("view","View",{"Cutout","Matte","Mask preview","Original","Outline","Checkerboard","Confidence","Edge detail","Difference","Darken selected"},3);
    prop->propSetString(view,kOfxParamPropHint,0,
        "Mask preview shows the selection. Check fine gaps in Matte. Use Darken selected to shade just the marked area, or Cutout for transparency.");
    auto darken=integer("darken","Darken amount (%)",90,0,100);
    prop->propSetString(darken,kOfxParamPropHint,0,
        "In View > Darken selected, use 80-95 to retain folds and shading or 100 for black. Other views are unchanged.");
    auto compare=define("compareOriginal","Compare original",kOfxParamTypePushButton);
    prop->propSetString(compare,kOfxParamPropHint,0,
        "Click once to see the source, then again to restore your view. Render in Darken selected for a color change or Cutout for transparency.");
    hide(integer("compareView","Last comparison view",2,0,9));
    auto remove=define("removeSelected","Remove selected",kOfxParamTypePushButton);
    prop->propSetString(remove,kOfxParamPropHint,0,
        "Make the selection transparent and keep the rest of the clip. Your dots stay editable.");
    auto keep=define("keepSelected","Keep selected",kOfxParamTypePushButton);
    prop->propSetString(keep,kOfxParamPropHint,0,
        "Keep the selection and make the rest of the clip transparent.");
    auto freeze=define("freezePlayback","Freeze playback",kOfxParamTypePushButton);
    prop->propSetString(freeze,kOfxParamPropHint,0,
        "Save tracked masks locally for reuse after reopening. Save the project after freezing. Unfreeze before replacing, retiming or reframing your source.");
    auto thaw=define("thawPlayback","Unfreeze playback",kOfxParamTypePushButton);
    prop->propSetString(thaw,kOfxParamPropHint,0,"Resume live masking before changing the clip, timing or framing.");
    define("undoDot","Undo last point",kOfxParamTypePushButton);
    define("clearDots","Clear points",kOfxParamTypePushButton);
    group("previewStyle","Preview appearance");
    auto fill=choice("previewColor","Preview color",{"Object color","Blue","Orange","Green","Violet","Pink","Red","Yellow","Cyan","White","Black"},0);
    child(fill,"previewStyle");
    prop->propSetString(fill,kOfxParamPropHint,0,"Object color uses each individual overlay color. Choose a single color to override all objects.");
    auto line=choice("outlineColor","Outline color",{"Red","Blue","Orange","Green","Violet","Pink","Yellow","Cyan","White","Black"},0);
    child(line,"previewStyle");
    child(integer("opacity","Overlay opacity (%)",55,0,100),"previewStyle");
    auto dots=define("dots","Show dots",kOfxParamTypeBoolean);
    prop->propSetInt(dots,kOfxParamPropDefault,0,1);
    child(dots,"previewStyle");
    auto resetStyle=define("resetPreview","Reset preview style",kOfxParamTypePushButton);
    child(resetStyle,"previewStyle");
    prop->propSetString(resetStyle,kOfxParamPropHint,0,"Restore object colors, red outline, 55% opacity and visible dots. Your selection and tracking stay intact.");
    if(temporal) {
        auto follow=define("follow","Automatic tracking",kOfxParamTypeBoolean);
        prop->propSetInt(follow,kOfxParamPropDefault,0,1);
        auto ref=integer("ref","Reference frame",0,-10000000,10000000);
        hide(ref);
        auto capture=define("setReference","Set Reference Frame   0",kOfxParamTypePushButton);
        prop->propSetString(capture,kOfxParamPropHint,0,
            "Use the playhead frame as the tracking reference. Existing dots keep their positions.");
    }
    auto qualityPreset=choice("quality","Quality",{"Fast","Balanced","High Quality","Ultra Fast","Ultra Quality","Extreme Quality"},0);
    prop->propSetString(qualityPreset,kOfxParamPropHint,0,"Try Ultra Fast for quick edits or Balanced for everyday tracking. Ultra Quality and Extreme Quality take more time and GPU memory.");
    auto model=choice("aiModel","Advanced AI Model",{"Automatic","SAM 2.1 Tiny","SAM 2.1 Small","SAM 2.1 Base Plus","SAM 2.1 Large","Magic Larp 2.4 (legacy)"},0);
    prop->propSetString(model,kOfxParamPropHint,0,"Magic Larp 3.14. Automatic selects a tested encoder and detail pass. Ultra and Extreme use Large. Legacy restores the previous tracker.");
    auto tolerance=integer("tolerance","Tolerance",50,0,100);
    prop->propSetString(tolerance,kOfxParamPropHint,0,
        "Lower to narrow the selection. Raise to include uncertain areas. 50 is the original mask.");
    auto cleanup=choice("cleanup","Mask cleanup",{"Off","Normal","Strong"},1);
    prop->propSetString(cleanup,kOfxParamPropHint,0,
        "Smooth jagged edges and stripes. Use Refine matte to adjust hole filling.");
    auto invert=define("invert","Invert output",kOfxParamTypeBoolean);
    prop->propSetString(invert,kOfxParamPropHint,0,
        "Reverse the cutout, matte and export. Mask preview always shows what you marked.");
    choice("object","Edit object",{"Object 1","Object 2","Object 3","Object 4"},0);
    auto flag=[&](const char* id,const char* title,int on=0){
        auto p=define(id,title,kOfxParamTypeBoolean);prop->propSetInt(p,kOfxParamPropDefault,0,on);return p;};
    auto dataString=[&](const char* name,const char* label,const char* init){
        auto p=define(name,label,kOfxParamTypeString);
        prop->propSetString(p,kOfxParamPropDefault,0,init);
        prop->propSetInt(p,kOfxParamPropPersistant,0,1);return p;};
    hide(flag("baseEmpty","Primary cleared"));
    auto freezeId=dataString("freezeId","Playback snapshot","");
    hide(freezeId);
    prop->propSetInt(freezeId,kOfxParamPropEvaluateOnChange,0,1);
    flag("solo","Isolate edited object");
    group("tracking","Tracking");
    auto accuracy=integer("accuracy","Accuracy",5,1,10);
    prop->propSetString(accuracy,kOfxParamPropHint,0,"1 favors speed on stable motion. 5 keeps the original preset. 6-10 add increasingly frequent AI checks. 10 checks every eligible frame.");
    child(accuracy,"tracking");
    child(integer("chatter","Reduce chatter",30,0,100),"tracking");
    child(integer("identity","Subject consistency",50,0,100),"tracking");
    auto recovery=flag("recovery","Occlusion recovery",1);
    prop->propSetString(recovery,kOfxParamPropHint,0,"Check for missing arms, hands and other visible parts on consecutive frames. Confirm them against the current image before restoring.");
    child(recovery,"tracking");
    child(flag("adaptive","Adaptive keyframes",1),"tracking");
    child(integer("minConfidence","Tracking confidence (%)",70,40,100),"tracking");
    child(flag("review","Show confidence indicator"),"tracking");
    child(define("previousIssue","Previous weak frame",kOfxParamTypePushButton),"tracking");
    child(define("nextIssue","Next weak frame",kOfxParamTypePushButton),"tracking");
    group("edges","Refine matte");
    auto autoEdge=flag("autoEdge","Auto edge cleanup",1);
    child(autoEdge,"edges");
    prop->propSetString(autoEdge,kOfxParamPropHint,0,
        "Remove background color along cutout edges without shrinking the mask. Works in Cutout and Checkerboard, including frozen playback.");
    auto aa=integer("antiAlias","Edge anti-aliasing (%)",70,0,100);
    child(aa,"edges");
    prop->propSetString(aa,kOfxParamPropHint,0,
        "Smooth stair steps and tighten soft contours at output resolution. Zero preserves the original matte. Applied before Feather without retracking.");
    child(flag("refine","Refine edges"),"edges");
    child(integer("radius","Edge radius",4,1,32),"edges");
    child(integer("detail","Detail recovery",55,0,100),"edges");
    child(integer("defringe","Defringe radius",3,1,16),"edges");
    auto extra=integer("decontam","Extra color cleanup (%)",0,0,100);
    child(extra,"edges");
    prop->propSetString(extra,kOfxParamPropHint,0,
        "Additional color correction for soft edges. Adjust Defringe radius to choose how far inside the subject to sample.");
    child(integer("sharp","Edge sharpness",10,0,100),"edges");
    child(flag("hair","Fine hair guidance"),"edges");
    auto thin=integer("thin","Finger gaps and thin details",65,0,100);
    child(thin,"edges");
    prop->propSetString(thin,kOfxParamPropHint,0,"Use Normal cleanup and zero Grow / shrink for finger and arm gaps. Place a Remove dot inside a closed gap. Set to zero to disable. Ultra Fast needs 81 or higher.");
    child(integer("reject","Background rejection",50,0,100),"edges");
    child(integer("edgeTol","Edge tolerance",50,0,100),"edges");
    child(integer("blurRecover","Motion blur softness",0,0,100),"edges");
    child(integer("specks","Remove speckles (px)",0,0,5000),"edges");
    auto tiny=flag("tinyHoles","Fill tiny holes",1);
    child(tiny,"edges");
    prop->propSetString(tiny,kOfxParamPropHint,0,
        "Fill compact pinholes inside the selection. Larger openings and long gaps stay open. Set Fill holes (px) to zero for automatic cleanup only.");
    child(integer("holes","Fill holes (px)",0,0,5000),"edges");
    child(integer("black","Clean black",0,0,100),"edges");
    child(integer("white","Clean white",0,0,100),"edges");
    child(integer("sensitivity","Color sensitivity",0,0,100),"edges");
    group("correctionGroup","Corrections");
    child(choice("propagate","New correction",{"Both directions","Forward","Backward","This frame"},0),"correctionGroup");
    child(integer("blendKeys","Blend between keys (frames)",0,0,60),"correctionGroup");
    child(define("removeKey","Remove current correction",kOfxParamTypePushButton),"correctionGroup");
    child(define("previousKey","Previous correction",kOfxParamTypePushButton),"correctionGroup");
    child(define("nextKey","Find next correction",kOfxParamTypePushButton),"correctionGroup");
    hide(choice("brushMode","Brush mode",{"AI prompts","Manual paint"},0));
    hide(integer("brushSize","Size (px)",32,1,500));
    hide(integer("hardness","Hardness",65,0,100));
    hide(integer("strength","Strength",100,1,100));
    hide(integer("span","Manual hold (frames)",0,0,1000));
    child(define("undoStroke","Undo last stroke",kOfxParamTypePushButton),"correctionGroup");
    for(int i=0;i<slots;i++){
        auto name=[&](const char* s){return key(s,i);};
        auto parent=name("layer");
        auto title="Object "+std::to_string(i+1);
        group(parent.c_str(),title.c_str());
        child(dataString(name("title").c_str(),"Name",title.c_str()),parent.c_str());
        child(flag(name("visible").c_str(),"Visible",1),parent.c_str());
        child(flag(name("locked").c_str(),"Lock edits"),parent.c_str());
        child(choice(name("operation").c_str(),"Combine",{"Add","Subtract","Intersect","Replace"},0),parent.c_str());
        child(flag(name("negative").c_str(),"Invert object"),parent.c_str());
        child(choice(name("color").c_str(),"Overlay color",{"Blue","Orange","Green","Violet","Pink"},i),parent.c_str());
        child(choice(name("cleanMode").c_str(),"Mask cleanup",{"Use main setting","Off","Normal","Strong"},0),parent.c_str());
        child(integer(name("bias").c_str(),"Tolerance offset",0,-50,50),parent.c_str());
        hide(dataString(name("corrections").c_str(),"Frame points",""));
        hide(dataString(name("ink").c_str(),"Manual strokes",""));
        if(i){
            hide(dataString(name("points").c_str(),"Layer prompts",""));
            hide(integer(name("ref").c_str(),"Layer reference",0,-10000000,10000000));
        }
    }
    child(integer("grow","Grow / shrink",0,-32,32),"edges");
    child(integer("feather","Feather",0,0,32),"edges");
    group("manual","Place by coordinates");
    child(integer("px","X from left (%)",50,0,100),"manual");
    child(integer("py","Y from top (%)",50,0,100),"manual");
    child(define("select","Place point",kOfxParamTypePushButton),"manual");
    group("advanced","Advanced");
    child(define("diagnostics","Check mask status",kOfxParamTypePushButton),"advanced");
    child(flag("noDisk","Bypass disk cache"),"advanced");
    group("delivery","Export original file");
    child(integer("sourceRef","File frame (-1 auto)",-1,-1,10000000),"delivery");
    child(define("exportFile","Export full source file...",kOfxParamTypePushButton),"delivery");
    auto points=define("points","Point data",kOfxParamTypeString);
    prop->propSetString(points,kOfxParamPropDefault,0,"");
    prop->propSetInt(points,kOfxParamPropPersistant,0,1);
    hide(points);
    auto active=define("active","Apply mask",kOfxParamTypeBoolean);
    // A visible output switch lets Fusion observe the first edit even when
    // the click is at the default coordinates and the reference is frame 0.
    // A numeric change is observable even if a host omits secret strings
    // from its render cache key. A single edit affects the whole track.
    auto revision=integer("selectionRevision","Selection revision",0,0,INT_MAX);
    hide(revision);
    for(auto p:{points,active,revision}) {
        prop->propSetInt(p,kOfxParamPropEvaluateOnChange,0,1);
        prop->propSetString(p,kOfxParamPropCacheInvalidation,0,kOfxParamInvalidateAll);
    }
    hide(integer("x","Subject X",50,0,100));
    hide(integer("y","Subject Y",50,0,100));
    hide(define("exclude","Use exclusion",kOfxParamTypeBoolean));
    hide(integer("nx","Exclude X",75,0,100));
    hide(integer("ny","Exclude Y",50,0,100));
}

#include "Viewer.h"
#include "Brush.h"
static OfxStatus viewerAction(const char* action,const void* handle,Props in,bool useSuite) {
    try {
        if(equal(action,kOfxActionDestroyInstance))return kOfxStatOK;
        if(equal(action,kOfxActionDescribe))return kOfxStatOK;
        auto viewer=(OfxInteractHandle)handle;
        // Fusion can invalidate its viewer during the parameter edit. Forced
        // redraw after that edit caused a host access violation in 1.4.
        if(equal(action,kOfxInteractActionPenUp))return kOfxStatOK;
        if(equal(action,kOfxInteractActionPenMotion))return kOfxStatReplyDefault;
        if(!viewer || !interact || !interact->interactGetPropertySet) return kOfxStatReplyDefault;
        bool drawing=equal(action,kOfxInteractActionDraw);
        bool creating=equal(action,kOfxActionCreateInstance);
        if(!drawing && !creating && !equal(action,kOfxInteractActionPenDown)) return kOfxStatReplyDefault;
        Props p=nullptr;
        check(interact->interactGetPropertySet(viewer,&p));
        if(!p) return kOfxStatReplyDefault;
        if(creating) {
            int i=0;
            for(auto name:{"selectionRevision","points","active","dots","view","opacity","previewColor","outlineColor","tolerance","cleanup","grow","feather","quality","aiModel","accuracy"})
                prop->propSetString(p,kOfxInteractPropSlaveToParam,i++,name);
            if(temporal) for(auto name:{"follow","ref"})
                prop->propSetString(p,kOfxInteractPropSlaveToParam,i++,name);
            auto owner=static_cast<Effect>(pointer(p,kOfxPropEffectInstance));
            prepareEditor(owner,lookup(owner));
            return kOfxStatOK;
        }
        auto e=static_cast<Effect>(pointer(p,kOfxPropEffectInstance));
        auto data=lookup(e);
        if(!in || !data || data->retired || (!drawing && data->editing)) return kOfxStatReplyDefault;
        double t=number(in,kOfxPropTime);
        int slot=selected(e);
        OfxRectD r{};
        check(fx->clipGetRegionOfDefinition(clip(e,"Source"),t,&r));
        double w=r.x2-r.x1,h=r.y2-r.y1;
        if(!std::isfinite(w) || !std::isfinite(h) || w<=0 || h<=0) return kOfxStatReplyDefault;
        if(drawing) {
            if(value(e,"active") && value(e,"view")==2 && value(e,"dots") &&
               data->previewRevision.load()!=value(e,"selectionRevision"))
                drawLivePoints(in,r,visibleDots(e,slot,t),useSuite);
            return kOfxStatOK;
        }
        double x=(number(in,kOfxInteractPropPenPosition)-r.x1)/w;
        double y=(r.y2-number(in,kOfxInteractPropPenPosition,1))/h;
        if(x<0 || x>1 || y<0 || y>1) return kOfxStatReplyDefault;
        editSelection(e,t,Edit::Place,x,y,true);
        return kOfxStatOK;
    } catch(...) {return kOfxStatReplyDefault;}
}
static OfxStatus overlay(const char* action,const void* handle,Props in,Props) {
    return viewerAction(action,handle,in,false);
}
static OfxStatus overlayV2(const char* action,const void* handle,Props in,Props) {
    return viewerAction(action,handle,in,true);
}

static int anchor(Effect e,double time) {
    return temporal && atTime(e,"follow",time) ? atTime(e,"ref",time) : int(std::round(time));
}
// Draw only in the explicit preview output. Some hosts lack a GL overlay context.
static void drawDots(const Image& dst,const int* rect,const Points& points) {
    const double radius=std::clamp(std::min(dst.width(),dst.height())*.011,6.,35.);
    int limit=int(std::ceil(radius*1.12+1));
    for(auto p:points) {
        int cx=dst.bounds[0]+std::min(dst.width()-1,int(std::round(p.x/1e6*dst.width())));
        int cy=dst.bounds[3]-1-std::min(dst.height()-1,int(std::round(p.y/1e6*dst.height())));
        for(int y=std::max(cy-limit,rect[1]);y<std::min(cy+limit+1,rect[3]);++y)
        for(int x=std::max(cx-limit,rect[0]);x<std::min(cx+limit+1,rect[2]);++x) {
            float* pixel=dst.pixel(x,y);
            if(!pixel) continue;
            double dx=std::abs(x-cx),dy=std::abs(y-cy);
            auto coverage=[](double distance){return float(std::clamp(distance+.5,0.,1.));};
            double d=std::hypot(dx,dy);
            float alpha=coverage(radius*1.12-d);
            if(alpha<=0) continue;
            float rim=coverage(radius-d);
            double sign=std::min(radius*.52-dx,radius*.12-dy);
            if(p.add) sign=std::max(sign,std::min(radius*.52-dy,radius*.12-dx));
            float ink=coverage(std::max(sign,d-radius*.82));
            float fill[]={p.add?.02f:.9f,p.add?.61f:.09f,.22f};
            for(int c=0;c<3;++c) {
                float color=(1-rim)*.03f+rim*(ink+(1-ink)*fill[c]);
                pixel[c]=pixel[c]*(1-alpha)+color*alpha;
            }
            pixel[3]+=alpha*(1-pixel[3]);
        }
    }
}


static void render(Effect e,Props in) {
    auto data=instance(e);
    ml::Profile profile;
    std::lock_guard<std::mutex> guard(data->lock);
    int cuda=0;
    prop->propGetInt(in,kOfxImageEffectPropCudaEnabled,0,&cuda);
    auto& device=data->device;
    if(cuda){
        void* stream=nullptr;
        prop->propGetPointer(in,kOfxImageEffectPropCudaStream,0,&stream);
        device.begin(stream);
        profile.cuda=1;
    }
    if(data->retired || fx->abort(e)) return;
    if(data->sourceChanged.exchange(false)) {
        {std::lock_guard<std::mutex> held(data->feedback);
         for(int s=0;s<slots;s++){data->displayed[s]={};data->edit[s]={};}}
        for(auto& layer:data->layers)layer.clear();
        for(auto& layer:data->alternate)layer.clear();
        std::lock_guard<std::mutex> lock(data->playback.mutex);
        data->playback.reset();
    }
    auto cancelled=[&](){return data->retired || data->sourceChanged || fx->abort(e);};
    const double t=number(in,kOfxPropTime);
    if(int(std::round(t))==anchor(e,t)) {
        int sourceIndex=-1;
        if(prop->propGetInt(in,kOfxImageEffectPropSrcFrame,0,&sourceIndex)==kOfxStatOK)
            data->sourceFrame.store(sourceIndex);
    }
    auto source=clip(e,"Source");
    Image src(source,t),dst(clip(e,"Output"),t);
    int rect[4]{};
    check(prop->propGetIntN(in,kOfxImageEffectPropRenderWindow,4,rect));
    for(int i=0;i<2;++i) {
        rect[i]=std::max(rect[i],dst.bounds[i]);
        rect[i+2]=std::min(rect[i+2],dst.bounds[i+2]);
        if(rect[i]>=rect[i+2]) return;
    }
    auto read=[&](const char* key){return atTime(e,key,t);};
    const bool active=read("active")!=0;
    const int mode=active?read("view"):3;
    // Some Fusion hosts omit BeginInstanceEdit. Start on the first real
    // empty input in that case, never during discovery or cached playback.
    if(!data->seenInput.exchange(true) && !active && ml::setting("MAGICLARP_PREWARM",1,0,1))
        data->bridge->schedule(engineCode(read("quality"),read("aiModel")));
    const int revision=read("selectionRevision");
    // Editing always shows the marked subject, even after Remove selected.
    bool invert=mode<=1 && read("invert")!=0;
    const int w=src.width(),h=src.height();
    std::vector<unsigned char> mask;
    bool staged=false;
    Points points;
    int pw=w,ph=h,selectedConfidence=100,feather=read("feather");
    profile.mark(0);
    const bool autoEdge=(mode==0||mode==5) && read("autoEdge");
    const int aa=std::clamp(read("antiAlias"),0,100);
    const float opacity=(mode==9?read("darken"):read("opacity"))*.01f;
    if(mode!=3) {
        int frame=int(std::round(t)),activeLayer=selected(e);
        auto frozen=frozenFrame(e,t,textParam(e,"freezeId"));
        if(frozen.alpha){
            pw=frozen.width;ph=frozen.height;
            const size_t pixels=size_t(pw)*ph;
            if(cuda){
                auto dstMask=device.matteBuffer(pixels,size_t(w)*h,feather||aa||(autoEdge&&(pw!=w||ph!=h)));
                if(!MatteCache::unpackTo(*frozen.alpha,dstMask,pixels+1))throw std::runtime_error("Unfreeze playback to regenerate the mask");
                selectedConfidence=dstMask[pixels];staged=true;
            }else{
                if(!MatteCache::unpack(*frozen.alpha,mask,pixels+1))throw std::runtime_error("Unfreeze playback to regenerate the mask");
                selectedConfidence=mask.back();mask.pop_back();
            }
            if(mode==2)points=visibleDots(e,activeLayer,t);
            profile.hit=3;
        }else{
        ml::Packed ready;
        int allocated=0;
        std::array<std::vector<Prompt>,slots> plan;
        for(int layer=0;layer<slots;++layer){
            if(get(e,"visible",layer)&&(!read("solo")||layer==activeLayer)){
                plan[layer]=prompts(e,layer,t,true);
                allocated+=int(plan[layer].size());
            }
        }
        size_t quota=(size_t(ml::setting("MAGICLARP_RAM_MB",64,1,1024))<<20)/std::max(1,allocated);
        for(int layer=0;layer<slots;++layer){
            data->layers[layer].mattes.quota(plan[layer].empty()?0:quota);
            data->alternate[layer].mattes.quota(plan[layer].size()>1?quota:0);
        }
        auto predict=[&](int layer,const Prompt& prompt,Layer& track,ml::Bytes& matte)->unsigned char{
        auto& prediction=matte;
        int ref=prompt.frame,delta=frame-ref;
        auto dots=packPoints(prompt.dots);
        auto packed=dots+"|";
        int quality=read("quality");
        for(auto option:{"chatter","identity","recovery","adaptive","whole","refine","radius","detail","sharp","hair",
                         "reject","edgeTol","blurRecover","specks","holes","black","white","sensitivity","minConfidence","thin"}){
            int v=read(option);
            if(quality>=4 && (equal(option,"refine")||equal(option,"hair")))v=1;
            packed+=std::to_string(v)+",";
        }
        int accuracy=std::clamp(read("accuracy"),1,10);
        if(accuracy==5)packed.pop_back(); // Preserve 3.1 mask keys at the default.
        else packed+=std::to_string(accuracy);
        unsigned char confidence=100;
        int clean=get(e,"cleanMode",layer);
        Request req{w,h,delta,engineCode(quality,read("aiModel")),read("grow"),0,
                    ref,(temporal && read("follow"))?2:0,-4.,double(packed.size()),double(clean?clean-1:read("cleanup")),-100.-std::clamp(read("tolerance")+get(e,"bias",layer),0,100)};
        // Keep source-pixel adjustments exact. Fast mode sends a smaller
        // prediction working image while the host retains the full colour frame.
        int factor=1;
        if(req.size%2048<=512 && !req.grow && !read("hair") && !read("refine") && read("thin")<=80){
            if(req.size%2048==384)factor=std::max(1,std::min(w,h)/320);
            else while(std::min(w,h)/(factor*2)>=512) factor*=2;
        }
        req.w=pw=w/factor;req.h=ph=h/factor;
        const size_t pixels=size_t(pw)*ph;
        std::string config=std::to_string(ref)+"/"+std::to_string(w)+"/"+std::to_string(h)+
            "/"+std::to_string(factor)+"/"+std::to_string(t-std::round(t));
        char* uid=nullptr;
        prop->propGetString(src.image,kOfxImagePropUniqueIdentifier,0,&uid);
        std::string hostIdentity=uid?uid:"";
        if(config!=track.sourceKey || track.mattes.changed(delta,hostIdentity)){
            track.refConfig.clear();
            track.referenceProxy.clear();
            track.sourceKey=config;
            track.mattes.clear();
            track.session=newSession();
        }
        const std::string editSettings=packed.substr(dots.size())+"/"+std::to_string(req.grow)+"/"+std::to_string(int(req.nx))+"/"+std::to_string(int(req.ny));
        ml::Bytes baseline;
        if(!delta && !dots.empty()){
            Instance::Snapshot snap;
            {std::lock_guard<std::mutex> held(data->feedback);snap=data->edit[layer];}
            if(snap.blob && snap.time==frame && snap.dots==dots && snap.model==req.size &&
               snap.w==pw && snap.h==ph && snap.options==editSettings){
                if(!MatteCache::unpack(*snap.blob,baseline,pixels+1))baseline.clear();
            }
        }
        auto cached=track.mattes.find(req,packed,w,h);
        auto retain=[&](ml::Packed blob){
            track.mattes.store(delta,blob,hostIdentity);
            cached=std::move(blob);
        };
        profile.mark(1);
        if(cached && MatteCache::unpack(*cached,prediction,pixels+1)){
            confidence=prediction.back();prediction.pop_back();profile.hit=1;
        }else{
            ml::Bytes current,reference,restored;
            std::string seedId;
            const bool sameReference=config==track.refConfig;
            auto convert=[&](const Image& image){
                if(image.width()!=w || image.height()!=h)throw std::runtime_error("Source dimensions changed");
                return cuda?device.rgb(image.base,image.area(),pw,ph):image.rgb(w,h,factor);
            };
            auto fetch=[&](int offset)->const ml::Bytes& {
                if(offset==INT32_MIN){
                    auto previous=req;previous.target=0;
                    auto memory=track.mattes.find(previous,packed,w,h);
                    if(memory && MatteCache::unpack(*memory,restored,pixels+1)){
                        restored.pop_back();
                    }else{
                        auto saved=ml::disk().get(seedId,pixels+1);
                        if(saved.empty()||!MatteCache::unpack(saved,restored,pixels+1))restored.clear();
                        else restored.pop_back();
                    }
                    return restored;
                }
                if(offset==delta){
                    if(current.empty())current=convert(src);
                    return current;
                }
                if(offset!=0)throw std::runtime_error("Unexpected frame request");
                if(sameReference && !track.referenceProxy.empty())return track.referenceProxy;
                if(reference.empty()){
                    Image other(source,t-double(delta));
                    reference=convert(other);
                }
                return reference;
            };
            std::string id,diskPrefix;
            auto& disk=ml::disk();
            bool diskEnabled=disk.enabled()&&!read("noDisk");
            if(diskEnabled){
                // Bind persistent records to the actual model input at BOTH times.
                // A source name or timeline frame number alone is not a cache key.
                char* file=nullptr;
                prop->propGetString(properties(e),kOfxImageEffectPropSrcFilePath,0,&file);
                std::string sourcePath=file?file:"";
                // Resolve may instantiate the effect again on a page switch.
                // Reuse the exact model-input digest for a matching OFX image
                // instead of packing and reading back all its RGB pixels again.
                auto frameId=hostIdentity.empty()?std::string{}:ml::hash(ml::hash(sourcePath)+config+
                    "/"+std::to_string(delta)+"/"+std::to_string(cuda)+"/"+hostIdentity);
                auto content=ml::pages().lookup(frameId);
                if(content.empty()){
                    content=ml::hash(fetch(delta));
                    ml::pages().note(frameId,content);
                }
                if(!sameReference || delta==0){
                    track.refIdentity=delta?ml::hash(fetch(0)):content;
                    track.refConfig=config;
                    track.referenceProxy.clear();
                    if(pixels<=1920*1080)track.referenceProxy=delta?reference:current;
                }
                profile.mark(2);
                // Contour tracing changes the non-legacy masks, including positive-only anchors.
                diskPrefix=std::string(req.size>=2048?"ml312/":dots.find('-')!=std::string::npos?"ml34/":"ml24/")+std::to_string(ml::setting("MAGICLARP_TRT",1,0,1))+ml::hash(sourcePath)+config+track.refIdentity+content;
                if(req.size>=2048 && delta && dots.size()>13 && req.tracking){
                    auto previous=req;previous.target=0;
                    seedId=ml::hash(diskPrefix.substr(0,diskPrefix.size()-content.size())+track.refIdentity+
                        std::string(reinterpret_cast<const char*>(&previous),sizeof(previous))+packed);
                }
                id=ml::hash(diskPrefix+std::string(reinterpret_cast<const char*>(&req),sizeof(req))+packed);
            }
            auto load=[&](){
                auto saved=disk.get(id,pixels+1);
                if(saved.empty()||!MatteCache::unpack(saved,prediction,pixels+1))return false;
                confidence=prediction.back();prediction.pop_back();profile.hit=2;
                retain(std::make_shared<ml::Bytes>(std::move(saved)));
                return true;
            };
            bool found=load();
            profile.mark(3);
            if(!found){
                // Upstream effects may use the same worker. Complete host fetches
                // before taking its gate so a chain of Magic Larp nodes can't deadlock.
                fetch(delta);
                if(delta && req.tracking)fetch(0);
                auto& bridge=*data->bridge;
                int interactive=0,draft=0;
                prop->propGetInt(in,kOfxImageEffectPropInteractiveRenderStatus,0,&interactive);
                prop->propGetInt(in,kOfxImageEffectPropRenderQualityDraft,0,&draft);
                Bridge::Queue queue(bridge,interactive||draft);
                std::unique_lock<std::timed_mutex> lock(bridge.gate,std::defer_lock);
                bool contended=(!queue.priority && bridge.interactive.load()) || !lock.try_lock();
                if(contended){
                    for(;;){
                        if(cancelled())throw CancelledRender{};
                        if(!queue.priority && bridge.interactive.load()){Sleep(1);continue;}
                        if(lock.try_lock_for(std::chrono::milliseconds(4)))break;
                    }
                    found=load();
                }
                queue.acquired();
                if(cancelled())throw CancelledRender{};
                profile.mark(3);
                if(!found){
                    Request job=req;
                    if(req.size>=2048 && delta && dots.size()>13 && req.tracking)job.x=-5.;
                    job.tracking=4+2*track.session+int(req.tracking!=0);
                    std::string payload=packed;
                    if(!baseline.empty()){
                        payload+="|";payload.append((const char*)baseline.data(),pixels);
                        job.y=double(payload.size());
                    }else if(!delta && track.lastMask && track.lastModel==req.size && track.lastFrame==frame && track.lastW==pw && track.lastH==ph &&
                       track.lastSettings==editSettings && !dots.empty()){
                        size_t start=track.lastDots.size();
                        bool appended=dots.size()>start && dots.compare(0,start,track.lastDots)==0;
                        // A new correction on a tracked frame starts a new list.
                        if(!appended && track.lastFrame!=track.lastAnchor){start=0;appended=true;}
                        if(appended && (dots[dots.size()-13]=='-' || dots.find('-',start)==std::string::npos)){
                            ml::Bytes prior;
                            if(MatteCache::unpack(*track.lastMask,prior,pixels+1)){
                                payload+="|";payload.append((const char*)prior.data(),pixels);
                                job.y=double(payload.size());
                            }
                        }
                    }
                    // A viewer may redisplay an old frame without rendering it
                    // again. Find the exact prior edit even in a new instance.
                    if(!delta && diskEnabled && payload.size()==packed.size() &&
                       dots.size()>13){
                        Request old=req;
                        std::string previous=dots.substr(0,dots.size()-13)+packed.substr(dots.size());
                        old.y=double(previous.size());
                        auto priorPrefix=diskPrefix;
                        if(req.size<2048 && dots.find('-')==dots.size()-13)
                            priorPrefix.replace(0,5,"ml24/");
                        auto priorId=ml::hash(priorPrefix+std::string(reinterpret_cast<const char*>(&old),sizeof(old))+previous);
                        auto saved=disk.get(priorId,pixels+1);
                        ml::Bytes prior;
                        if(!saved.empty() && MatteCache::unpack(saved,prior,pixels+1)){
                            payload+="|";payload.append((const char*)prior.data(),pixels);
                            job.y=double(payload.size());
                        }
                    }
                    if(!delta && baseline.empty() && payload.size()==packed.size()+pixels+1)
                        baseline.assign(payload.begin()+packed.size()+1,payload.end());
                    prediction=bridge.run(job,payload,fetch,cancelled,confidence);
                    if(!baseline.empty()){
                        const bool plus=dots[dots.size()-13]=='+';
                        for(size_t k=0;k<pixels;++k)
                            prediction[k]=plus?std::max(prediction[k],baseline[k]):std::min(prediction[k],baseline[k]);
                    }
                    profile.mark(4);
                    if(!cancelled()){
                        prediction.push_back(confidence);
                        auto compressed=MatteCache::compress(prediction);
                        prediction.pop_back();
                        disk.put(id,compressed);
                        retain(std::make_shared<ml::Bytes>(std::move(compressed)));
                    }
                }
            }
        }
        if(profile.hit && !baseline.empty()){
            bool changed=false;
            const bool plus=dots[dots.size()-13]=='+';
            for(size_t k=0;k<pixels;++k){
                auto v=plus?std::max(prediction[k],baseline[k]):std::min(prediction[k],baseline[k]);
                changed|=v!=prediction[k];prediction[k]=v;
            }
            if(changed){
                prediction.push_back(confidence);
                auto blob=MatteCache::compress(prediction);
                prediction.pop_back();
                retain(std::make_shared<ml::Bytes>(std::move(blob)));
            }
        }
        track.lastMask=cached;track.lastModel=req.size;track.lastFrame=frame;track.lastAnchor=ref;
        track.lastW=pw;track.lastH=ph;track.lastDots=dots;track.lastSettings=editSettings;
        if(&track==&data->layers[layer]){
            std::lock_guard<std::mutex> held(data->feedback);
            data->displayed[layer]={cached,frame,pw,ph,req.size,dots,track.lastSettings};
        }
        if(allocated==1)ready=cached;
        return confidence;
        };
        for(int layer=0;layer<slots;++layer){
            if(!get(e,"visible",layer)||(read("solo")&&layer!=activeLayer))continue;
            const auto& keys=plan[layer];
            if(keys.empty())continue;
            ml::Bytes matte;
            int rating=predict(layer,keys[0],data->layers[layer],matte);
            if(keys.size()>1){
                ml::Bytes other;
                int alt=predict(layer,keys[1],data->alternate[layer],other);
                double weight=keys[1].weight;
                if(alt<35 && rating>=65)weight=0;
                if(rating<35 && alt>=65)weight=1;
                for(size_t k=0;k<matte.size();++k)
                    matte[k]=(unsigned char)std::round(matte[k]*(1-weight)+other[k]*weight);
                rating=int(rating*(1-weight)+alt*weight);
            }
            if(keys.size()>1){
                matte.push_back((unsigned char)rating);
                auto combined=std::make_shared<ml::Bytes>(MatteCache::compress(matte));
                matte.pop_back();
                std::lock_guard<std::mutex> held(data->feedback);
                data->displayed[layer].blob=std::move(combined);
            }
            if(read("tinyHoles")){
                std::vector<int> keep;
                for(const auto& prompt:keys)if(prompt.frame==frame)
                    for(const auto& dot:prompt.dots)if(!dot.add){
                        int x=int(dot.x*1LL*pw/1000000),y=int(dot.y*1LL*ph/1000000);
                        keep.push_back(y*pw+x);
                    }
                std::sort(keep.begin(),keep.end());
                if(ml::fillTinyHoles(matte,pw,ph,keep))ready.reset();
            }
            applyInk(e,layer,frame,matte,pw,ph,w);
            if(ready && (get(e,"negative",layer)||!textParam(e,key("ink",layer)).empty()))ready.reset();
            {
                auto seeds=interiorPoints(matte,pw,ph);
                std::lock_guard<std::mutex> guardFeedback(data->feedback);
                data->seedTime[layer]=frame;data->seeds[layer]=seeds;
                auto& ratings=data->ratings[layer];
                ratings[frame]=rating;
                while(ratings.size()>12000)ratings.erase(ratings.begin());
            }
            if(layer==activeLayer){
                if(mode==2)points=visibleDots(e,layer,t);
                selectedConfidence=rating;
            }
            if(get(e,"negative",layer))for(auto& v:matte)v=255-v;
            int operation=get(e,"operation",layer);
            if(mask.empty() || operation==3)mask=std::move(matte);
            else for(size_t k=0;k<mask.size();++k){
                if(operation==0)mask[k]=std::max(mask[k],matte[k]);
                if(operation==1)mask[k]=(unsigned char)((mask[k]*(255-matte[k])+127)/255);
                if(operation==2)mask[k]=std::min(mask[k],matte[k]);
            }
        }
        if(mask.empty())mask.assign(size_t(pw)*ph,0);
        else if(t==frame && !cancelled() && ml::setting("MAGICLARP_FREEZE_MB",128,0,1024)){
            if(!ready){
                mask.push_back((unsigned char)selectedConfidence);
                ready=std::make_shared<ml::Bytes>(MatteCache::compress(mask));
                mask.pop_back();
            }
            data->playback.remember(playbackKey(e),frame,{ready,pw,ph},quota*std::max(1,allocated));
        }
        }
        if(!cuda && (pw!=w || ph!=h))mask=expandAlpha(mask,pw,ph,w,h);
        if(!cuda && aa)ml::antialias(mask,w,h,aa);
        if(!cuda && feather)ml::featherAlpha(mask,w,h,ml::Gaussian(feather));
    }
    float decontam=read("decontam")*.01f;
    int fringe=read("defringe");
    data->lastCuda=cuda;data->lastHit=profile.hit;
    const int fill=std::clamp(read("previewColor"),0,10);
    const int line=std::clamp(read("outlineColor"),0,9);
    const int outline=line==0?5:line<=5?line-1:line;
    const int tintIndex=(fill?fill-1:std::clamp(get(e,"color",selected(e)),0,4)) | (outline<<4);
    int indicator=mode==2&&read("review")?selectedConfidence:-1;
    profile.mark(5);
    if(cuda){
        if(cancelled())return;
        ml::Area window{rect[0],rect[1],rect[2]-rect[0],rect[3]-rect[1],0};
        bool dots=mode==2 && read("dots") && !points.empty();
        try{
            device.startComposite(src.base,src.area(),dst.base,dst.area(),window,mask,pw,ph,mode,int(invert),opacity,tintIndex,indicator,selectedConfidence,decontam,fringe,feather,aa,int(autoEdge),staged);
            if(dots){
                float radius=float(std::clamp(std::min(dst.width(),dst.height())*.011,6.,35.));
                for(auto p:points){
                    int x=dst.bounds[0]+std::min(dst.width()-1,int(std::round(p.x/1e6*dst.width())));
                    int y=dst.bounds[3]-1-std::min(dst.height()-1,int(std::round(p.y/1e6*dst.height())));
                    device.launch(device.dot,83,83,dst.base,dst.area(),window,x,y,int(p.add),radius);
                }
            }
            device.finish();
        }catch(...){ml::driver().sync(device.stream);throw;}
        if(dots && !cancelled())data->previewRevision.store(revision);
        profile.mark(6);
        return;
    }
    for(int y=rect[1];y<rect[3];++y) {
        if(cancelled()) return;
        if(mode==0 && !decontam && rect[0]>=src.bounds[0] && rect[2]<=src.bounds[2] &&
           y>=src.bounds[1] && y<src.bounds[3]) {
            auto from=src.pixel(rect[0],y),to=dst.pixel(rect[0],y);
            auto a=mask.data()+size_t(src.bounds[3]-1-y)*w+(rect[0]-src.bounds[0]);
            for(int x=rect[0];x<rect[2];++x,from+=4,to+=4,++a) {
                float alpha=*a/255.f;
                _mm_storeu_ps(to,_mm_mul_ps(_mm_loadu_ps(from),_mm_set1_ps(invert?1.f-alpha:alpha)));
                if(autoEdge && to[3]>0.f)
                    ml::cleanSpill(to,from,src.stride,mask.data(),w,h,x-src.bounds[0],src.bounds[3]-1-y,int(invert));
            }
            continue;
        }
        for(int x=rect[0];x<rect[2];++x) {
            auto to=dst.pixel(x,y),from=src.pixel(x,y);
            if(!to) continue;
            if(!from) {std::fill_n(to,4,0.f); continue;}
            if(mode==3) {std::copy_n(from,4,to); continue;}
            const int mx=x-src.bounds[0],my=src.bounds[3]-1-y;
            const size_t pos=size_t(my)*w+mx;
            float a=mask[pos]/255.f;
            if(invert) a=1.f-a;
            if(mode==0 || mode==5) {
                for(int c=0;c<4;++c) to[c]=from[c]*a;
                if(autoEdge)ml::cleanSpill(to,from,src.stride,mask.data(),w,h,mx,my,int(invert));
                if(decontam && a>0 && a<1 && from[3]>0){
                    float best=a;
                    const float* interior=nullptr;
                    for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
                        int xx=mx+dx*fringe,yy=my+dy*fringe;
                        if(xx<0||xx>=w||yy<0||yy>=h)continue;
                        float b=mask[yy*w+xx]/255.f;
                        if(invert)b=1-b;
                        if(b>best){best=b;interior=src.pixel(x+dx*fringe,y-dy*fringe);}
                    }
                    if(interior&&interior[3]>.001f)for(int c=0;c<3;c++)
                        to[c]+=(interior[c]*to[3]/interior[3]-to[c])*decontam*(best-a);
                }
                if(mode==5){
                    float bg=((mx/14+my/14)&1)?.55f:.27f;
                    for(int c=0;c<3;++c)to[c]+=(1-to[3])*bg;
                    to[3]=1;
                }
            } else if(mode==1) {
                std::fill_n(to,3,a);
                to[3]=1;
            } else {
                if(mode==9){
                    const float gray=.2126f*from[0]+.7152f*from[1]+.0722f*from[2];
                    const float neutral=std::min(1.f,opacity*1.25f);
                    for(int c=0;c<3;++c){
                        float fabric=from[c]*(1-neutral)+gray*neutral;
                        to[c]=from[c]*(1-a)+a*fabric*(1-opacity);
                        if(opacity==0)to[c]=from[c];
                    }
                    to[3]=from[3];continue;
                }
                if(mode==8){
                    for(int c=0;c<3;++c)to[c]=from[c]*(1-a);
                    to[3]=1;continue;
                }
                if(mode==6 || mode==7){
                    float uncertainty=1-std::abs(2*a-1);
                    float score=(1-uncertainty)*selectedConfidence/100;
                    to[0]=mode==6?1-score:uncertainty;
                    to[1]=mode==6?score:uncertainty;to[2]=mode==6?0:uncertainty;to[3]=1;continue;
                }
                if(indicator>=0 && mx<60 && my<10){
                    to[0]=indicator<80?1.f:.05f;to[1]=indicator<50?.09f:.85f;to[2]=.08f;to[3]=1;continue;
                }
                static const float colors[][3]={{.04f,.39f,1.f},{1,.45f,.02f},{.12f,.94f,.27f},{.6f,.2f,1},{1,.12f,.55f},{1,.025f,.025f},{1,.92f,.01f},{0,.95f,1},{1,1,1},{0,0,0}};
                const float* tint=colors[tintIndex&15];
                for(int c=0;c<3;++c) to[c]=mode==4?from[c]:from[c]*(1-a*opacity)+tint[c]*a*opacity;
                // Trace the current prediction in preview only, in the same
                // render as the fill. Never reuse a previous click's outline.
                if(a>=.5f && ((mx>0 && mask[pos-1]<128) || (mx+1<w && mask[pos+1]<128) ||
                              (my>0 && mask[pos-w]<128) || (my+1<h && mask[pos+w]<128))) {
                    const float* edge=colors[tintIndex>>4];
                    float amount=std::min(1.f,opacity*2.f);
                    for(int c=0;c<3;++c) to[c]+=(edge[c]-to[c])*amount;
                }
                to[3]=from[3];
            }
        }
    }
    if(mode==2 && read("dots") && !points.empty()) {
        drawDots(dst,rect,points);
        if(!cancelled()) data->previewRevision.store(revision);
    }
    profile.mark(6);
}

static OfxStatus entry(const char* action,const void* handle,Props in,Props out) {
    auto e=(Effect)handle;
    try {
        if(equal(action,kOfxActionLoad)) {
            auto suite=[](const char* name,int version=1){return host->fetchSuite(host->host,name,version);};
            prop=(OfxPropertySuiteV1*)suite(kOfxPropertySuite);
            fx=(OfxImageEffectSuiteV1*)suite(kOfxImageEffectSuite);
            params=(OfxParameterSuiteV1*)suite(kOfxParameterSuite);
            interact=(OfxInteractSuiteV1*)suite(kOfxInteractSuite);
            drawSuite=(OfxDrawSuiteV1*)suite(kOfxDrawSuite);
            messages=(OfxMessageSuiteV2*)suite(kOfxMessageSuite,2);
            if(!prop || !fx || !params) return kOfxStatErrMissingHostFeature;
            int flag=0;
            prop->propGetInt(host->host,kOfxImageEffectPropTemporalClipAccess,0,&flag);
            temporal=flag!=0;
            return kOfxStatOK;
        }
        if(equal(action,kOfxActionDescribe)) {
            auto p=properties(e);
            if(ml::driver().supported() && ml::setting("MAGICLARP_CUDA",1,0,1)){
                prop->propSetString(p,kOfxImageEffectPropCudaRenderSupported,0,"true");
                prop->propSetString(p,kOfxImageEffectPropCudaStreamSupported,0,"true");
            }
            prop->propSetString(p,kOfxPropLabel,0,"Magic Larp");
            prop->propSetString(p,kOfxPropLongLabel,0,"Magic Larp 3.14");
            prop->propSetString(p,kOfxImageEffectPluginPropGrouping,0,"Magic Larp");
            prop->propSetString(p,kOfxImageEffectPropSupportedContexts,0,kOfxImageEffectContextFilter);
            prop->propSetString(p,kOfxImageEffectPropSupportedPixelDepths,0,kOfxBitDepthFloat);
            prop->propSetString(p,kOfxImageEffectPluginRenderThreadSafety,0,kOfxImageEffectRenderInstanceSafe);
            prop->propSetInt(p,kOfxImageEffectPluginPropHostFrameThreading,0,0);
            prop->propSetInt(p,kOfxImageEffectPropSupportsTiles,0,0);
            prop->propSetInt(p,kOfxImageEffectPropSupportsMultiResolution,0,0);
            prop->propSetInt(p,kOfxImageEffectPropTemporalClipAccess,0,temporal);
            if(interact) prop->propSetPointer(p,kOfxImageEffectPluginPropOverlayInteractV1,0,(void*)overlay);
            if(interact && drawSuite && drawSuite->draw && drawSuite->setColour)
                prop->propSetPointer(p,kOfxImageEffectPluginPropOverlayInteractV2,0,(void*)overlayV2);
            return kOfxStatOK;
        }
        if(equal(action,kOfxImageEffectActionDescribeInContext)) {describeContext(e); return kOfxStatOK;}
        if(equal(action,kOfxActionCreateInstance)) {
            if(!e) return kOfxStatErrBadHandle;
            auto data=std::make_shared<Instance>();
            if(temporal) showReference(e);
            {
                std::lock_guard<std::mutex> guard(registryLock);
                data->bridge=worker.lock();
                if(!data->bridge)worker=data->bridge=std::make_shared<Bridge>();
                if(!instances.emplace(e,data).second) return kOfxStatErrExists;
            }
            // Give throwaway host instances time to disappear. A real
            // editor or source frame brings this forward immediately.
            restoreFreezeLabel(e);
            prepareEditor(e,data,150);
            return kOfxStatOK;
        }
        if(equal(action,kOfxActionDestroyInstance)) {retire(e);return kOfxStatOK;}
        if(equal(action,kOfxActionUnload)) return kOfxStatOK;
        auto state=lookup(e);
        if(!state || state->retired) return kOfxStatReplyDefault;
        if(equal(action,kOfxActionBeginInstanceEdit)){
            restoreFreezeLabel(e);
            prepareEditor(e,state);
            return kOfxStatOK;
        }
        if(equal(action,kOfxActionPurgeCaches)) {
            ml::pages().purge();
            {std::lock_guard<std::mutex> lock(state->playback.mutex);state->playback.reset();}
            std::unique_lock<std::mutex> guard(state->lock,std::try_to_lock);
            if(guard.owns_lock()) {for(auto& layer:state->layers)layer.clear();for(auto& layer:state->alternate)layer.clear();state->device.close();}
            return kOfxStatOK;
        }
        if(equal(action,kOfxActionInstanceChanged)) {
            char* rawId=nullptr;
            check(prop->propGetString(in,kOfxPropName,0,&rawId));
            std::string name=rawId?rawId:"";
            const char* id=name.c_str();
            if(equal(id,"quality") || equal(id,"aiModel")){
                char* reason=nullptr;prop->propGetString(in,kOfxPropChangeReason,0,&reason);
                if(equal(reason,kOfxChangeUserEdited))prepareEditor(e,state,100);
                return kOfxStatOK;
            }
            if(equal(id,"compareOriginal") || equal(id,"resetPreview")){
                char* reason=nullptr;
                prop->propGetString(in,kOfxPropChangeReason,0,&reason);
                if(!equal(reason,kOfxChangeUserEdited))return kOfxStatOK;
                const bool compare=equal(id,"compareOriginal");
                if(compare && !value(e,"active"))return kOfxStatOK;
                auto ps=paramSet(e);
                check(params->paramEditBegin(ps,compare?"Compare original":"Reset preview style"));
                try {
                    if(compare){
                        int current=value(e,"view");
                        if(current==3){
                            int saved=value(e,"compareView");
                            set(e,"view",saved>=0 && saved<=9 && saved!=3?saved:2);
                        }else{
                            set(e,"compareView",current);
                            set(e,"view",3);
                        }
                    }else{
                        set(e,"previewColor",0);
                        set(e,"outlineColor",0);
                        set(e,"opacity",55);
                        set(e,"dots",1);
                    }
                } catch(...) {params->paramEditEnd(ps);throw;}
                params->paramEditEnd(ps);
                return kOfxStatOK;
            }
            if(equal(id,"freezePlayback")||equal(id,"thawPlayback")){
                char* reason=nullptr;prop->propGetString(in,kOfxPropChangeReason,0,&reason);
                if(!equal(reason,kOfxChangeUserEdited))return kOfxStatOK;
                bool freeze=equal(id,"freezePlayback");
                size_t count=0;
                std::string token,previous=textParam(e,"freezeId");
                if(freeze){
                    token=ml::pages().freeze(state->playback,playbackKey(e),previous,count);
                    if(token.empty()){
                        if(messages&&messages->setPersistentMessage)messages->setPersistentMessage(e,kOfxMessageWarning,
                            "MagicLarpFreeze","Could not save frozen masks. Play the range in Fusion first, then check free space in Local AppData. Maximum 12,000 frames or 4 GiB per freeze.");
                        return kOfxStatOK;
                    }
                }
                auto ps=paramSet(e);
                check(params->paramEditBegin(ps,freeze?"Freeze playback":"Unfreeze playback"));
                try{saveText(e,"freezeId",token);}
                catch(...){params->paramEditEnd(ps);throw;}
                check(params->paramEditEnd(ps));
                // Other nodes, saved projects and Undo can still reference the old file.
                freezeLabel(e,count);
                return kOfxStatOK;
            }
            if(equal(id,"diagnostics")){
                char* reason=nullptr;prop->propGetString(in,kOfxPropChangeReason,0,&reason);
                if(!equal(reason,kOfxChangeUserEdited))return kOfxStatOK;
                int f=int(std::round(number(in,kOfxPropTime))),i=selected(e);
                std::string title=textParam(e,key("title",i))+"  ";
                {std::lock_guard<std::mutex> g(state->feedback);
                    auto it=state->ratings[i].find(f);
                    if(it!=state->ratings[i].end())title+=std::to_string(it->second)+"%  ";
                }
                title+=state->lastCuda?"CUDA  ":"CPU  ";
                title+=state->lastHit==3?"Frozen":state->lastHit==1?"RAM":state->lastHit==2?"Disk":"Live";
                Param h=nullptr;Props b=nullptr;
                if(params->paramGetHandle(paramSet(e),id,&h,&b)==0&&b)prop->propSetString(b,kOfxPropLabel,0,title.c_str());
                return kOfxStatOK;
            }
            if(equal(id,"object")){if(temporal)showReference(e);return kOfxStatOK;}
            if(equal(id,"removeKey") || equal(id,"undoStroke") || equal(id,"previousKey") || equal(id,"nextKey")
                || equal(id,"previousIssue") || equal(id,"nextIssue")){
                char* reason=nullptr;prop->propGetString(in,kOfxPropChangeReason,0,&reason);
                if(!equal(reason,kOfxChangeUserEdited))return kOfxStatOK;
                int slot=selected(e),frame=int(std::round(number(in,kOfxPropTime)));
                if(equal(id,"removeKey"))editSelection(e,frame,Edit::RemoveKey);
                else if(equal(id,"undoStroke"))undoLegacyStroke(e);
                else {
                    bool weak=name.find("Issue")!=std::string::npos;
                    bool next=name.find("next")==0;
                    std::set<int> available;
                    if(weak){
                        int threshold=value(e,"minConfidence");
                        std::lock_guard<std::mutex> lock(state->feedback);
                        for(auto [t,c]:state->ratings[slot])if(c<threshold)available.insert(t);
                    }else{
                        for(auto& item:corrections(e,slot))available.insert(item.first);
                        if(temporal)available.insert(get(e,"ref",slot));
                    }
                    auto it=next?available.upper_bound(frame):available.lower_bound(frame);
                    std::string msg=next?"Next ":"Previous ";
                    msg+=weak?"weak frame  ":"key  ";
                    if(!next){if(it==available.begin())it=available.end();else --it;}
                    msg+=it==available.end()?"none":std::to_string(*it);
                    Props button=nullptr;Param h=nullptr;
                    if(params->paramGetHandle(paramSet(e),id,&h,&button)==0&&button)
                        prop->propSetString(button,kOfxPropLabel,0,msg.c_str());
                }
                return kOfxStatOK;
            }
            if(temporal && equal(id,"ref")) {
                showReference(e);
                return kOfxStatOK;
            }
            if(temporal && equal(id,"setReference")) {
                char* reason=nullptr;
                prop->propGetString(in,kOfxPropChangeReason,0,&reason);
                if(equal(reason,kOfxChangeUserEdited)) {
                    int slot=selected(e);
                    if(get(e,"locked",slot))return kOfxStatOK;
                    set(e,key("ref",slot).c_str(),int(std::round(number(in,kOfxPropTime))));
                    showReference(e);
                }
                return kOfxStatOK;
            }
            if(equal(id,"removeSelected") || equal(id,"keepSelected")) {
                char* reason=nullptr;
                prop->propGetString(in,kOfxPropChangeReason,0,&reason);
                if(!equal(reason,kOfxChangeUserEdited) || !value(e,"active")) return kOfxStatOK;
                const bool remove=equal(id,"removeSelected");
                auto ps=paramSet(e);
                check(params->paramEditBegin(ps,remove?"Remove selected":"Keep selected"));
                try {
                    set(e,"invert",remove?1:0);
                    set(e,"view",0);
                } catch(...) {params->paramEditEnd(ps);throw;}
                params->paramEditEnd(ps);
                return kOfxStatOK;
            }
            if(equal(id,"pick")) {
                char* reason=nullptr;
                prop->propGetString(in,kOfxPropChangeReason,0,&reason);
                if(equal(reason,kOfxChangeUserEdited)) {
                    if(value(e,"active")) set(e,"view",2);
                    if(value(e,"pick")==2) set(e,"dots",1);
                }
                return kOfxStatOK;
            }
            if(equal(id,"exportFile")) {
                char* reason=nullptr;
                prop->propGetString(in,kOfxPropChangeReason,0,&reason);
                if(equal(reason,kOfxChangeUserEdited)) exportSource(e);
                return kOfxStatOK;
            }
            if(equal(id,"select") || equal(id,"undoDot") || equal(id,"clearDots")) {
                char* reason=nullptr;
                prop->propGetString(in,kOfxPropChangeReason,0,&reason);
                if(equal(reason,kOfxChangeUserEdited)) {
                    auto op=equal(id,"select")?Edit::Place:equal(id,"undoDot")?Edit::Undo:Edit::Clear;
                    editSelection(e,number(in,kOfxPropTime),op,value(e,"px")/100.,value(e,"py")/100.);
                }
                return kOfxStatOK;
            }
            if(equal(id,"Source")) {
                // Avoid waiting for a render that may itself need the UI thread.
                state->sourceChanged=true;
                state->sourceFrame=-1;
                state->previewRevision=-1;
                return kOfxStatOK;
            }
        }
        if(equal(action,kOfxImageEffectActionGetFramesNeeded) && temporal) {
            double t=number(in,kOfxPropTime);
            if(!atTime(e,"active",t)||!atTime(e,"follow",t)||atTime(e,"view",t)==3)
                return kOfxStatReplyDefault;
            std::set<int> frames{int(std::round(t))};
            if(!frozenFrame(e,t,textParam(e,"freezeId")).alpha)
            for(int layer=0;layer<slots;layer++)if(get(e,"visible",layer)&&(!atTime(e,"solo",t)||layer==selected(e)))
                for(const auto& p:prompts(e,layer,t,true))frames.insert(p.frame);
            std::vector<double> ranges;
            for(int frame:frames){
                double sample=t+double(frame)-std::round(t);
                ranges.push_back(sample);ranges.push_back(sample);
            }
            return prop->propSetDoubleN(out,"OfxImageClipPropFrameRange_Source",int(ranges.size()),ranges.data());
        }
        if(equal(action,kOfxImageEffectActionRender)) {
            if(messages && messages->clearPersistentMessage) messages->clearPersistentMessage(e);
            render(e,in);
            return kOfxStatOK;
        }
        return kOfxStatReplyDefault;
    } catch(const CancelledRender&) {
        return kOfxStatOK;
    } catch(const std::exception& ex) {
        if(e && messages && messages->setPersistentMessage && equal(action,kOfxImageEffectActionRender)
           && lookup(e) && !fx->abort(e))
            messages->setPersistentMessage(e,kOfxMessageError,"MagicLarpError","%s",ex.what());
        return kOfxStatFailed;
    } catch(...) { return kOfxStatFailed; }
}
static void setHost(OfxHost* h) {host=h;}
static OfxPlugin plugin={kOfxImageEffectPluginApi,1,"org.maskflow.SAM21",1,33,setHost,entry};
extern "C" __declspec(dllexport) int OfxGetNumberOfPlugins(){return 1;}
extern "C" __declspec(dllexport) OfxPlugin* OfxGetPlugin(int i){return i==0?&plugin:nullptr;}

