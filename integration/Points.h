#pragma once
#include <cstdio>

// Each record is a sign and two six-digit fractions of the source dimensions.
// The string lives in the host's project and undo history, never in a sidecar.
struct Point {
    int x,y;
    bool add;
};
using Points=std::vector<Point>;
static int fraction(double n) {
    return std::clamp(int(std::round(1000000*n)),0,999999);
}
static std::string packPoints(const Points& points) {
    std::string result;
    result.reserve(13*points.size());
    for(auto p:points) {
        char s[14];
        sprintf_s(s,"%c%06d%06d",p.add?'+':'-',p.x,p.y);
        result+=s;
    }
    return result;
}
static std::string textParam(Effect e,const std::string& name){
    char* s=nullptr;
    check(params->paramGetValue(parameter(e,name.c_str()),&s));return s?s:"";
}
static void saveText(Effect e,const std::string& name,const std::string& value){
    check(params->paramSetValue(parameter(e,name.c_str()),value.c_str()));
}
static Points decode(const std::string& s);
static Points selection(Effect e,double t,bool timed,int layer=0) {
    char* raw=nullptr;
    auto handle=parameter(e,key("points",layer).c_str());
    check(timed?params->paramGetValueAtTime(handle,t,&raw):params->paramGetValue(handle,&raw));
    const std::string s=raw?raw:"";
    Points points;
    if(s.empty()) {
        // Read previous projects without modifying their saved effect.
        auto read=[&](const char* id){return timed?atTime(e,id,t):value(e,id);};
        if(!layer && read("active") && !read("baseEmpty")) {
            points.push_back({fraction(read("x")/100.),fraction(read("y")/100.),true});
            if(read("exclude"))
                points.push_back({fraction(read("nx")/100.),fraction(read("ny")/100.),false});
        }
        return points;
    }
    return decode(s);
}
static Points decode(const std::string& s){
    Points points;
    if(s.size()%13) throw std::runtime_error("Incomplete point data");
    auto coord=[&](size_t i){
        int n=0;
        for(size_t j=i;j<i+6;++j) {
            if(s[j]<'0'||s[j]>'9') throw std::runtime_error("Invalid point coordinate");
            n=n*10+s[j]-'0';
        }
        return n;
    };
    for(size_t i=0;i<s.size();i+=13) {
        if(s[i]!='+' && s[i]!='-') throw std::runtime_error("Invalid point type");
        points.push_back({coord(i+1),coord(i+7),s[i]=='+'});
    }
    return points;
}

struct Correction {int direction=0,autoCount=0;Points dots;};
using Keys=std::map<int,Correction>;
static Keys corrections(Effect e,int layer){
    std::istringstream stream(textParam(e,key("corrections",layer)));
    Keys keys;
    int frame,dir,n;std::string raw;
    while(stream>>frame>>dir>>n>>raw){
        if(std::abs(double(frame))>1e9||dir<0||dir>3||n<0||size_t(n)>raw.size()/13)
            throw std::runtime_error("Invalid correction data");
        keys[frame]={dir,n,decode(raw)};
    }
    return keys;
}
static std::string serialize(const Keys& keys){
    std::ostringstream s;
    for(auto& [frame,k]:keys)s<<frame<<' '<<k.direction<<' '<<k.autoCount<<' '<<packPoints(k.dots)<<' ';
    return s.str();
}
struct Prompt {int frame;Points dots;double weight=1;};
static std::vector<Prompt> prompts(Effect e,int layer,double t,bool timed){
    int f=int(std::round(t));
    int ref=temporal?get(e,"ref",layer):f;
    auto base=selection(e,t,timed,layer);
    if(base.empty())return {};
    auto keys=corrections(e,layer);
    Prompt best{ref,base};
    if(f==ref)return {best};
    int distance=std::abs(f-ref);
    for(auto& [frame,k]:keys){
        if(frame==f)return {{f,k.dots}};
        if(k.direction==3 || (k.direction==1 && f<frame) || (k.direction==2 && f>frame))continue;
        if((frame<ref)!=(f<ref))continue;
        int d=std::abs(frame-f);
        if(d<=distance || (k.direction==1 && best.frame<frame) || (k.direction==2 && best.frame>frame)){
            distance=d;best={frame,k.dots};
        }
    }
    if(!temporal||!value(e,"follow")){best.frame=f;return {best};}
    int blend=value(e,"blendKeys");
    if(blend && !keys.empty()){
        keys[ref]={0,0,base};
        auto right=keys.upper_bound(f);
        if(right!=keys.end()&&right!=keys.begin()){
            auto left=std::prev(right);
            if(left->second.direction==0 && right->second.direction==0){
                double mix=.5+(2.*f-left->first-right->first)/(2.*std::min(blend,right->first-left->first));
                if(mix>0 && mix<1)return {{left->first,left->second.dots,1-mix},{right->first,right->second.dots,mix}};
            }
        }
    }
    return {best};
}
static Points visibleDots(Effect e,int layer,double t){
    auto v=prompts(e,layer,t,false);
    return v.size()==1 && v.front().frame==int(std::round(t))?v.front().dots:Points{};
}
static void revision(Effect e,const std::shared_ptr<Instance>& state){
    int n=value(e,"selectionRevision");state->previewRevision=-1;
    set(e,"selectionRevision",n==INT_MAX?1:n+1);
}
enum class Edit { Place, Undo, Clear, RemoveKey };
static void editSelection(Effect e,double t,Edit op,double x=0,double y=0,bool viewer=false) {
    auto state=instance(e);
    int layer=selected(e);
    if(get(e,"locked",layer)||state->editing.exchange(true))return;
    struct Guard{Instance& owner;~Guard(){owner.editing=false;}} guard{*state};
    int frame=int(std::round(t)),tool=value(e,"pick");
    auto base=selection(e,t,false,layer);
    bool first=base.empty();
    auto keys=corrections(e,layer);
    bool off=!first && temporal && value(e,"follow") && frame!=get(e,"ref",layer);
    bool correction=off && op!=Edit::Clear;
    auto warn=[&](const char* msg){if(messages&&messages->setPersistentMessage)
        messages->setPersistentMessage(e,kOfxMessageWarning,"MagicLarpPoint","%s",msg);};
    if(op==Edit::RemoveKey && (!off||!keys.count(frame)))return;
    if(op==Edit::Undo && correction && !keys.count(frame))return;
    if(first && op==Edit::Place && (tool==1||tool==2)){
        warn("Start with Add dot on the subject.");return;
    }
    Correction k;
    if(correction){
        if(keys.count(frame))k=keys.at(frame);
        else {
            k.direction=value(e,"propagate");
            std::lock_guard<std::mutex> lock(state->feedback);
            if(state->seedTime[layer]==frame)k.dots=decode(state->seeds[layer]);
            k.autoCount=int(k.dots.size());
        }
    }else k.dots=base;
    auto& points=k.dots;
    const auto beforeEdit=packPoints(points);
    if(op==Edit::Place){
        if(tool==2){
            OfxRectD r{};check(fx->clipGetRegionOfDefinition(clip(e,"Source"),t,&r));
            double w=r.x2-r.x1,h=r.y2-r.y1,best=std::max(12.,std::min(w,h)*.018);
            auto hit=points.end();
            for(auto it=points.begin();it!=points.end();++it){
                auto d=std::hypot((it->x/1e6-x)*w,(it->y/1e6-y)*h);
                if(d<=best){best=d;hit=it;}
            }
            if(hit==points.end())return;
            if(hit-points.begin()<k.autoCount)--k.autoCount;
            points.erase(hit);
        }
        else points.push_back({fraction(x),fraction(y),tool!=1});
    }else if(op==Edit::Clear||op==Edit::RemoveKey)points.clear();
    else if(points.empty())return;
    else points.pop_back();
    if(correction&&points.size()<=size_t(k.autoCount))points.clear();
    if(std::none_of(points.begin(),points.end(),[](Point p){return p.add;})){
        if(op==Edit::Place && tool==1){
            warn("Add a point on the visible subject before excluding this area.");return;
        }
        points.clear();
    }
    {
        std::lock_guard<std::mutex> lock(state->feedback);
        auto& edit=state->edit[layer];edit={};
        const auto& displayed=state->displayed[layer];
        if(!first && op==Edit::Place && tool!=2 && !points.empty() && displayed.time==frame &&
           (displayed.dots==beforeEdit || (correction && !keys.count(frame)))){
            edit=displayed;
            edit.dots=packPoints(points);
        }
    }
    auto ps=paramSet(e);check(params->paramEditBegin(ps,"Magic Larp correction"));
    try{
        if(correction){
            if(points.empty())keys.erase(frame);else keys[frame]=k;
        }else{
            if(temporal && first && !points.empty())set(e,key("ref",layer).c_str(),frame);
            if(points.empty()){keys.clear();saveText(e,key("ink",layer),"");set(e,"pick",0);}
            saveText(e,key("points",layer),packPoints(points));
            if(!layer)set(e,"baseEmpty",points.empty());
        }
        saveText(e,key("corrections",layer),serialize(keys));
        // A project created on an empty secondary slot must not synthesize
        // a legacy centre point when the primary slot is still empty.
        if(layer && !value(e,"active") && textParam(e,"points").empty())set(e,"baseEmpty",1);
        bool active=false;
        for(int i=0;i<slots;i++)active|=!selection(e,t,false,i).empty();
        if(viewer){set(e,"px",int(std::round(x*100)));set(e,"py",int(std::round(y*100)));}
        set(e,"active",active);
        if(!active){set(e,"invert",0);set(e,"baseEmpty",0);}
        set(e,"view",active?2:3);
        revision(e,state);
        if(temporal)showReference(e);
        {std::lock_guard<std::mutex> lock(state->feedback);state->ratings[layer].clear();}
    }catch(...){params->paramEditEnd(ps);throw;}
    params->paramEditEnd(ps);
}
