#pragma once
// Only immutable packed alpha and identifiers cross render/instance boundaries.
// Never keep host images, clip handles or device pointers here.
namespace ml {
using Packed=std::shared_ptr<const Bytes>;
struct ReadyFrame { Packed alpha; int width,height; };
using Reel=std::map<int,ReadyFrame>;
struct Playback {
    std::mutex mutex;
    std::string signature;
    Reel recent;
    size_t bytes=0;
    void reset(){
        recent.clear();bytes=0;signature.clear();
    }
    void remember(const std::string& key,int frame,ReadyFrame item,size_t budget){
        std::lock_guard<std::mutex> g(mutex);
        if(signature!=key){reset();signature=key;}
        auto prior=recent.find(frame);
        if(prior!=recent.end()){
            bytes-=prior->second.alpha->capacity();
            recent.erase(prior);
        }
        bytes+=item.alpha->capacity();
        recent.emplace(frame,std::move(item));
        while(bytes>budget || recent.size()>12000){
            auto drop=recent.begin();
            if(drop->first==frame && recent.size()>1)drop=std::prev(recent.end());
            bytes-=drop->second.alpha->capacity();
            recent.erase(drop);
        }
    }
};
class PageCache {
    std::mutex mutex;
    // Host image IDs are meaningful only within this host process.
    std::unordered_map<std::string,std::string> hashes;
    struct Snapshot { std::string key; Reel frames; size_t bytes; };
    std::map<std::string,Snapshot> frozen;
    size_t total=0;
    unsigned long long sequence=0;
public:
    std::string lookup(const std::string& uid){
        if(uid.empty())return {};
        std::lock_guard<std::mutex> guard(mutex);
        auto it=hashes.find(uid);
        return it==hashes.end()?std::string{}:it->second;
    }
    void note(const std::string& uid,const std::string& content){
        if(uid.empty())return;
        std::lock_guard<std::mutex> guard(mutex);
        if(hashes.size()>=32768)hashes.clear();
        hashes[uid]=content;
    }
    std::string freeze(Playback& p,const std::string& key,size_t& count){
        std::scoped_lock guard(mutex,p.mutex);
        size_t limit=size_t(setting("MAGICLARP_FREEZE_MB",128,0,1024))<<20;
        if(p.signature!=key || p.recent.empty() || total+p.bytes>limit || frozen.size()>=64)return {};
        auto token=hash(std::to_string(GetCurrentProcessId())+"/"+std::to_string(GetTickCount64())+"/"+std::to_string(++sequence));
        count=p.recent.size();
        frozen.emplace(token,Snapshot{key,p.recent,p.bytes});
        total+=p.bytes;
        return token;
    }
    void thaw(const std::string& token){
        std::lock_guard<std::mutex> guard(mutex);
        auto pos=frozen.find(token);
        if(pos!=frozen.end()){total-=pos->second.bytes;frozen.erase(pos);}
    }
    ReadyFrame get(const std::string& token,const std::string& key,int frame){
        std::lock_guard<std::mutex> guard(mutex);
        auto pos=frozen.find(token);
        if(pos==frozen.end()||pos->second.key!=key)return {};
        auto it=pos->second.frames.find(frame);
        return it==pos->second.frames.end()?ReadyFrame{}:it->second;
    }
    void purge(){
        std::lock_guard<std::mutex> guard(mutex);
        hashes.clear();frozen.clear();total=0;
    }
};
inline PageCache& pages(){static PageCache cache;return cache;}
}
