#pragma once
// Only immutable packed alpha and identifiers cross render/instance boundaries.
// Never keep host images, clip handles or device pointers here.
#include "Freeze.h"
namespace ml {
struct Playback {
    std::mutex mutex;
    std::string signature;
    Reel recent;
    snapshot::Overflow overflow;
    bool incomplete=false;
    size_t bytes=0;
    void reset(){
        recent.clear();overflow.clear();incomplete=false;bytes=0;signature.clear();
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
        if(recent.size()+overflow.slots.size()>snapshot::maxFrames){
            size_t unique=recent.size()+overflow.slots.size();
            for(auto& r:recent)unique-=overflow.slots.count(r.first);
            if(unique>snapshot::maxFrames)incomplete=true;
        }
        while(bytes>budget || recent.size()>snapshot::maxFrames){
            auto drop=recent.begin();
            if(drop->first==frame && recent.size()>1)drop=std::prev(recent.end());
            if(!incomplete){
                try{incomplete=!overflow.put(drop->first,drop->second);}
                catch(...){incomplete=true;}
            }
            bytes-=drop->second.alpha->capacity();
            recent.erase(drop);
        }
    }
};
class PageCache {
    std::mutex mutex;
    // Host image IDs are meaningful only within this host process.
    std::unordered_map<std::string,std::string> hashes;
    // Only indices and a bounded set of hot frames are kept in RAM.
    using HotKey=std::pair<std::string,int>;
    std::map<std::string,std::shared_ptr<snapshot::Index>> indices;
    std::map<HotKey,ReadyFrame> hot;
    std::list<HotKey> order;
    size_t total=0;
    size_t budget=size_t(setting("MAGICLARP_FREEZE_MB",128,0,1024))<<20;
    std::shared_ptr<snapshot::Index> index(const std::string& token){
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto pos=indices.find(token);
            if(pos!=indices.end())return pos->second;
        }
        auto loaded=snapshot::open(token);
        if(loaded){
            std::lock_guard<std::mutex> lock(mutex);
            if(indices.size()>=16)indices.erase(indices.begin());
            indices[token]=loaded;
        }
        return loaded;
    }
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
    size_t count(const std::string& token,const std::string& key) noexcept {
        try{
            auto saved=index(token);
            if(saved && saved->key==key)return saved->entries.size();
        }catch(...){}
        return 0;
    }
    std::string freeze(Playback& p,const std::string& key,const std::string& previous,size_t& count){
        try{
            auto prior=index(previous);
            std::lock_guard<std::mutex> guard(p.mutex);
            if(!budget)return {};
            if(p.signature!=key || (p.recent.empty() && p.overflow.slots.empty())){
                if(prior && prior->key==key){count=prior->entries.size();return previous;}
                return {};
            }
            if(p.incomplete)return {};
            // Commit the packed reel before changing the project parameter.
            // No global page lock is held during file IO.
            auto token=snapshot::save(key,p.recent,p.overflow,prior.get(),count);
            if(!token.empty())p.reset();
            return token;
        }catch(...){return {};}
    }
    ReadyFrame get(const std::string& token,const std::string& key,int frame) noexcept {
        try{
            if(!budget || !snapshot::validId(token))return {};
            auto saved=index(token);
            if(!saved || saved->key!=key || !saved->entries.count(frame))return {};
            HotKey id{token,frame};
            {
                std::lock_guard<std::mutex> guard(mutex);
                auto pos=hot.find(id);
                if(pos!=hot.end())return pos->second;
            }
            auto item=snapshot::read(*saved,frame);
            if(!item.alpha || item.alpha->capacity()>budget)return item;
            std::lock_guard<std::mutex> guard(mutex);
            if(hot.count(id))return item;
            while(!order.empty() && (total+item.alpha->capacity()>budget || order.size()>=12000)){
                auto pos=hot.find(order.front());
                total-=pos->second.alpha->capacity();
                hot.erase(pos);
                order.pop_front();
            }
            hot.emplace(id,item);
            order.push_back(id);
            total+=item.alpha->capacity();
            return item;
        }catch(...){return {};}
    }
    void purge(){
        std::lock_guard<std::mutex> guard(mutex);
        hashes.clear();indices.clear();hot.clear();order.clear();total=0;
    }
};
inline PageCache& pages(){static PageCache cache;return cache;}
}
