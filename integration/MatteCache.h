#pragma once
#include <list>
#include <emmintrin.h>

// Cache final alpha only, never RGB. Source changes and host memory purges
// discard it. Different views and inversion can reuse the same alpha.
class MatteCache {
    using Bytes=std::vector<unsigned char>;
    using Shared=std::shared_ptr<const Bytes>;
    using List=std::list<std::pair<int,Shared>>;
    List entries;
    struct Location { std::string id; List::iterator it; };
    std::unordered_map<int,Location> ids;
    std::string selection;
    Request key{};
    int width=0,height=0;
    size_t budget=0;
    size_t used=0;
public:
    void quota(size_t n){
        budget=n;
        while(used>n && !entries.empty()){
            ids.erase(entries.back().first);used-=entries.back().second->capacity();entries.pop_back();
        }
    }
    void clear(){entries.clear();ids.clear();selection.clear();used=0;}
    bool changed(int frame,const std::string& id) const{
        auto it=ids.find(frame);
        return !id.empty() && it!=ids.end() && it->second.id!=id;
    }
    Shared find(const Request& req,const std::string& points,int w,int h) {
        if(key.tracking!=req.tracking || width!=w || height!=h || key.reference!=req.reference ||
           key.size!=req.size || key.nx!=req.nx || key.ny!=req.ny || key.grow!=req.grow ||
           key.feather!=req.feather || points!=selection) {
            clear();
            key=req;width=w;height=h;selection=points;
            return nullptr;
        }
        auto pos=ids.find(req.target);
        if(pos!=ids.end()){
            entries.splice(entries.begin(),entries,pos->second.it);
            return entries.front().second;
        }
        return nullptr;
    }
    // Each tag covers 1..64 blocks of 16 bytes. Uniform blocks need no payload.
    static Bytes compress(const Bytes& alpha) {
        Bytes packed;
        size_t i=0,tag=0;
        const auto zero=_mm_setzero_si128(),ones=_mm_set1_epi8(-1);
        for(;i+16<=alpha.size();i+=16) {
            auto block=_mm_loadu_si128(reinterpret_cast<const __m128i*>(alpha.data()+i));
            int kind=_mm_movemask_epi8(_mm_cmpeq_epi8(block,zero))==65535?0:
                     _mm_movemask_epi8(_mm_cmpeq_epi8(block,ones))==65535?64:128;
            if(i && (packed[tag]&192)==kind && (packed[tag]&63)!=63) ++packed[tag];
            else {tag=packed.size();packed.push_back(static_cast<unsigned char>(kind));}
            if(kind==128) {
                size_t n=packed.size();packed.resize(n+16);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(packed.data()+n),block);
            }

        }
        packed.insert(packed.end(),alpha.begin()+i,alpha.end());
        return packed;
    }
    void store(int frame,Shared packed,const std::string& id) {
        if(packed->capacity()>budget) return;
        auto old=ids.find(frame);
        if(old!=ids.end()){
            used-=old->second.it->second->capacity();
            entries.erase(old->second.it);ids.erase(old);
        }
        while(entries.size()>=4096 || used+packed->capacity()>budget) {
            ids.erase(entries.back().first);used-=entries.back().second->capacity(); entries.pop_back();
        }
        used+=packed->capacity();
        entries.emplace_front(frame,std::move(packed));
        ids.emplace(frame,Location{id,entries.begin()});
    }
    static bool unpack(const Bytes& packed,Bytes& dst,size_t n) {
        dst.resize(n);
        return unpackTo(packed,dst.data(),n);
    }
    static bool unpackTo(const Bytes& packed,unsigned char* dst,size_t n) {
        if(packed.empty())return false;
        auto p=packed.data();
        size_t i=0;
        auto end=p+packed.size();
        while(i+16<=n) {
            if(p==end)return false;
            unsigned tag=*p++;
            size_t len=((tag&63)+1)*16;
            if(len>n-i || tag>=192 || ((tag&128) && size_t(end-p)<len)) return false;
            if(tag&128) {std::memcpy(dst+i,p,len);p+=len;}
            else std::memset(dst+i,tag&64?255:0,len);
            i+=len;
        }
        if(size_t(end-p)!=n-i)return false;
        if(i<n) std::memcpy(dst+i,p,n-i);
        return true;
    }
};

static std::vector<unsigned char> expandAlpha(const std::vector<unsigned char>& mask,int pw,int ph,int w,int h) {
    struct Axis {int a,b,f;};
    auto sample=[](int index,int srcSize,int dstSize) {
        double pos=std::clamp((index+.5)*srcSize/dstSize-.5,0.,double(srcSize-1));
        return Axis{int(pos),std::min(int(pos)+1,srcSize-1),int((pos-int(pos))*256+.5)};
    };
    std::vector<Axis> xs(w);
    for(int x=0;x<w;++x) xs[x]=sample(x,pw,w);
    std::vector<unsigned char> result(size_t(w)*h);
    for(int y=0;y<h;++y) {
        auto v=sample(y,ph,h);
        const auto a=mask.data()+v.a*pw,b=mask.data()+v.b*pw;
        for(int x=0;x<w;++x){
            auto u=xs[x];
            // Skip interpolation for flat interiors and background.
            if(x+16<=w && xs[x+15].b-u.a<16 && u.a+16<=pw) {
                auto fill=_mm_set1_epi8(static_cast<char>(a[u.a]));
                auto r0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(a+u.a));
                auto r1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(b+u.a));
                if(_mm_movemask_epi8(_mm_and_si128(_mm_cmpeq_epi8(r0,fill),_mm_cmpeq_epi8(r1,fill)))==65535) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(result.data()+size_t(y)*w+x),fill);
                    x+=15;
                    continue;
                }
            }
            int top=a[u.a]*(256-u.f)+a[u.b]*u.f;
            int bottom=b[u.a]*(256-u.f)+b[u.b]*u.f;
            result[size_t(y)*w+x]=static_cast<unsigned char>((top*(256-v.f)+bottom*v.f+32768)>>16);
        }
    }
    return result;
}

