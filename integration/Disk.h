#pragma once
#include <bcrypt.h>
#include <array>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <atomic>
#pragma comment(lib,"bcrypt.lib")
namespace ml {
using Bytes=std::vector<unsigned char>;
namespace fs=std::filesystem;
inline int setting(const char* name,int fallback,int low,int high){
    char s[32]{};
    auto n=GetEnvironmentVariableA(name,s,sizeof(s));
    return n && n<sizeof(s)?std::clamp(atoi(s),low,high):fallback;
}
inline std::string digest(const void* data,size_t n) {
    unsigned char sum[32];
    if(BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,(PUCHAR)data,ULONG(n),sum,sizeof(sum))<0)
        throw std::runtime_error("Cannot identify cache content");
    static constexpr char hex[]="0123456789abcdef";
    std::string s;
    for(auto b:sum){s+=hex[b>>4];s+=hex[b&15];}
    return s;
}
inline std::string hash(const std::string& s){return digest(s.data(),s.size());}
inline std::string hash(const Bytes& b){return digest(b.data(),b.size());}
inline fs::path home(){
    wchar_t local[MAX_PATH]{};
    if(FAILED(SHGetFolderPathW(nullptr,CSIDL_LOCAL_APPDATA,nullptr,0,local))) return {};
    return fs::path(local)/L"MaskFlow";
}
inline bool stats(){static bool enabled=setting("MAGICLARP_PROFILE",0,0,1)!=0;return enabled;}
struct Profile {
    using Clock=std::chrono::steady_clock;
    Clock::time_point last=Clock::now();
    double stage[7]{};
    int hit=0, cuda=0;
    void mark(int i){
        auto now=Clock::now();
        stage[i]+=std::chrono::duration<double,std::milli>(now-last).count();last=now;
    }
    ~Profile(){
        if(!stats())return;
        try{
            static std::mutex log;
            std::lock_guard<std::mutex> g(log);
            std::ofstream f(home()/L"render-times.csv",std::ios::app);
            f<<GetCurrentProcessId()<<','<<cuda<<','<<hit;
            for(double v:stage) f<<','<<v;
            f<<'\n';
        }catch(...){}
    }
};
// All cache content is rebuildable. Treat unreadable or incomplete records as misses.
class Disk {
    size_t limit=size_t(setting("MAGICLARP_DISK_MB",2048,0,65536))<<20;
    fs::path dir;
    size_t bytes=0;
    bool scanned=false;
    std::mutex mutex;
    void prune(size_t incoming){
        struct Item {fs::path p;fs::file_time_type modified;size_t size;};
        std::vector<Item> old;
        bytes=0;
        for(auto& f:fs::directory_iterator(dir)){
            auto name=f.path().filename().string();
            if(name.size()!=68 || name.substr(64)!=".mlc" || name.find_first_not_of("abcdef0123456789")!=64 ||
               f.is_symlink() || !f.is_regular_file()) continue;
            old.push_back({f.path(),f.last_write_time(),size_t(f.file_size())});
            bytes+=old.back().size;
        }
        scanned=true;
        if(bytes+incoming<=limit)return;
        std::sort(old.begin(),old.end(),[](auto& a,auto& b){return a.modified<b.modified;});
        for(auto& f:old){
            std::error_code ec;
            if(fs::remove(f.p,ec))bytes-=f.size;
            if(bytes+incoming<=limit*9/10)break;
        }
    }
public:
    Disk(){
        try{
            auto base=home();
            if(!limit || base.empty()){limit=0;return;}
            dir=base/L"mattes-v2";
            fs::create_directories(dir);
            if(GetFileAttributesW(dir.c_str())&FILE_ATTRIBUTE_REPARSE_POINT) limit=0;
        }catch(...){limit=0;}
    }
    bool enabled()const{return limit!=0;}
    Bytes get(const std::string& id,size_t pixels){
        if(!limit||id.empty())return {};
        try{
            std::ifstream f(dir/(id+".mlc"),std::ios::binary|std::ios::ate);
            if(!f)return {};
            auto n=std::streamoff(f.tellg());
            if(n<=64 || n>std::streamoff(pixels+pixels/16+80))return {};
            std::string check(64,' ');
            Bytes data(size_t(n-64));
            if(f.seekg(0).read(check.data(),64).read((char*)data.data(),n-64) && hash(id+hash(data))==check)
                return data;
        }catch(...){}
        return {};
    }
    void put(const std::string& id,const Bytes& data){
        if(!limit||id.empty()||data.empty()||data.size()+64>limit)return;
        try{
            std::lock_guard<std::mutex> g(mutex);
            auto path=dir/(id+".mlc");
            auto temp=dir/(std::to_string(GetCurrentProcessId())+".pending");
            if(!scanned || bytes+data.size()+64>limit)prune(data.size()+64);
            if(bytes+data.size()+64>limit)return;
            std::ofstream f(temp,std::ios::binary|std::ios::trunc);
            if(!f)return;
            f<<hash(id+hash(data));
            f.write((const char*)data.data(),data.size());f.close();
            if(f && MoveFileExW(temp.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING))
                bytes+=data.size()+64;
            else DeleteFileW(temp.c_str());
        }catch(...){}
    }
};
inline Disk& disk(){static Disk d;return d;}
}
