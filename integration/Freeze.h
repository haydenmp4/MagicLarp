#pragma once
#include <array>
#include <fstream>
#include <map>
#include <set>
#include <list>

// Frozen masks belong to saved projects. Keep them separate from the
// evictable prediction cache. Never use a path supplied by a project.
namespace ml {
using Packed=std::shared_ptr<const Bytes>;
struct ReadyFrame { Packed alpha; int width=0,height=0; };
using Reel=std::map<int,ReadyFrame>;

namespace snapshot {
constexpr size_t maxFrames=12000;
constexpr uint64_t maxBytes=uint64_t(4)<<30;
inline fs::path directory(bool create){
    auto root=home();
    if(root.empty())return {};
    auto dir=root/L"frozen-v1";
    if(create)fs::create_directories(dir);
    if(GetFileAttributesW(dir.c_str())&FILE_ATTRIBUTE_REPARSE_POINT)return {};
    return dir;
}
inline bool validId(const std::string& id){
    return id.size()==64 && id.find_first_not_of("0123456789abcdef")==std::string::npos;
}
inline fs::path temporary(const fs::path& dir){
    std::array<unsigned char,16> random{};
    if(BCryptGenRandom(nullptr,random.data(),ULONG(random.size()),BCRYPT_USE_SYSTEM_PREFERRED_RNG)<0)
        throw std::runtime_error("Cannot allocate a snapshot file");
    return dir/(digest(random.data(),random.size())+".pending");
}
// Win64, little endian. Index bytes and frame digests are bound to freezeId.
struct Record {
    uint64_t offset;
    int32_t frame;
    uint32_t width,height,length;
    char checksum[64];
};
static_assert(sizeof(Record)==88);
struct Index {
    fs::path path;
    std::map<int,Record> entries;
    std::string key;
};
inline std::shared_ptr<Index> open(const std::string& id){
    if(!validId(id))return {};
    auto dir=directory(false);
    if(dir.empty())return {};
    auto path=dir/(id+".mlf");
    if(GetFileAttributesW(path.c_str())&FILE_ATTRIBUTE_REPARSE_POINT)return {};
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f)return {};
    auto end=std::streamoff(f.tellg());
    if(end<4 || uint64_t(end)>maxBytes+maxFrames*sizeof(Record)+128)return {};
    uint32_t count=0;
    if(!f.seekg(end-4).read(reinterpret_cast<char*>(&count),4) || !count || count>maxFrames)return {};
    size_t length=4+64+count*sizeof(Record);
    auto start=end-4-std::streamoff(length);
    if(start<=0)return {};
    std::string table(length,'\0');
    if(!f.seekg(start).read(table.data(),length) || table.compare(0,4,"MLF1") || hash(table)!=id)return {};
    auto index=std::make_shared<Index>();
    index->path=path;
    index->key=table.substr(4,64);
    uint64_t offset=0;
    for(size_t i=0;i<count;++i){
        Record rec{};
        std::memcpy(&rec,table.data()+68+i*sizeof(Record),sizeof(Record));
        if(!rec.width || !rec.height || rec.width>8192 || rec.height>8192 || rec.offset!=offset)return {};
        size_t pixels=size_t(rec.width)*rec.height+1;
        if(!rec.length || rec.length>pixels+pixels/16+1 || !index->entries.emplace(rec.frame,rec).second)return {};
        offset+=rec.length;
    }
    if(offset!=uint64_t(start))return {};
    return index;
}
inline ReadyFrame read(const Index& index,int frame){
    auto pos=index.entries.find(frame);
    if(pos==index.entries.end())return {};
    const auto& rec=pos->second;
    std::ifstream f(index.path,std::ios::binary);
    if(!f)return {};
    auto bytes=std::make_shared<Bytes>(rec.length);
    if(!f.seekg(rec.offset).read(reinterpret_cast<char*>(bytes->data()),rec.length) ||
       std::memcmp(hash(*bytes).data(),rec.checksum,64))return {};
    return {bytes,int(rec.width),int(rec.height)};
}

// Overflow only. Delete the scratch file automatically when the live
// node is released, including on an abnormal host exit.
struct Overflow {
    struct Slot { uint64_t offset; DWORD length; int width,height; };
    Handle file;
    std::map<int,Slot> slots;
    uint64_t used=0;
    void clear(){file.close();slots.clear();used=0;}
    bool seek(uint64_t offset){
        LARGE_INTEGER at{};at.QuadPart=offset;
        return SetFilePointerEx(file.h,at,nullptr,FILE_BEGIN)!=0;
    }
    bool put(int frame,const ReadyFrame& item){
        if(!file.h){
            auto dir=directory(true);
            if(dir.empty())return false;
            file.h=CreateFileW(temporary(dir).c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,CREATE_NEW,
                               FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_DELETE_ON_CLOSE,nullptr);
            if(file.h==INVALID_HANDLE_VALUE){file.close();return false;}
        }
        DWORD size=DWORD(item.alpha->size()),written=0;
        auto prior=slots.find(frame);
        uint64_t at=(prior!=slots.end() && prior->second.length>=size)?prior->second.offset:used;
        if(at+size>maxBytes || !seek(at) ||
           !WriteFile(file.h,item.alpha->data(),size,&written,nullptr) || written!=size)return false;
        slots[frame]={at,size,item.width,item.height};
        used=std::max(used,at+size);
        return true;
    }
    ReadyFrame read(int frame){
        auto it=slots.find(frame);
        if(it==slots.end() || !seek(it->second.offset))return {};
        const auto& slot=it->second;
        auto buf=std::make_shared<Bytes>(slot.length);
        DWORD n=0;
        if(!ReadFile(file.h,buf->data(),slot.length,&n,nullptr)||n!=slot.length)return {};
        return {buf,slot.width,slot.height};
    }
};

struct Pending {
    fs::path path;
    ~Pending(){if(!path.empty())DeleteFileW(path.c_str());}
};
inline std::string save(const std::string& key,const Reel& recent,Overflow& overflow,
                        const Index* prior,size_t& count){
    std::set<int> times;
    if(prior && prior->key==key)for(auto& row:prior->entries)times.insert(row.first);
    for(auto& row:overflow.slots)times.insert(row.first);
    for(auto& row:recent)times.insert(row.first);
    if(times.empty() || times.size()>maxFrames || !validId(key))return {};
    auto dir=directory(true);
    if(dir.empty())return {};
    Pending temp{temporary(dir)};
    std::ofstream file(temp.path,std::ios::binary|std::ios::trunc);
    if(!file)return {};
    std::string table="MLF1"+key;
    uint64_t offset=0;
    for(int frame:times){
        auto it=recent.find(frame);
        ReadyFrame item=it!=recent.end()?it->second:overflow.read(frame);
        if(!item.alpha && prior && prior->key==key)item=read(*prior,frame);
        if(!item.alpha || offset+item.alpha->size()>maxBytes)return {};
        auto& data=*item.alpha;
        Record rec{offset,frame,uint32_t(item.width),uint32_t(item.height),uint32_t(data.size()),{}};
        std::memcpy(rec.checksum,hash(data).data(),64);
        table.append(reinterpret_cast<const char*>(&rec),sizeof(rec));
        if(!file.write(reinterpret_cast<const char*>(data.data()),data.size()))return {};
        offset+=data.size();
    }
    uint32_t rows=uint32_t(times.size());
    file.write(table.data(),table.size()).write(reinterpret_cast<const char*>(&rows),4);
    file.close();
    if(!file)return {};
    auto id=hash(table);
    auto path=dir/(id+".mlf");
    if(!MoveFileExW(temp.path.c_str(),path.c_str(),MOVEFILE_WRITE_THROUGH|MOVEFILE_REPLACE_EXISTING))return {};
    temp.path.clear();
    count=rows;
    return id;
}
}
}
