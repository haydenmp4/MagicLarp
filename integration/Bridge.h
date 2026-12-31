#pragma once
#define NOMINMAX
#include <windows.h>
#include <shlobj.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <string>
#include <stdexcept>
#include <cstdint>
#include <mutex>
#include <atomic>

struct Handle {
    HANDLE h = nullptr;
    Handle() = default;
    Handle(const Handle&) = delete;
    ~Handle() { close(); }
    void close() { if (h && h!=INVALID_HANDLE_VALUE) CloseHandle(h); h=nullptr; }
};

struct Request {
    int32_t w,h,target,size,grow,feather,reference,tracking;
    double x,y,nx,ny;
};
static_assert(sizeof(Request)==64);
struct CancelledRender {};

class Bridge {
    Handle child, input, output;
    // The timer only closes private pipes. EOF lets the worker release SAM.
    // Never call the host from a timer or race a request or node destruction.
    PTP_TIMER idle=nullptr;
    // The launch timer owns no host handles. The last Bridge owner drains
    // callbacks before closing the pipes or allowing the DLL to unload.
    PTP_TIMER launch=nullptr;
    std::atomic<int> requested{0};
    int prepared=0;
    static void CALLBACK launchWorker(PTP_CALLBACK_INSTANCE,void* context,PTP_TIMER) noexcept {
        auto* self=static_cast<Bridge*>(context);
        try {self->prepare();}catch(...){ /* A real render can retry. */ }
    }
    void closeWorker() noexcept {
        prepared=0;
        input.close();
        output.close();
        child.close();
    }
    static void CALLBACK expire(PTP_CALLBACK_INSTANCE,void* context,PTP_TIMER) noexcept {
        static_cast<Bridge*>(context)->closeWorker();
    }
    void disarm() noexcept {
        if(!idle) return;
        SetThreadpoolTimer(idle,nullptr,0,0);
        WaitForThreadpoolTimerCallbacks(idle,TRUE);
    }
    void arm() noexcept {
        if(!child.h) return;
        if(!idle) idle=CreateThreadpoolTimer(expire,this,nullptr);
        if(!idle) return;
        LARGE_INTEGER delay{};
        char seconds[16]{};
        DWORD n=GetEnvironmentVariableA("MAGICLARP_IDLE_SECONDS",seconds,sizeof(seconds));
        int timeout=n && n<sizeof(seconds)?std::clamp(atoi(seconds),15,600):180;
        delay.QuadPart=-10000000LL*timeout;
        FILETIME due{delay.LowPart,DWORD(delay.HighPart)};
        SetThreadpoolTimer(idle,&due,0,0);
    }
    struct RequestScope {
        Bridge& bridge;
        explicit RequestScope(Bridge& b):bridge(b){bridge.disarm();}
        ~RequestScope(){bridge.arm();}
    };
    static void require(bool ok) {
        if (!ok) throw std::runtime_error("Magic Larp inference worker unavailable. Run setup.bat and check ofx.log.");
    }
    void start() {
        wchar_t local[MAX_PATH]{};
        require(SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_LOCAL_APPDATA,nullptr,0,local)));
        std::wstring base = std::wstring(local)+L"\\MaskFlow";
        std::wstring python=base+L"\\venv\\Scripts\\python.exe";
        auto dir=base+L"\\resolve";
        std::wstring cmd=L"\""+python+L"\" -E -s -u -m app.ofx_worker";
        SECURITY_ATTRIBUTES a{sizeof(a),nullptr,TRUE};
        Handle r,w,log;
        require(CreatePipe(&r.h,&input.h,&a,1024*1024)!=0);
        require(CreatePipe(&output.h,&w.h,&a,1024*1024)!=0);
        require(SetHandleInformation(input.h,HANDLE_FLAG_INHERIT,0)!=0);
        require(SetHandleInformation(output.h,HANDLE_FLAG_INHERIT,0)!=0);
        log.h=CreateFileW((base+L"\\ofx.log").c_str(),FILE_APPEND_DATA,FILE_SHARE_READ|FILE_SHARE_WRITE,
                          &a,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
        require(log.h!=INVALID_HANDLE_VALUE);
        STARTUPINFOEXW si{};
        si.StartupInfo.cb=sizeof(si);
        si.StartupInfo.dwFlags=STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput=r.h;
        si.StartupInfo.hStdOutput=w.h;
        si.StartupInfo.hStdError=log.h;
        SIZE_T bytes=0;
        InitializeProcThreadAttributeList(nullptr,1,0,&bytes);
        std::vector<BYTE> mem(bytes);
        si.lpAttributeList=reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(mem.data());
        require(InitializeProcThreadAttributeList(si.lpAttributeList,1,0,&bytes)!=0);
        HANDLE handles[]={r.h,w.h,log.h};
        PROCESS_INFORMATION pi{};
        bool ok=UpdateProcThreadAttribute(si.lpAttributeList,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                         handles,sizeof(handles),nullptr,nullptr)
            && CreateProcessW(python.c_str(),cmd.data(),nullptr,nullptr,TRUE,
                              EXTENDED_STARTUPINFO_PRESENT|CREATE_NO_WINDOW,nullptr,dir.c_str(),
                              &si.StartupInfo,&pi);
        DeleteProcThreadAttributeList(si.lpAttributeList);
        require(ok);
        CloseHandle(pi.hThread);
        child.h=pi.hProcess;
    }
    void send(const void* data, DWORD bytes) {
        DWORD written=0;
        require(WriteFile(input.h,data,bytes,&written,nullptr) && written==bytes);
    }
    Handle pollTimer;
    void read(void* data, DWORD bytes) {
        if(!pollTimer.h) pollTimer.h=CreateWaitableTimerExW(nullptr,nullptr,
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,TIMER_MODIFY_STATE|SYNCHRONIZE);
        auto p=static_cast<unsigned char*>(data);
        ULONGLONG deadline=GetTickCount64()+120000;
        while (bytes) {
            DWORD available=0,n=0;
            require(PeekNamedPipe(output.h,nullptr,0,nullptr,&available,nullptr)!=0);
            if (!available) {
                require(GetTickCount64()<deadline);
                // Avoid rounding each pipe handshake to a full Windows clock tick.
                LARGE_INTEGER delay{};
                delay.QuadPart=-7500;
                if(pollTimer.h && SetWaitableTimer(pollTimer.h,&delay,0,nullptr,nullptr,FALSE))
                    WaitForSingleObject(pollTimer.h,16);
                else Sleep(1);
                continue;
            }
            require(ReadFile(output.h,p,std::min(bytes,available),&n,nullptr) && n);
            bytes-=n;
            p+=n;
        }
    }
public:
    std::timed_mutex gate;
    std::atomic<unsigned> interactive{0};
    struct Queue {
        Bridge& bridge;
        bool priority;
        Queue(Bridge& b,bool p):bridge(b),priority(p){if(priority)++bridge.interactive;}
        void acquired(){if(priority){--bridge.interactive;priority=false;}}
        ~Queue(){acquired();}
    };
private:
    void prepare() {
        std::unique_lock<std::timed_mutex> lock(gate,std::try_to_lock);
        if(!lock.owns_lock())return;
        RequestScope scope(*this);
        try {
            if(child.h && WaitForSingleObject(child.h,0)!=WAIT_TIMEOUT)closeWorker();
            if(!child.h)start();
            const int size=requested.load();
            if(prepared==size || prepared==-1)return;
            // A no-response hint for the private worker. Never touch a frame.
            Request hint{};hint.tracking=-37;hint.size=size;
            send(&hint,sizeof(hint));
            prepared=size;
        } catch(...){closeWorker();}
    }
public:
    Bridge():launch(CreateThreadpoolTimer(launchWorker,this,nullptr)){}
    void schedule(int size,int delayMs=1) noexcept {
        if(!launch)return;
        requested.store(size);
        LARGE_INTEGER delay{};
        delay.QuadPart=-10000LL*delayMs;
        FILETIME due{delay.LowPart,DWORD(delay.HighPart)};
        SetThreadpoolTimer(launch,&due,0,0);
    }
    ~Bridge() {
        if(launch){
            SetThreadpoolTimer(launch,nullptr,0,0);
            WaitForThreadpoolTimerCallbacks(launch,TRUE);
            CloseThreadpoolTimer(launch);
        }
        disarm();
        if(idle) CloseThreadpoolTimer(idle);
        closeWorker();
    }
    void reset() {
        disarm();
        closeWorker();
    }
    template<class Fetch,class Cancel>
    std::vector<unsigned char> run(const Request& req, const std::string& points, Fetch fetch, Cancel cancelled,unsigned char& confidence) {
        if(cancelled()) throw CancelledRender{};
        RequestScope scope(*this);
        try {
            if(child.h && WaitForSingleObject(child.h,0)!=WAIT_TIMEOUT) reset();
            if (!child.h) start();
            prepared=-1; // Never switch a working node's model for speculative work.
            send(&req,sizeof(req));
            send(points.data(),DWORD(points.size()));
            std::vector<unsigned char> alpha(size_t(req.w)*req.h);
            for (;;) {
                char type;
                read(&type,1);
                if(type=='S'){read(&confidence,1);type='M';}
                if (type=='M') {
                    read(alpha.data(),DWORD(alpha.size()));
                    if(cancelled()) throw CancelledRender{};
                    return alpha;
                }
                if(type=='A' && req.x==-5.){
                    if(cancelled()){send("C",1);throw CancelledRender{};}
                    const auto& restored=fetch(INT32_MIN);
                    if(restored.empty()){send("N",1);continue;}
                    require(restored.size()==alpha.size());
                    send("D",1);send(restored.data(),DWORD(restored.size()));
                    continue;
                }
                require(type=='F' || type=='G');
                int32_t delta=0;
                read(&delta,sizeof(delta));
                require(delta>=std::min(0,req.target) && delta<=std::max(0,req.target));
                // New workers accept a cancel token between frame requests.
                // Finish the protocol without killing and reloading SAM for
                // every cancelled scrub. Legacy workers expect raw RGB.
                auto stop=[&](){
                    if(type=='G') send("C",1);
                    else reset();
                    throw CancelledRender{};
                };
                if(cancelled()) stop();
                const auto& pixels=fetch(delta);
                if(cancelled()) stop();
                require(pixels.size()==alpha.size()*3);
                if(type=='G') send("D",1);
                send(pixels.data(),DWORD(pixels.size()));
            }
        } catch (const CancelledRender&) {
            throw;
        } catch (...) {
            reset();
            if(cancelled()) throw CancelledRender{};
            throw;
        }
    }
};
