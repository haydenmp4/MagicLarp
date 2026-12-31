#pragma once
#include <commdlg.h>
#include <ofxImageEffectExt.h>
#include <atomic>

static std::wstring wide(const char* text) {
    if(!text || !*text) return {};
    int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,text,-1,nullptr,0);
    if(!n) return {};
    std::wstring result(n,L'\0');
    MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,text,-1,result.data(),n);
    result.resize(n-1);
    return result;
}

// Only invoked from a user push-button action. No path is passed to a shell.
static void exportSource(Effect e) {
    auto data=instance(e);
    if(data->exportJob.h && WaitForSingleObject(data->exportJob.h,0)==WAIT_TIMEOUT) {
        MessageBoxW(GetActiveWindow(),L"This clip is already exporting.",L"Magic Larp",MB_OK);
        return;
    }
    data->exportJob.close();
    bool advanced=false;
    for(int i=0;i<slots;i++)
        advanced|=(i&&!selection(e,0,false,i).empty()) || !textParam(e,key("ink",i)).empty()
            || !textParam(e,key("corrections",i)).empty();
    if(advanced){
        MessageBoxW(GetActiveWindow(),L"Use Resolve Deliver for multiple objects, correction frames or painted strokes. Full source export uses one reference and the original file timing.",L"Magic Larp",MB_ICONINFORMATION);
        return;
    }
    auto payload=packPoints(selection(e,0,false));
    if(payload.empty()) {
        MessageBoxW(GetActiveWindow(),L"Use Add to select a subject before exporting.",L"Magic Larp",MB_OK);
        return;
    }
    char* raw=nullptr;
    prop->propGetString(properties(e),kOfxImageEffectPropSrcFilePath,0,&raw);
    auto path=wide(raw);
    wchar_t file[32768]{};
    OPENFILENAMEW dialog{};
    dialog.lStructSize=sizeof(dialog);
    dialog.hwndOwner=GetActiveWindow();
    dialog.lpstrFile=file;
    dialog.nMaxFile=32768;
    dialog.Flags=OFN_NOCHANGEDIR|OFN_FILEMUSTEXIST|OFN_PATHMUSTEXIST;
    if(path.empty() || GetFileAttributesW(path.c_str())==INVALID_FILE_ATTRIBUTES) {
        dialog.lpstrTitle=L"Resolve did not provide a source path. Choose this clip's original movie or photo";
        if(!GetOpenFileNameW(&dialog)) return;
        path=file;
    }
    wcscpy_s(file,L"Magic Larp");
    dialog.lpstrTitle=L"Export full original file - enter a name without extension (video MOV, still PNG)";
    dialog.Flags=OFN_NOCHANGEDIR|OFN_PATHMUSTEXIST;
    if(!GetSaveFileNameW(&dialog)) return;
    std::wstring base=file;
    if(base.size()>4 && (!_wcsicmp(base.c_str()+base.size()-4,L".png") ||
                         !_wcsicmp(base.c_str()+base.size()-4,L".mov"))) base.resize(base.size()-4);
    if(path.find(L'"')!=std::wstring::npos || base.find(L'"')!=std::wstring::npos) return;
    int ref=value(e,"sourceRef");
    if(ref<0) ref=std::max(0,data->sourceFrame.load());
    auto notice=L"Export the full original file with this selection?\n\n"+path+
        L"\n\nThis excludes timeline trims, transforms and other effects. Movie reference (zero-based): "+
        std::to_wstring(ref)+L". A completion message will appear when ready.";
    if(MessageBoxW(dialog.hwndOwner,notice.c_str(),L"Magic Larp",MB_OKCANCEL)!=IDOK) return;
    wchar_t local[MAX_PATH]{};
    if(FAILED(SHGetFolderPathW(nullptr,CSIDL_LOCAL_APPDATA,nullptr,0,local))) return;
    auto root=std::wstring(local)+L"\\MaskFlow";
    auto python=root+L"\\venv\\Scripts\\python.exe";
    auto dir=root+L"\\resolve";
    std::wstring cmd=L"\""+python+L"\" -E -s -m app.ofx_export \""+path+L"\" \""+base+L"\"";
    for(int arg:{ref,value(e,"x"),value(e,"y"),value(e,"exclude")?value(e,"nx"):-1,
                 value(e,"ny"),value(e,"aiModel")==5 && value(e,"quality")==3?768:engineCode(value(e,"quality"),value(e,"aiModel")),value(e,"grow"),value(e,"feather"),
                 value(e,"invert"),int(value(e,"view")==1),value(e,"cleanup"),value(e,"tolerance"),value(e,"tinyHoles"),value(e,"holes")}) cmd+=L" "+std::to_wstring(arg);
    // Keep arbitrary point counts out of the Windows command line. The worker
    // consumes and removes its private snapshot, independent of further edits.
    wchar_t temp[MAX_PATH]{};
    if(!GetTempFileNameW(root.c_str(),L"MLP",0,temp)) {
        MessageBoxW(dialog.hwndOwner,L"Could not prepare point data.",L"Magic Larp",MB_ICONERROR);
        return;
    }
    Handle job;
    job.h=CreateFileW(temp,GENERIC_WRITE,0,nullptr,TRUNCATE_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    DWORD written=0;
    bool ok=job.h!=INVALID_HANDLE_VALUE && WriteFile(job.h,payload.data(),DWORD(payload.size()),&written,nullptr)
            && written==payload.size();
    job.close();
    if(!ok) {
        DeleteFileW(temp);
        MessageBoxW(dialog.hwndOwner,L"Could not save point data.",L"Magic Larp",MB_ICONERROR);
        return;
    }
    std::wstring filename=temp;
    cmd+=L" "+filename.substr(filename.find_last_of(L"\\/")+1);
    PROCESS_INFORMATION pi{};
    STARTUPINFOW si{};
    si.cb=sizeof(si);
    if(!CreateProcessW(python.c_str(),cmd.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,
                       nullptr,dir.c_str(),&si,&pi)) {
        DeleteFileW(temp);
        MessageBoxW(dialog.hwndOwner,L"Could not start local export. Run setup.bat.",L"Magic Larp",MB_ICONERROR);
        return;
    }
    CloseHandle(pi.hThread);
    data->exportJob.h=pi.hProcess;
}
