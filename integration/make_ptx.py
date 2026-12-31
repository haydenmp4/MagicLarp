"""Build embedded PTX with the pinned CUDA wheel. No runtime JIT compiler dependency."""
import ctypes as c,sys,os
from pathlib import Path
lib=Path(sys.prefix)/'Lib/site-packages/torch/lib'
os.environ["PATH"]=str(lib)+os.pathsep+os.environ["PATH"]
dll=os.add_dll_directory(str(lib))
rtc=c.CDLL(str(lib/'nvrtc64_120_0.dll'))
here=Path(__file__).parent
p=c.c_void_p()
assert rtc.nvrtcCreateProgram(c.byref(p),b'\n'.join((here/name).read_bytes() for name in ('EdgeAA.h','Spill.h','kernels.cu')),b'kernels.cu',0,None,None)==0
options=(c.c_char_p*2)(b'--gpu-architecture=compute_75',b'--std=c++17')
rc=rtc.nvrtcCompileProgram(p,2,options)
size=c.c_size_t()
def read(kind):
    assert getattr(rtc,'nvrtcGet'+kind+'Size')(p,c.byref(size))==0
    data=c.create_string_buffer(size.value)
    assert getattr(rtc,'nvrtcGet'+kind)(p,data)==0
    return data.value
if rc:
    raise RuntimeError(read('ProgramLog'))
ptx=read('PTX').decode()
(here/'Kernels.inc').write_bytes(('\n'.join('R"ml('+ptx[i:i+12000]+')ml"' for i in range(0,len(ptx),12000))).encode())
print('PTX bytes',len(ptx))
