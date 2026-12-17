from pathlib import Path
import ctypes as c
import os
import numpy as np
from thermal_guard import gpu_guard

folder=Path(__file__).resolve().parent
libdir=folder.parent/'.gpu-optimization/nvidia/cuda_nvrtc/bin'
dllpath=os.add_dll_directory(str(libdir))
builtins=c.WinDLL(str(libdir/'nvrtc-builtins64_118.dll'))
rtc=c.WinDLL(str(libdir/'nvrtc64_112_0.dll'))
drv=c.WinDLL('nvcuda.dll')
ptr=c.c_void_p
size=c.c_size_t
def check(status):
    if status:
        label=c.c_char_p()
        drv.cuGetErrorString(status,c.byref(label))
        raise RuntimeError(status,label.value)
def compile_kernel(path,name):
    program=ptr()
    assert rtc.nvrtcCreateProgram(c.byref(program),path.read_bytes(),b'packing.cu',0,None,None)==0
    opts=[b'--gpu-architecture=compute_52',b'--use_fast_math',b'--std=c++14']
    status=rtc.nvrtcCompileProgram(program,len(opts),(c.c_char_p*len(opts))(*opts))
    count=size()
    rtc.nvrtcGetProgramLogSize(program,c.byref(count))
    log=c.create_string_buffer(count.value)
    rtc.nvrtcGetProgramLog(program,log)
    if status:raise RuntimeError(log.value)
    assert rtc.nvrtcGetPTXSize(program,c.byref(count))==0
    code=c.create_string_buffer(count.value)
    assert rtc.nvrtcGetPTX(program,code)==0
    rtc.nvrtcDestroyProgram(c.byref(program))
    module=ptr()
    check(drv.cuModuleLoadData(c.byref(module),code))
    func=ptr()
    check(drv.cuModuleGetFunction(c.byref(func),module,name.encode()))
    return func

def upload(array):
    assert array.flags.c_contiguous
    dev=ptr()
    gpu_guard.check(array.nbytes)
    check(drv.cuMemAlloc_v2(c.byref(dev),size(array.nbytes)))
    check(drv.cuMemcpyHtoD_v2(dev,ptr(array.ctypes.data),size(array.nbytes)))
    return dev

def download(dev,array):
    check(drv.cuMemcpyDtoH_v2(ptr(array.ctypes.data),dev,size(array.nbytes)))

def launch(kernel,batches,threads,*args):
    params=(ptr*len(args))(*(c.addressof(arg) for arg in args))
    gpu_guard.check()
    check(drv.cuLaunchKernel(kernel,batches,1,1,threads,1,1,0,None,params,None))
    check(drv.cuCtxSynchronize())

gpu_guard.check(512 * 1024 * 1024)  # context headroom
check(drv.cuInit(0))
context=ptr()
check(drv.cuCtxCreate_v2(c.byref(context),0,0))

