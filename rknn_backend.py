"""Minimal real RKNN C API binding, using vendor/rknn_api.h ABI (aarch64).

Direct C API avoids Lite2's device-tree discovery requirement in containers.
Only the mapped /dev/dri NPU device and the genuine librknnrt.so are needed.
"""
import ctypes as C
import json
from pathlib import Path
import numpy as np

class Input(C.Structure):
    _fields_=[('index',C.c_uint32),('buf',C.c_void_p),('size',C.c_uint32),
              ('pass_through',C.c_uint8),('type',C.c_int),('fmt',C.c_int)]
class Output(C.Structure):
    _fields_=[('want_float',C.c_uint8),('is_prealloc',C.c_uint8),('index',C.c_uint32),
              ('buf',C.c_void_p),('size',C.c_uint32)]
class Attr(C.Structure):
    _fields_=[('index',C.c_uint32),('n_dims',C.c_uint32),('dims',C.c_uint32*16),
              ('name',C.c_char*256),('n_elems',C.c_uint32),('size',C.c_uint32),
              ('fmt',C.c_int),('type',C.c_int),('qnt_type',C.c_int),('fl',C.c_int8),
              ('zp',C.c_int32),('scale',C.c_float),('w_stride',C.c_uint32),
              ('size_with_stride',C.c_uint32),('pass_through',C.c_uint8),('h_stride',C.c_uint32)]
class Version(C.Structure):
    _fields_=[('api',C.c_char*256),('driver',C.c_char*256)]

class RKNNRuntime:
    def __init__(self, model):
        self.lib=C.CDLL('/usr/lib/librknnrt.so')
        ctx=C.c_uint64
        specs={'rknn_init':[C.POINTER(ctx),C.c_void_p,C.c_uint32,C.c_uint32,C.c_void_p],
               'rknn_destroy':[ctx], 'rknn_query':[ctx,C.c_int,C.c_void_p,C.c_uint32],
               'rknn_inputs_set':[ctx,C.c_uint32,C.POINTER(Input)],
               'rknn_run':[ctx,C.c_void_p],
               'rknn_outputs_get':[ctx,C.c_uint32,C.POINTER(Output),C.c_void_p],
               'rknn_outputs_release':[ctx,C.c_uint32,C.POINTER(Output)]}
        for name,args in specs.items():
            fn=getattr(self.lib,name)
            fn.argtypes=args
            fn.restype=C.c_int
        self.ctx=ctx(0)
        blob=C.create_string_buffer(Path(model).read_bytes())
        self.check(self.lib.rknn_init(C.byref(self.ctx),blob,len(blob)-1,0,None),'init')
        try:
            counts=(C.c_uint32*2)()
            self.query(0,counts)
            if list(counts)!=[1,1]: raise RuntimeError(f'Expected one input/output, got {list(counts)}')
            self.input=Attr();self.output=Attr()
            self.query(1,self.input);self.query(2,self.output)
            dims=list(self.input.dims)[:self.input.n_dims]
            self.height,self.width=(dims[2],dims[3]) if self.input.fmt==0 else (dims[1],dims[2])
            if self.output.n_elems != self.height*self.width:
                raise RuntimeError('Unexpected MODNet output tensor size')
            v=Version(); self.query(5,v)
            self.version={'runtime':v.api.decode(),'driver':v.driver.decode(),
                          'input_dims':dims,'input_format':self.input.fmt,
                          'output_elements':self.output.n_elems}
            print(json.dumps(self.version),flush=True)
        except BaseException:
            self.close()
            raise
    @staticmethod
    def check(code,stage):
        if code!=0: raise RuntimeError(f'RKNN {stage} failed: {code}')
    def query(self,kind,obj):
        self.check(self.lib.rknn_query(self.ctx,kind,C.byref(obj),C.sizeof(obj)),'query')
    def infer_rgb(self,rgb):
        x=np.ascontiguousarray(rgb,dtype=np.uint8)
        if x.shape!=(self.height,self.width,3): raise ValueError('Wrong RGB input shape')
        item=Input(0,x.ctypes.data,x.nbytes,0,3,1) # UINT8=3, NHWC=1, preprocessing enabled
        self.check(self.lib.rknn_inputs_set(self.ctx,1,C.byref(item)),'inputs_set')
        self.check(self.lib.rknn_run(self.ctx,None),'run')
        out=Output(1,0,0,None,0)
        self.check(self.lib.rknn_outputs_get(self.ctx,1,C.byref(out),None),'outputs_get')
        try:
            if out.size != self.output.n_elems*4: raise RuntimeError('Unexpected float output size')
            return np.ctypeslib.as_array(C.cast(out.buf,C.POINTER(C.c_float)),
                                        shape=(self.height,self.width)).copy()
        finally:
            self.check(self.lib.rknn_outputs_release(self.ctx,1,C.byref(out)),'outputs_release')
    def close(self):
        if self.ctx.value:
            self.lib.rknn_destroy(self.ctx)
            self.ctx.value=0

