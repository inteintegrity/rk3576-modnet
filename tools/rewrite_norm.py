"""Equivalent centered-variance InstanceNorm decomposition for FP16 stability."""
from pathlib import Path
import sys
import onnx
from onnx import helper as h, numpy_helper as nh
import numpy as np
import onnxruntime as ort
root=Path(__file__).resolve().parents[1]
model=onnx.load(str(root/'models/modnet.onnx'))
nodes=[]
for n in model.graph.node:
    if n.op_type!='InstanceNormalization':
        nodes.append(n); continue
    prefix=n.name+'/stable'
    eps=next((a.f for a in n.attribute if a.name=='epsilon'),1e-5)
    for suffix,value in [('eps',np.array(eps,np.float32)),('shape',np.array([1,-1,1,1],np.int64))]:
        model.graph.initializer.append(nh.from_array(value,prefix+'/'+suffix))
    def add(op,ins,out,**kw):
        nodes.append(h.make_node(op,ins,[prefix+'/'+out],name=prefix+'/'+out,**kw))
    add('ReduceMean',[n.input[0]],'mean',axes=[2,3],keepdims=1)
    add('Sub',[n.input[0],prefix+'/mean'],'centered')
    add('Mul',[prefix+'/centered']*2,'square')
    add('ReduceMean',[prefix+'/square'],'variance',axes=[2,3],keepdims=1)
    add('Add',[prefix+'/variance',prefix+'/eps'],'var_eps')
    add('Sqrt',[prefix+'/var_eps'],'std')
    add('Div',[prefix+'/centered',prefix+'/std'],'normalized')
    add('Reshape',[n.input[1],prefix+'/shape'],'scale')
    add('Reshape',[n.input[2],prefix+'/shape'],'bias')
    add('Mul',[prefix+'/normalized',prefix+'/scale'],'scaled')
    nodes.append(h.make_node('Add',[prefix+'/scaled',prefix+'/bias'],list(n.output),name=prefix+'/out'))
del model.graph.node[:]
model.graph.node.extend(nodes)
onnx.checker.check_model(model)
path=root/'models/modnet_stable.onnx'
onnx.save(model,str(path))
a=ort.InferenceSession(str(root/'models/modnet.onnx'))
b=ort.InferenceSession(str(path))
import cv2
for index in (0,60,120):
    rgb=cv2.imread(str(root/f'models/input_{index}.png'))[:,:,::-1]
    x=np.ascontiguousarray((rgb.astype(np.float32)/127.5-1).transpose(2,0,1)[None])
    error=np.abs(a.run(None,{'rgb':x})[0]-b.run(None,{'rgb':x})[0])
    print(index,float(error.mean()),float(error.max()))
    assert error.mean()<1e-5 and error.max()<0.001
