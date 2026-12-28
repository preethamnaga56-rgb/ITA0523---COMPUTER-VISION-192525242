"""512-value features from an ImageNet-pretrained ResNet-18 (timm weights), no PyTorch needed."""
import pickle
import numpy as np, onnx, onnxruntime as ort
from onnx import helper as H, numpy_helper as N

def load_weights(path):
    """Read a legacy-format .pth checkpoint without PyTorch."""
    f, store = open(path, 'rb'), {}
    class Ref:                                   # one tensor, filled after its storage is read
        def __init__(self, key, off, size): self.key, self.off, self.size = key, off, size
    class U(pickle.Unpickler):
        def persistent_load(self, p):
            store[p[2]] = np.int64 if 'Long' in str(p[1]) else np.float32
            return p[2]
        def find_class(self, m, n):
            if n.startswith('_rebuild_tensor'): return lambda k, off, size, *a: Ref(k, off, size)
            if n.endswith('Storage'): return n
            return super().find_class(m, n)
    for _ in range(3): pickle.load(f)            # magic number, protocol, system info
    d = U(f).load()
    data = {}
    for k in pickle.load(f):
        n = int(np.frombuffer(f.read(8), np.int64)[0])
        data[k] = np.frombuffer(f.read(n * np.dtype(store[k]).itemsize), store[k])
    d = d.get('state_dict', d)
    return {k: data[t.key][t.off:t.off+int(np.prod(t.size))].reshape(t.size) for k, t in d.items()}

def build(path):
    w, nodes, init = load_weights(path), [], []
    def const(n):
        if n not in [i.name for i in init]: init.append(N.from_array(np.array(w[n]), n))
        return n
    def op(kind, inp, **kw):
        out = f't{len(nodes)}'; nodes.append(H.make_node(kind, inp, [out], **kw)); return out
    def conv_bn(x, c, b, k, s):
        x = op('Conv', [x, const(c+'.weight')], kernel_shape=[k,k], strides=[s,s], pads=[k//2]*4)
        return op('BatchNormalization', [x]+[const(f'{b}.{p}') for p in ('weight','bias','running_mean','running_var')])
    x = op('Relu', [conv_bn('x', 'conv1', 'bn1', 7, 2)])
    x = op('MaxPool', [x], kernel_shape=[3,3], strides=[2,2], pads=[1]*4)
    for layer in range(1, 5):
        for i in range(2):
            p, s = f'layer{layer}.{i}', 2 if layer > 1 and i == 0 else 1
            y = op('Relu', [conv_bn(x, p+'.conv1', p+'.bn1', 3, s)])
            y = conv_bn(y, p+'.conv2', p+'.bn2', 3, 1)
            if p+'.downsample.0.weight' in w: x = conv_bn(x, p+'.downsample.0', p+'.downsample.1', 1, s)
            x = op('Relu', [op('Add', [x, y])])
    x = op('Flatten', [op('GlobalAveragePool', [x])])
    g = H.make_graph(nodes, 'r18', [H.make_tensor_value_info('x', 1, [None,3,224,224])],
                     [H.make_tensor_value_info(x, 1, [None,512])], init)
    m = H.make_model(g, opset_imports=[H.make_opsetid('', 17)]); m.ir_version = 10
    return ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider'])

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
def embed(sess, crop_bgr):
    import cv2
    x = cv2.cvtColor(cv2.resize(crop_bgr, (224,224)), cv2.COLOR_BGR2RGB).astype(np.float32)/255
    return sess.run(None, {'x': ((x-MEAN)/STD).transpose(2,0,1)[None]})[0][0]
