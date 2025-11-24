# inference_tensorrt.py
# TensorRT inference runner for Jetson (expects .trt engine with NMS included or similar output).
import sys, cv2, numpy as np, argparse
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
except Exception as e:
    print('Requires TensorRT and PyCUDA on Jetson:', e); sys.exit(1)

TRT_LOGGER = trt.Logger(trt.Logger.INFO)

def load_engine(path):
    with open(path, 'rb') as f, trt.Runtime(TRT_LOGGER) as runtime:
        return runtime.deserialize_cuda_engine(f.read())

def letterbox(im, new_shape=(640,640), color=(114,114,114)):
    import numpy as np
    h,w = im.shape[:2]
    r = min(new_shape[0]/h, new_shape[1]/w)
    nh, nw = int(h*r), int(w*r)
    im_resized = cv2.resize(im, (nw, nh))
    canvas = np.full((new_shape[0], new_shape[1], 3), color, dtype=np.uint8)
    canvas[:nh, :nw] = im_resized
    return canvas, r, ( (new_shape[1]-nw)/2, (new_shape[0]-nh)/2 )

def main(engine_path, source):
    engine = load_engine(engine_path)
    context = engine.create_execution_context()
    h_input = engine.get_binding_shape(0)
    # allocation and execution code simplified; adapt per engine I/O
    print('Loaded engine. Please adapt allocation to your engine I/O.')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--engine', required=True)
    p.add_argument('--source', default='0')
    a = p.parse_args()
    main(a.engine, a.source)
