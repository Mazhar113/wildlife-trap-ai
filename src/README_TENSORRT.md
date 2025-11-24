## TensorRT conversion (on Jetson)
1. Export ONNX:
   python src/export.py --weights models/wildlife/weights/best.pt --imgsz 640
2. Simplify ONNX (optional):
   onnxsim model.onnx model_simp.onnx
3. Convert to TensorRT engine (use trtexec):
   trtexec --onnx=model_simp.onnx --saveEngine=model.trt --fp16 --workspace=4096
4. Test engine with `inference_tensorrt.py`. Adjust input/output bindings in the script according to engine.
