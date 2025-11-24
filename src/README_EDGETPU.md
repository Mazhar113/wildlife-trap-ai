## Edge TPU compile instructions
1. Produce a quantized INT8 TFLite model (use quantize_tflite.py with representative dataset).
2. Install Edge TPU compiler on your machine (https://coral.ai/docs/edgetpu/compiler/).
3. Run:
   edgetpu_compiler model_quant.tflite
4. Use the generated *_edgetpu.tflite on the Coral device with libedgetpu runtime.
