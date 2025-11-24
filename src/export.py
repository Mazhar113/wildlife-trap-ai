from ultralytics import YOLO

model = YOLO('models/wildlife/weights/best.pt')

print("Exporting ONNX...")
model.export(format='onnx')

print("Export complete. TensorRT & TFLite conversions must be run on target hardware.")
