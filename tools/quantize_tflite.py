# quantize_tflite.py
# Convert a SavedModel or TFLite float model to INT8 quantized TFLite using a representative dataset generator.

import tensorflow as tf
import numpy as np
import argparse
from pathlib import Path
import cv2, os

def representative_gen(img_dir, input_size=320, max_samples=100):
    files = [os.path.join(img_dir,f) for f in os.listdir(img_dir) if f.lower().endswith(('.jpg','.png'))]
    for i, f in enumerate(files):
        if i>=max_samples: break
        img = cv2.imread(f)
        img = cv2.resize(img, (input_size, input_size))
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, 0)
        yield [img]

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--saved_model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--rep_img_dir', required=True)
    p.add_argument('--input_size', type=int, default=320)
    args = p.parse_args()

    converter = tf.lite.TFLiteConverter.from_saved_model(args.saved_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_gen(args.rep_img_dir, args.input_size)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    tflite_model = converter.convert()
    open(args.out, 'wb').write(tflite_model)
    print('Wrote', args.out)
