# inference_edgetpu.py
import cv2, numpy as np, argparse
try:
    from tflite_runtime.interpreter import Interpreter, load_delegate
except Exception:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
    load_delegate = tf.lite.load_delegate

def main(model_path, source='0'):
    interpreter = Interpreter(model_path, experimental_delegates=[load_delegate('libedgetpu.so.1')])
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    cap = cv2.VideoCapture(0 if source=='0' else source)
    while True:
        ok, frame = cap.read()
        if not ok: break
        inp_h = input_details[0]['shape'][1]
        img = cv2.resize(frame, (inp_h, inp_h))
        img = img.astype('uint8')
        img = np.expand_dims(img, 0)
        interpreter.set_tensor(input_details[0]['index'], img)
        interpreter.invoke()
        out = interpreter.get_tensor(output_details[0]['index'])
        # parse out depending on model export
        print('Output shape:', out.shape)
        cv2.imshow('edgetpu', frame)
        if cv2.waitKey(1)==27: break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--source', default='0')
    a = p.parse_args()
    main(a.model, a.source)
