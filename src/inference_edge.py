import cv2, numpy as np, onnxruntime as ort, argparse, time

def preprocess(img, size=640):
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)
    blob = blob.astype(np.float32) / 255
    blob = np.expand_dims(blob, 0)
    return blob, nh, nw

def main(weights, source):
    sess = ort.InferenceSession(weights)
    inp = sess.get_inputs()[0].name

    cap = cv2.VideoCapture(0 if source=="0" else source)

    while True:
        ok, frame = cap.read()
        if not ok: break

        blob, nh, nw = preprocess(frame)
        outputs = sess.run(None, {inp: blob})[0]

        # naive box draw for placeholder
        for det in outputs:
            x1,y1,x2,y2,score,cls = det[:6]
            if score < 0.5: continue
            cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2)

        cv2.imshow("Inference", frame)
        if cv2.waitKey(1) == 27: break

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="models/wildlife/weights/best.onnx")
    p.add_argument("--source", default="0")
    a = p.parse_args()
    main(a.weights, a.source)
