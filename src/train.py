from ultralytics import YOLO
import yaml, os

names = []
if os.path.exists('data/classes.txt'):
    names = [x.strip() for x in open('data/classes.txt').read().splitlines()]
else:
    names = ["animal"]

dataset = {
    'train': 'data/images/train',
    'val': 'data/images/val',
    'names': names
}
with open('data/dataset.yaml','w') as f:
    yaml.dump(dataset, f)

model = YOLO('yolov8n.pt')
model.train(
    data='data/dataset.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    project='models',
    name='wildlife'
)
