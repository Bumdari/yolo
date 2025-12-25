# yolov7

## Trained models

[yolov7-suntory-pose.pt](https://drive.google.com/file/d/1Rw8TRbdbuVMPnKDZOj3bmXhgkgztlkWG/view?usp=drive_link)

[yolov7-suntory-seg.pt](https://drive.google.com/file/d/1hozqtD2_hsg0Pi7iR9-dj5jxlvol-qvF/view?usp=drive_link)

## Pose

[code](./pose)

```sh
cd pose
```

### Inference

```sh
python detect.py --weights yolov7-suntory-pose.pt --source path/to/images --kpt-label
```

### Training

yolov7 person pre-trained model: [yolov7-w6-person.pt](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-w6-person.pt)

```sh
python train.py --data data/suntory_kpts.yaml --cfg cfg/yolov7-w6-pose-suntory.yaml --weights weights/yolov7-w6-person.pt --kpt-label --device 0 --name yolov7-w6-pose-suntory --hyp data/hyp.pose.yaml --epoch 300
```

### Validation

```sh
python test.py --data data/suntory_kpts.yaml --weights yolov7-suntory-pose.pt --kpt-label
```

## Segmentation

[code](./seg)

```sh
cd seg
```

### Inference

```sh
python segment/predict.py --weights yolov7-suntory-seg.pt --source path/to/images
```

### Training

yolov7 coco pre-trained model: [`yolov7-seg.pt`](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-seg.pt)

```sh
python segment/train.py --device 0 --data data/suntory.yaml --batch 14 --weights weights/yolov7-seg.pt --cfg models/segment/yolov7-seg.yaml --epochs 300 --name yolov7-seg-suntory --img 640 --hyp data/hyps/hyp.scratch-high.yaml
```

### Validation

```sh
python segment/val.py --weights yolov7-suntory-seg.pt --data data/suntory.yaml --conf-thres 0.5
```
