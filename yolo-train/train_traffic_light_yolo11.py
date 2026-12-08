import argparse
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.torch_utils import strip_optimizer


class TrainOnly(DetectionTrainer):
    def validate(self):
        return {}, None

    def final_eval(self):
        strip_optimizer(self.last)


def prepare_data(dataset, root, all_train=False):
    splits = {"video_01": "train", "video_02": "val", "video_03": "test"}
    counts = {}
    for split in (("train",) if all_train else splits.values()):
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True)
        counts[split] = {"images": 0, "positive": 0, "negative": 0}

    with ZipFile(dataset) as archive:
        entries = set(archive.namelist())
        for entry in sorted(entries):
            image = Path(entry)
            if image.parent.as_posix() != "images" or image.suffix.lower() != ".jpg":
                continue
            label = image.with_suffix(".txt").name
            annotation = archive.read(f"labels/{label}")
            if image.name.startswith("lab_neg_") and annotation.strip():
                raise ValueError(f"Expected an empty label for {image.name}")
            if all_train or image.name.startswith("lab_neg_"):
                split = "train"
            else:
                split = splits[image.name[:8]]
            (root / "images" / split / image.name).write_bytes(archive.read(entry))
            (root / "labels" / split / label).write_bytes(annotation)
            counts[split]["images"] += 1
            counts[split]["positive" if annotation.strip() else "negative"] += 1

    for split, count in counts.items():
        if not count["positive"]:
            raise ValueError(f"No labeled traffic lights in {split}")
    config = root / "data.yaml"
    # Ultralytics requires a val path when constructing the trainer. TrainOnly skips evaluation.
    evaluation_paths = "val: images/train\n" if all_train else "val: images/val\ntest: images/test\n"
    config.write_text(
        f"path: {json.dumps(root.as_posix())}\ntrain: images/train\n"
        f"{evaluation_paths}names: [traffic_light]\n",
        encoding="utf-8",
    )
    return config, counts


def score_frames(model, data_root, device, confidence, class_id):
    counts = {"positive_hits_iou50": 0, "positive_frames": 0,
              "negative_false_alarms": 0, "negative_frames": 0}
    for result in model.predict(data_root / "images/test", stream=True, imgsz=640,
                                conf=confidence, classes=[class_id], device=device, verbose=False):
        label = (data_root / "labels/test" / Path(result.path).with_suffix(".txt").name).read_text()
        if not label.strip():
            counts["negative_frames"] += 1
            counts["negative_false_alarms"] += int(len(result.boxes) > 0)
            continue
        counts["positive_frames"] += 1
        targets = []
        for line in label.splitlines():
            _, x, y, w, h = map(float, line.split())
            targets.append([x-w/2, y-h/2, x+w/2, y+h/2])
        boxes = result.boxes.xyxyn
        if len(boxes) and box_iou(boxes, boxes.new_tensor(targets)).max().item() >= 0.5:
            counts["positive_hits_iou50"] += 1
    correct = counts["positive_hits_iou50"] + counts["negative_frames"] - counts["negative_false_alarms"]
    total = counts["positive_frames"] + counts["negative_frames"]
    return {**counts, "correct_frames": correct, "frame_accuracy": correct / total}


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11n and test on an entire held-out video.")
    parser.add_argument("dataset", type=Path, help="YOLO export ZIP containing images/ and labels/")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--photo", type=Path, help="Optional unlabeled photo for qualitative inference")
    parser.add_argument("--run-dir", type=Path, default=Path("traffic_light_run"))
    parser.add_argument("--output-dir", type=Path, default=Path("traffic_light_results"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold for prediction and frame scoring")
    parser.add_argument("--all-train", action="store_true", help="Use every image for training and skip evaluation")
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")

    run = args.run_dir.resolve()
    out = args.output_dir.resolve()
    data_root = run / "dataset"
    data, counts = prepare_data(args.dataset, data_root, args.all_train)
    out.mkdir(parents=True, exist_ok=True)
    base = YOLO(args.weights)
    base.train(trainer=TrainOnly if args.all_train else None, val=not args.all_train,
               data=str(data), epochs=args.epochs, imgsz=640, batch=8, device=args.device,
               workers=0, seed=42, amp=False, project=str(run), name="train", plots=False)
    weights = out / "yolo11n_traffic_light.pt"
    shutil.copyfile(base.trainer.last if args.all_train else base.trainer.best, weights)
    if args.all_train:
        summary = {"splits": counts, "epochs": args.epochs, "confidence": args.confidence}
        (out / "traffic_light_training.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return
    trained = YOLO(weights)
    result = trained.val(data=str(data), split="test", imgsz=640, device=args.device,
                         workers=0, batch=8, project=str(run), name="test", plots=False)
    confidence = args.confidence
    original = YOLO(args.weights)
    traffic_id = next(i for i, name in original.names.items() if name == "traffic light")
    report = {
        "splits": counts,
        "test_detection": {"precision": result.box.mp, "recall": result.box.mr,
                           "mAP50": result.box.map50, "mAP50_95": result.box.map},
        "fixed_confidence": confidence,
        "pretrained_test": score_frames(original, data_root, args.device, confidence, traffic_id),
        "finetuned_test": score_frames(trained, data_root, args.device, confidence, 0),
    }
    if args.photo:
        prediction = trained.predict(args.photo, imgsz=640, conf=confidence, device=args.device, verbose=False)[0]
        prediction.save(filename=str(out / "traffic_light_prediction.jpg"))
        report["photo_predictions"] = [
            {"confidence": float(conf), "xyxy": coords}
            for conf, coords in zip(prediction.boxes.conf.tolist(), prediction.boxes.xyxy.tolist())
        ]
    summary = json.dumps(report, indent=2)
    (out / "traffic_light_metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
