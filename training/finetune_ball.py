"""
Fine-tune YOLO so it actually detects the ball.

Why the old model misses the ball:
  The ball is ~11x20 px in a 1920x1080 frame. Training at imgsz=640 shrinks
  it to ~4x7 px, which YOLOv8n basically can't see (ball recall on val = 0.00).

What this script changes:
  1. imgsz 1280 instead of 640 -> ball stays ~8x14 px
  2. yolov8s instead of yolov8n -> more capacity for small objects
     (starts from COCO weights, which already know "sports ball")
  3. more epochs (100, early stop) instead of 25
  4. less zoom-out augmentation so the ball isn't shrunk even further

Run from the project root:
    python training/finetune_ball.py                 # defaults (GPU / Colab)
    python training/finetune_ball.py --device mps    # Apple Silicon Mac
    python training/finetune_ball.py --model yolov8m.pt --batch 4   # bigger, if you have the VRAM

The new weights end up in runs/detect/ball_ft/weights/best.pt.
Copy that to models/best.pt and delete stubs/track_stubs.pkl so main.py re-detects.
"""
import argparse
import os

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def write_data_yaml():
    # Roboflow's data.yaml uses relative paths that break depending on where you run from.
    # Write one with absolute paths so it always works.
    path = os.path.join(DATA_DIR, "data_abs.yaml")
    with open(path, "w") as f:
        f.write(
            f"path: {DATA_DIR}\n"
            "train: train/images\n"
            "val: valid/images\n"
            "test: test/images\n"
            "names: {0: ball, 1: goalkeeper, 2: player, 3: referee}\n"
        )
    return path


def ball_report(model, data, imgsz, device, split):
    r = model.val(data=data, imgsz=imgsz, device=device, split=split, plots=False, verbose=False)
    print(f"\n--- {split} results ---")
    for i, name in model.names.items():
        p, rc, ap50, ap = r.box.class_result(i)
        print(f"{name:10s}  P={p:.2f}  R={rc:.2f}  mAP50={ap50:.2f}  mAP50-95={ap:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8s.pt", help="starting weights (yolov8s.pt / yolov8m.pt / models/best.pt)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8, help="lower to 4 if you run out of memory")
    ap.add_argument("--device", default=None, help="0 for CUDA, mps for Mac, cpu")
    ap.add_argument("--fraction", type=float, default=1.0, help="use <1 only for quick smoke tests")
    ap.add_argument("--name", default="ball_ft")
    args = ap.parse_args()

    data = write_data_yaml()
    model = YOLO(args.model)

    model.train(
        data=data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        patience=25,          # stop early if val mAP stops improving
        batch=args.batch,
        device=args.device,
        fraction=args.fraction,
        name=args.name,
        # augmentation tuned for a tiny object
        scale=0.3,            # default 0.5 zooms out a lot -> ball shrinks to nothing
        mosaic=1.0,
        close_mosaic=15,      # last 15 epochs on full, un-mosaiced frames
        fliplr=0.5,
        hsv_v=0.3,
        plots=True,
    )

    best = os.path.join(model.trainer.save_dir, "weights", "best.pt")
    print(f"\nBest weights: {best}")
    best_model = YOLO(best)
    ball_report(best_model, data, args.imgsz, args.device, "val")
    ball_report(best_model, data, args.imgsz, args.device, "test")


if __name__ == "__main__":
    main()
