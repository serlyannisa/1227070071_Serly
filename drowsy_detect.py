# drowsy_detect.py
"""
Drowsy Detection using YOLOv5
✅ Fully fixed for PyTorch 2.6+/2.8+
✅ Webcam/video/image folder support
✅ Saves annotated results
"""

import sys
from pathlib import Path
import cv2
import torch
import torch.backends.cudnn as cudnn

# ================= ROOT PATH =================
FILE = Path(__file__).resolve()
ROOT = FILE.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# ================= YOLOv5 IMPORT =================
from models.experimental import attempt_load
from utils.datasets import LoadStreams, LoadImages
from utils.general import (
    check_img_size,
    non_max_suppression,
    scale_coords,
    set_logging,
    increment_path,
    check_requirements
)
from utils.plots import Annotator, colors
from utils.torch_utils import select_device

# ================= PARAMETERS =================
WEIGHTS = ROOT / "weights/yolov5l.pt"   # Pastikan ada
SOURCE = 0                              # Webcam default, bisa diganti video/file
IMGSZ = 640
CONF_THRES = 0.25
IOU_THRES = 0.45
VIEW_IMG = True
SAVE_IMG = True
PROJECT = ROOT / "runs/detect"
NAME = "exp"
LINE_THICKNESS = 3
HALF = False

# ================= MAIN =================
@torch.no_grad()
def run():
    set_logging()
    device = select_device("")
    half = HALF and device.type != "cpu"

    # --- PyTorch 2.6+ fix for YOLOv5 weights ---
    _torch_load = torch.load
    def torch_load_fix(*args, **kwargs):
        kwargs["weights_only"] = False
        return _torch_load(*args, **kwargs)
    torch.load = torch_load_fix
    # ============================================

    # Load model
    model = attempt_load(WEIGHTS, map_location=device)
    stride = int(model.stride.max())
    names = model.module.names if hasattr(model, "module") else model.names
    if half:
        model.half()

    imgsz = check_img_size(IMGSZ, s=stride)

    # --- Dataloader ---
    webcam = str(SOURCE).isdigit() or str(SOURCE).lower().startswith(
        ('rtsp://','rtmp://','http://','https://')
    )
    if webcam:
        cudnn.benchmark = True
        dataset = LoadStreams(str(SOURCE), img_size=imgsz, stride=stride, auto=True)
    else:
        dataset = LoadImages(SOURCE, img_size=imgsz, stride=stride, auto=True)

    # --- Save directory ---
    save_dir = increment_path(PROJECT / NAME)
    save_dir.mkdir(parents=True, exist_ok=True)

    # --- Inference loop ---
    for path, img, im0s, _ in dataset:
        img = torch.from_numpy(img).to(device)
        img = img.half() if half else img.float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # Inference
        pred = model(img)[0]

        # NMS
        pred = non_max_suppression(pred, CONF_THRES, IOU_THRES)

        # Process detections
        for i, det in enumerate(pred):
            im0 = im0s[i] if webcam else im0s
            annotator = Annotator(im0, line_width=LINE_THICKNESS)

            if len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
                for *xyxy, conf, cls in det:
                    label = f"{names[int(cls)]} {conf:.2f}"
                    annotator.box_label(xyxy, label, color=colors(int(cls), True))

            result = annotator.result()

            # Show image
            if VIEW_IMG:
                cv2.imshow("Drowsy Detection", result)
                if cv2.waitKey(1) == 27:  # ESC to quit
                    return

            # Save image
            if SAVE_IMG:
                if isinstance(path, list):  # webcam
                    save_path = save_dir / f"frame_{dataset.count}.jpg"
                else:
                    save_path = save_dir / Path(path).name
                cv2.imwrite(str(save_path), result)

    print(f"✅ Results saved to {save_dir}")


if __name__ == "__main__":
    check_requirements(exclude=("tensorboard", "thop"))
    run()
