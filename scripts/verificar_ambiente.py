import sys

print(f"Python: {sys.version}\n")

import torch
print(f"PyTorch:         {torch.__version__}")
print(f"CUDA disponível: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU:             {torch.cuda.get_device_name(0)}")
    print(f"VRAM:            {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    x = torch.rand(1000, 1000).cuda()
    print(f"Tensor na GPU:   {x.device} — OK\n")

from ultralytics import YOLO
model = YOLO("yolov8n-seg.pt")
print(f"YOLOv8:          OK\n")

try:
    import pyrealsense2 as rs
    ctx = rs.context()
    print(f"RealSense:       OK (dispositivos conectados: {len(ctx.devices)})")
except Exception as e:
    print(f"RealSense:       ERRO — {e}")

import cv2, numpy, pandas, sklearn, xgboost, matplotlib, joblib
print(f"OpenCV:          {cv2.__version__}")
print(f"NumPy:           {numpy.__version__}")
print(f"Pandas:          {pandas.__version__}")
print(f"Scikit-learn:    {sklearn.__version__}")
print(f"XGBoost:         {xgboost.__version__}")
print(f"Matplotlib:      {matplotlib.__version__}")

print("\nAmbiente configurado com sucesso!")