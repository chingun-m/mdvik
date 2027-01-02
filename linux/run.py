import os
import sys
import runpy
import cv2

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT_DIR)
sys.path.insert(0, ROOT_DIR)

_orig_vc = cv2.VideoCapture

def _patched_vc(index=0, api=cv2.CAP_ANY, *args, **kwargs):
    if isinstance(index, int):
        api = cv2.CAP_V4L2
    cap = _orig_vc(index, api, *args, **kwargs)
    if isinstance(index, int):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
    return cap

cv2.VideoCapture = _patched_vc

runpy.run_path("air_cursor.py", run_name="__main__")
