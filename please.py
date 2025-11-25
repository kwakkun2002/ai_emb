import argparse
import cv2
import numpy as np
import time
import os
from PIL import Image
from collections import deque

from pycoral.adapters import common
from pycoral.adapters import detect
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter

from tracker import CentroidTracker

# ---------------------------
# 설정
# ---------------------------
MODEL_PATH = "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite"
LABEL_PATH = "coco_labels.txt"
THRESHOLD = 0.5
LANE_UPDATE_INTERVAL = 4  # 차선은 4프레임마다 업데이트

def get_lamp_rois(bbox, frame_shape):
    h, w = frame_shape[:2]
    xmin, ymin, xmax, ymax = bbox

    xmin, ymin = max(0, xmin), max(0, ymin)
    xmax, ymax = min(w, xmax), min(h, ymax)

    bw = xmax - xmin
    bh = ymax - ymin
    if bw < 40 or bh < 30:
        return None

    # ✅ 정확히 "중간" 밴드(40%~60%)
    lamp_top = int(ymin + bh * 0.40)
    lamp_bottom = int(ymin + bh * 0.60)

    left_roi_box = (xmin, lamp_top, int(xmin + bw * 0.25), lamp_bottom)
    right_roi_box = (int(xmax - bw * 0.25), lamp_top, xmax, lamp_bottom)

    lx1, ly1, lx2, ly2 = left_roi_box
    rx1, ry1, rx2, ry2 = right_roi_box
    if lx2 <= lx1 or ly2 <= ly1 or rx2 <= rx1 or ry2 <= ry1:
        return None

    return left_roi_box, right_roi_box


# ---------------------------
# 깜빡이 감지
# ---------------------------
class BlinkerMonitor:
    def __init__(self, history_len=10, threshold=12):
        self.history = {}
        self.history_len = history_len
        self.threshold = threshold

    def update(self, frame, car_id, bbox):
        h, w = frame.shape[:2]
        xmin, ymin, xmax, ymax = bbox

        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(w, xmax), min(h, ymax)

        bw = xmax - xmin
        bh = ymax - ymin
        if bw < 40 or bh < 30:
            return None

        # ✅ 정확히 "중간" 밴드(40%~60%)
        lamp_top = int(ymin + bh * 0.40)
        lamp_bottom = int(ymin + bh * 0.60)

        left_roi = frame[lamp_top:lamp_bottom, xmin:int(xmin + bw * 0.25)]
        right_roi = frame[lamp_top:lamp_bottom, int(xmax - bw * 0.25):xmax]


        if left_roi.size == 0 or right_roi.size == 0:
            return None

        try:
            l = np.mean(cv2.cvtColor(left_roi, cv2.COLOR_BGR2GRAY))
            r = np.mean(cv2.cvtColor(right_roi, cv2.COLOR_BGR2GRAY))
        except:
            return None

        if car_id not in self.history:
            self.history[car_id] = {
                "left": deque(maxlen=self.history_len),
                "right": deque(maxlen=self.history_len),
            }

        self.history[car_id]["left"].append(l)
        self.history[car_id]["right"].append(r)

        if len(self.history[car_id]["left"]) < self.history_len:
            return None

        l_std = np.std(self.history[car_id]["left"])
        r_std = np.std(self.history[car_id]["right"])

        status = []
        if l_std > self.threshold:
            status.append("L<")
        if r_std > self.threshold:
            status.append(">R")

        return " ".join(status) if status else None

    def cleanup(self, active_ids):
        for k in list(self.history.keys()):
            if k not in active_ids:
                del self.history[k]

def detect_lanes_mask(frame):
    h, w = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 1.2)
    edges = cv2.Canny(blur, 100, 250)

    mask = np.zeros_like(edges)
    polygon = np.array([[(0, h), (w // 2, int(h * 0.65)), (w, h)]], np.int32)
    cv2.fillPoly(mask, polygon, 255)

    masked = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        masked,
        1,
        np.pi / 180,
        60,
        minLineLength=80,
        maxLineGap=50,
    )

    lane_layer = np.zeros_like(frame)

    if lines is not None:
        lines_with_len = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            dy = y2 - y1

            # 각도(수평 기준) 계산
            angle = abs(np.degrees(np.arctan2(dy, dx)))  # 0=수평, 90=수직

            # ✅ 45도 미만(수평/완만한 선) 제거
            if angle < 30:
                 continue

            length = np.hypot(dx, dy)
            lines_with_len.append((length, (x1, y1, x2, y2)))

        lines_with_len.sort(reverse=True, key=lambda x: x[0])
        top_lines = lines_with_len[:40]

        for _, (x1, y1, x2, y2) in top_lines:
            cv2.line(lane_layer, (x1, y1), (x2, y2), (255, 0, 0), 4)

    return lane_layer



# ---------------------------
# 메인 프레임 처리
# ---------------------------
def process_frame(interpreter, labels, frame, ct, blinker, frame_idx, lane_mask):
    orig = frame

    # ------------------- 차량 검출 -------------------
    rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)

    _, scale = common.set_resized_input(
        interpreter, pil.size, lambda s: pil.resize(s, Image.ANTIALIAS)
    )
    interpreter.invoke()
    objs = detect.get_objects(interpreter, THRESHOLD, scale)

    rects = []
    for obj in objs:
        name = labels.get(obj.id, "").lower()
        if "car" in name or "truck" in name or "bus" in name:
            rects.append(obj.bbox)

    # ------------------- 추적 -------------------
    objects = ct.update(rects)
    blinker.cleanup(objects.keys())

    # ------------------- 차선 업데이트 -------------------
    if lane_mask is None or frame_idx % LANE_UPDATE_INTERVAL == 0:
        lane_mask = detect_lanes_mask(orig)

    vis = cv2.addWeighted(orig, 0.8, lane_mask, 1, 1)

    # ------------------- 차량 시각화 + 깜빡이 -------------------
    for id_, (cx, cy) in objects.items():
        best = None
        md = 9999

        for (x1, y1, x2, y2) in rects:
            bx = (x1 + x2) // 2
            by = (y1 + y2) // 2
            d = np.hypot(cx - bx, cy - by)
            if d < md:
                md = d
                best = (x1, y1, x2, y2)

        if best and md < 60:
            x1, y1, x2, y2 = best

            # ------------------- ROI 파란박스 표시 -------------------
            rois = get_lamp_rois(best, orig.shape)
            if rois is not None:
                (lx1, ly1, lx2, ly2), (rx1, ry1, rx2, ry2) = rois
                cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (255, 0, 0), 2)
                cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (255, 0, 0), 2)

            blink = blinker.update(orig, id_, best)

            color = (0, 255, 0)
            text = f"ID {id_}"
            thickness = 2

            if blink:
                color = (0, 255, 255)
                text += f" [{blink}]"
                thickness = 3

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(
                vis, text, (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
            cv2.circle(vis, (cx, cy), 4, color, -1)

    return vis, lane_mask


# ---------------------------
# 메인
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str)
    parser.add_argument("--video", type=str)
    args = parser.parse_args()

    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    labels = read_label_file(LABEL_PATH)

    ct = CentroidTracker(maxDisappeared=5)
    blinker = BlinkerMonitor(history_len=10, threshold=10)

    lane_mask = None
    frame_idx = 0

    # 이미지 모드
    if args.image:
        frame = cv2.imread(args.image)
        vis, _ = process_frame(interpreter, labels, frame, ct, blinker, 0, None)
        cv2.imwrite("result.jpg", vis)
        print("Saved result.jpg")
        return

    # 비디오 또는 카메라
    if args.video:
        cap = cv2.VideoCapture(args.video)
        print("[Video Mode]")
    else:
        cap = cv2.VideoCapture(0)
        cap.set(3, 1280)
        cap.set(4, 720)
        print("[Camera Mode]")

    fps_t = time.time()
    fps_c = 0
    fps_text = "FPS:0"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        frame, lane_mask = process_frame(
            interpreter, labels, frame, ct, blinker, frame_idx, lane_mask
        )

        fps_c += 1
        now = time.time()
        if now - fps_t > 1:
            fps = fps_c / (now - fps_t)
            fps_text = f"FPS:{fps:.1f}"
            fps_c = 0
            fps_t = now

        cv2.putText(
            frame, fps_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )

        cv2.imshow("Lane + Detection + Tracking + Blinker", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

