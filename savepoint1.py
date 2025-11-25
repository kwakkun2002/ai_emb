import argparse
import cv2
import numpy as np
import time
from PIL import Image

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
LANE_UPDATE_INTERVAL = 4  # 차선은 4프레임마다만 새로 추정(나머지는 기억값)
FPS_TEXT_POS = (10, 30)


# ---------------------------
# ✅ 차선 "기억 + EMA로 2개만 지속 추적"
# - Hough 후보 → 좌/우 대표선 1개씩
# - 길이 가중 평균 + EMA
# - 결과는 빨간색
# ---------------------------
class LaneTracker:
    def __init__(self, alpha=0.2, angle_thresh=30):
        self.alpha = alpha
        self.angle_thresh = angle_thresh
        self.left_mb = None   # (m, b)
        self.right_mb = None  # (m, b)

    def _roi_edges(self, frame):
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 1.2)
        edges = cv2.Canny(blur, 100, 250)

        mask = np.zeros_like(edges)
        polygon = np.array([[(0, h), (w // 2, int(h * 0.65)), (w, h)]], np.int32)
        cv2.fillPoly(mask, polygon, 255)

        return cv2.bitwise_and(edges, mask)

    def update(self, frame):
        h, w = frame.shape[:2]
        masked = self._roi_edges(frame)

        lines = cv2.HoughLinesP(
            masked,
            1,
            np.pi / 180,
            60,
            minLineLength=80,
            maxLineGap=50,
        )

        left_cands = []
        right_cands = []

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                dx = x2 - x1
                dy = y2 - y1

                angle = abs(np.degrees(np.arctan2(dy, dx)))  # x축 기준
                if angle < self.angle_thresh:
                    continue

                m = dy / (dx + 1e-6)
                if abs(m) < 1e-3:
                    continue
                b = y1 - m * x1

                x_bottom = (h - b) / (m + 1e-6)
                if not np.isfinite(x_bottom):
                    continue

                length = np.hypot(dx, dy)

                if x_bottom < w * 0.5 and m < 0:
                    left_cands.append((m, b, length))
                elif x_bottom >= w * 0.5 and m > 0:
                    right_cands.append((m, b, length))

        def fuse_and_ema(cands, prev_mb):
            if not cands:
                return prev_mb

            lens = np.array([c[2] for c in cands], dtype=np.float32)
            ws = lens / (lens.sum() + 1e-6)

            m_hat = float(np.sum([c[0] * w for c, w in zip(cands, ws)]))
            b_hat = float(np.sum([c[1] * w for c, w in zip(cands, ws)]))

            if prev_mb is None:
                return (m_hat, b_hat)

            m_prev, b_prev = prev_mb
            m_new = (1 - self.alpha) * m_prev + self.alpha * m_hat
            b_new = (1 - self.alpha) * b_prev + self.alpha * b_hat
            return (m_new, b_new)

        self.left_mb = fuse_and_ema(left_cands, self.left_mb)
        self.right_mb = fuse_and_ema(right_cands, self.right_mb)

    def get_mask(self, frame_shape):
        h, w = frame_shape[:2]
        lane_layer = np.zeros((h, w, 3), dtype=np.uint8)

        def draw_line(mb):
            if mb is None:
                return
            m, b = mb
            y1 = h
            y2 = int(h * 0.6)
            x1 = int((y1 - b) / (m + 1e-6))
            x2 = int((y2 - b) / (m + 1e-6))

            x1 = max(-w, min(2 * w, x1))
            x2 = max(-w, min(2 * w, x2))

            # ✅ EMA 차선 = 빨간색
            cv2.line(lane_layer, (x1, y1), (x2, y2), (0, 0, 255), 6)

        draw_line(self.left_mb)
        draw_line(self.right_mb)
        return lane_layer


# ---------------------------
# 메인 프레임 처리 (ROI/깜빡이 제거 버전)
# ---------------------------
def process_frame(interpreter, labels, frame, ct,
                  lane_tracker, frame_idx, lane_mask):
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

    # ------------------- 차선(EMA 2개 지속) -------------------
    if lane_mask is None or frame_idx % LANE_UPDATE_INTERVAL == 0:
        lane_tracker.update(orig)
    lane_mask = lane_tracker.get_mask(orig.shape)

    vis = cv2.addWeighted(orig, 0.85, lane_mask, 1.0, 0)

    # ------------------- 차량 시각화 -------------------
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
            color = (0, 255, 0)
            text = f"ID {id_}"

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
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

    # ✅ EMA 차선 추적
    lane_tracker = LaneTracker(alpha=0.2, angle_thresh=30)

    lane_mask = None
    frame_idx = 0

    # 이미지 모드
    if args.image:
        frame = cv2.imread(args.image)
        vis, _ = process_frame(interpreter, labels, frame, ct,
                               lane_tracker, 0, None)
        cv2.imwrite("result.jpg", vis)
        print("Saved result.jpg")
        return

    # 비디오 또는 카메라
    if args.video:
        cap = cv2.VideoCapture(args.video)
        print("[Video Mode]")
    else:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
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
            interpreter, labels, frame, ct,
            lane_tracker, frame_idx, lane_mask
        )

        fps_c += 1
        now = time.time()
        if now - fps_t > 1:
            fps = fps_c / (now - fps_t)
            fps_text = f"FPS:{fps:.1f}"
            fps_c = 0
            fps_t = now

        cv2.putText(
            frame, fps_text, FPS_TEXT_POS,
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )

        cv2.imshow("Lane(EMA-2 RED) + Detection + Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

