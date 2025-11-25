import argparse
import cv2
import numpy as np
import time
from PIL import Image
from collections import defaultdict, deque

from pycoral.adapters import common
from pycoral.adapters import detect
from pycoral.adapters import classify
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter

from tracker import CentroidTracker

# ---------------------------
# 설정
# ---------------------------
MODEL_PATH = "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite"
LABEL_PATH = "coco_labels.txt"
THRESHOLD = 0.5

# ✅ 속도 최적화 파라미터
DETECT_INTERVAL = 3        # SSD를 3프레임에 1번만
TURN_INFER_INTERVAL = 3    # turn 분류도 3프레임에 1번만
TOPK_TURN = 1              # 가까운(=bbox 큰) 차량 TOPK대만 turn 분류
LANE_UPDATE_INTERVAL = 8   # 차선 업데이트 주기 증가(8~10 권장)

FPS_TEXT_POS = (10, 30)

# ✅ Turn classifier (EdgeTPU)
TURN_MODEL_PATH = "turn_model_int8_edgetpu.tflite"
TURN_LABELS = ['left', 'off', 'right']
TURN_SCORE_TH = 0.80       # 80% 이상일 때만 주황색

# ---------------------------
# ✅ 차선 "기억 + EMA로 2개만 지속 추적"
# ---------------------------
class LaneTracker:
    def __init__(self, alpha=0.2, angle_thresh=30):
        self.alpha = alpha
        self.angle_thresh = angle_thresh
        self.left_mb = None
        self.right_mb = None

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
            masked, 1, np.pi / 180, 60,
            minLineLength=80, maxLineGap=50,
        )

        left_cands, right_cands = [], []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                dx = x2 - x1
                dy = y2 - y1
                angle = abs(np.degrees(np.arctan2(dy, dx)))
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
            cv2.line(lane_layer, (x1, y1), (x2, y2), (0, 0, 255), 6)

        draw_line(self.left_mb)
        draw_line(self.right_mb)
        return lane_layer


# ---------------------------
# ✅ Turn inference helper
# ---------------------------
def infer_turn(turn_interpreter, turn_input_size, crop_bgr):
    tw, th = turn_input_size
    if crop_bgr.shape[0] < 30 or crop_bgr.shape[1] < 30:
        return "off", 0.0

    crop_resized = cv2.resize(crop_bgr, (tw, th))
    crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)

    common.set_input(turn_interpreter, crop_rgb)  # uint8 그대로
    turn_interpreter.invoke()
    classes = classify.get_classes(turn_interpreter, top_k=1)
    c = classes[0]
    label = TURN_LABELS[c.id] if c.id < len(TURN_LABELS) else "off"
    score = float(c.score)
    return label, score


# ---------------------------
# ✅ 깜빡임 게이트(브레이크 오인 억제)
# ---------------------------
def blink_gate(hist, min_len=8, toggle_th=3, lr_ratio_th=0.35):
    if len(hist) < min_len:
        return max(set(hist), key=hist.count)

    toggles = sum(1 for i in range(1, len(hist)) if hist[i] != hist[i-1])
    lr_ratio = sum(1 for x in hist if x in ("left", "right")) / len(hist)

    if lr_ratio >= lr_ratio_th and toggles >= toggle_th:
        left_cnt = sum(1 for x in hist if x == "left")
        right_cnt = sum(1 for x in hist if x == "right")
        return "left" if left_cnt >= right_cnt else "right"

    return "off"


# ---------------------------
# 메인 프레임 처리 (최적화 포함)
# ---------------------------
def process_frame(det_interpreter, det_labels, frame, ct,
                  lane_tracker, frame_idx, lane_mask,
                  turn_interpreter, turn_input_size, turn_hist,
                  do_detect=True, prev_rects=None, last_turn=None):

    orig = frame
    H, W = orig.shape[:2]

    # ------------------- 차량 검출 (프레임 스킵) -------------------
    if do_detect:
        rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)

        _, scale = common.set_resized_input(
            det_interpreter, pil.size, lambda s: pil.resize(s, Image.ANTIALIAS)
        )
        det_interpreter.invoke()
        objs = detect.get_objects(det_interpreter, THRESHOLD, scale)

        rects = []
        for obj in objs:
            name = det_labels.get(obj.id, "").lower()
            if "car" in name or "truck" in name or "bus" in name:
                rects.append(obj.bbox)
    else:
        rects = prev_rects or []

    # ------------------- 추적 -------------------
    objects = ct.update(rects)

    # ------------------- 차선 (주기 증가) -------------------
    if lane_mask is None or frame_idx % LANE_UPDATE_INTERVAL == 0:
        lane_tracker.update(orig)
    lane_mask = lane_tracker.get_mask(orig.shape)
    vis = cv2.addWeighted(orig, 0.85, lane_mask, 1.0, 0)

    # ------------------- turn 대상 TOPK 선정 -------------------
    areas = []
    for (x1, y1, x2, y2) in rects:
        areas.append(((x1, y1, x2, y2), (x2 - x1) * (y2 - y1)))
    areas.sort(key=lambda x: x[1], reverse=True)
    turn_targets = set([a[0] for a in areas[:TOPK_TURN]])

    # last_turn 딕셔너리 초기화
    if last_turn is None:
        last_turn = {}

    # ------------------- 차량 시각화 + Turn(선택적/주기적) -------------------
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
            x1 = max(0, int(x1)); y1 = max(0, int(y1))
            x2 = min(W-1, int(x2)); y2 = min(H-1, int(y2))

            crop = orig[y1:y2, x1:x2]

            # ✅ turn 추론은 (1) TOPK 대상 + (2) TURN_INFER_INTERVAL 프레임마다만
            if best in turn_targets and (frame_idx % TURN_INFER_INTERVAL == 0):
                pred, score = infer_turn(turn_interpreter, turn_input_size, crop)
                last_turn[id_] = (pred, score)
            else:
                pred, score = last_turn.get(id_, ("off", 0.0))

            # 히스토리/게이트
            hist = turn_hist[id_]
            hist.append(pred)
            gated = blink_gate(hist)

            # 표시 색(80% 이상일 때만 주황색)
            color = (0, 255, 0)
            if gated in ("left", "right") and score >= TURN_SCORE_TH:
                color = (0, 165, 255)

            text = f"ID {id_} {gated} {score:.2f}"
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                vis, text, (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
            cv2.circle(vis, (cx, cy), 4, color, -1)

    return vis, lane_mask, rects, last_turn


# ---------------------------
# 메인
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str)
    parser.add_argument("--video", type=str)
    args = parser.parse_args()

    det_interpreter = make_interpreter(MODEL_PATH)
    det_interpreter.allocate_tensors()
    det_labels = read_label_file(LABEL_PATH)

    turn_interpreter = make_interpreter(TURN_MODEL_PATH)
    turn_interpreter.allocate_tensors()
    turn_input_size = common.input_size(turn_interpreter)

    ct = CentroidTracker(maxDisappeared=5)
    lane_tracker = LaneTracker(alpha=0.2, angle_thresh=30)

    lane_mask = None
    frame_idx = 0
    last_rects = []
    last_turn = {}

    turn_hist = defaultdict(lambda: deque(maxlen=12))

    # 이미지 모드
    if args.image:
        frame = cv2.imread(args.image)
        vis, _, _, _ = process_frame(
            det_interpreter, det_labels, frame, ct,
            lane_tracker, 0, None,
            turn_interpreter, turn_input_size, turn_hist,
            do_detect=True, prev_rects=None, last_turn=last_turn
        )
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

        do_detect = (frame_idx % DETECT_INTERVAL == 0)

        frame, lane_mask, last_rects, last_turn = process_frame(
            det_interpreter, det_labels, frame, ct,
            lane_tracker, frame_idx, lane_mask,
            turn_interpreter, turn_input_size, turn_hist,
            do_detect=do_detect, prev_rects=last_rects, last_turn=last_turn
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

        cv2.imshow("Lane + Detection(Skipped) + Tracking + Turn(Skipped&TopK)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

