import argparse
import cv2
import numpy as np
import time
import sys
from PIL import Image
from collections import defaultdict

from pycoral.adapters import common, detect, classify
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
DETECT_INTERVAL = 3         # SSD를 3프레임에 1번만
TURN_INFER_INTERVAL = 3     # turn 분류도 3프레임에 1번만
TOPK_TURN = 1               # 가까운 차량 TOPK대만 turn 분류
LANE_UPDATE_INTERVAL = 8    # 차선 업데이트 주기

CAM_W, CAM_H = 800, 480
FPS_TEXT_POS = (CAM_W - 180, 30)

# ✅ Turn classifier (EdgeTPU) - 4-class
TURN_MODEL_PATH = "both_left_off_right_edgetpu.tflite"
TURN_LABELS = ["both", "left", "off", "right"]
TURN_SCORE_TH = 0.6

# ✅ ALERT 파라미터 (lane-mask와 bbox 겹침)
LANE_OVERLAP_MIN_PIXELS = 80     # bbox 안에 lane 빨간 픽셀이 이 이상이면 "겹침"
LANE_OVERLAP_MIN_RATIO  = 0.002  # 또는 bbox 면적 대비 비율 기준(0.2%)
LANE_RED_THRESH = 120           # lane_mask의 빨강 채널 임계값

# ✅ Alert 쿨다운(비프/로그 스팸 방지)
ALERT_COOLDOWN_SEC = 1.0
ENABLE_BEEP = True  # 터미널에서 '\a' 비프(환경에 따라 안 울릴 수 있음)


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
# ✅ Lane overlap helper
# ---------------------------
def lane_overlap(lane_mask, bbox,
                 red_th=LANE_RED_THRESH,
                 min_pixels=LANE_OVERLAP_MIN_PIXELS,
                 min_ratio=LANE_OVERLAP_MIN_RATIO):
    x1, y1, x2, y2 = map(int, bbox)
    h, w = lane_mask.shape[:2]
    x1 = max(0, min(w - 1, x1)); x2 = max(0, min(w, x2))
    y1 = max(0, min(h - 1, y1)); y2 = max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return False, 0.0, 0

    roi = lane_mask[y1:y2, x1:x2]
    red = roi[:, :, 2]  # BGR의 R
    hits = int(np.count_nonzero(red > red_th))
    area = int((y2 - y1) * (x2 - x1))
    ratio = hits / (area + 1e-6)

    overlapped = (hits >= min_pixels) or (ratio >= min_ratio)
    return overlapped, float(ratio), hits


def draw_turn_arrow(img, cx, cy, pred, color):
    L = 45
    if pred == "left":
        cv2.arrowedLine(img, (cx, cy), (cx - L, cy), color, 3, tipLength=0.35)
    elif pred == "right":
        cv2.arrowedLine(img, (cx, cy), (cx + L, cy), color, 3, tipLength=0.35)
    elif pred == "both":
        cv2.arrowedLine(img, (cx, cy), (cx - L, cy), color, 3, tipLength=0.35)
        cv2.arrowedLine(img, (cx, cy), (cx + L, cy), color, 3, tipLength=0.35)


# ---------------------------
# ✅ Turn inference helper (probs 반환)
# ---------------------------
def infer_turn(turn_interpreter, turn_input_size, crop_bgr):
    tw, th = turn_input_size
    if crop_bgr.shape[0] < 30 or crop_bgr.shape[1] < 30:
        return {lab: 0.0 for lab in TURN_LABELS}

    crop_resized = cv2.resize(crop_bgr, (tw, th))
    crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)

    common.set_input(turn_interpreter, crop_rgb)
    turn_interpreter.invoke()

    classes = classify.get_classes(turn_interpreter, top_k=len(TURN_LABELS))
    probs = {lab: 0.0 for lab in TURN_LABELS}
    for c in classes:
        if c.id < len(TURN_LABELS):
            probs[TURN_LABELS[c.id]] = float(c.score)

    return probs


# ---------------------------
# 메인 프레임 처리
# ---------------------------
def process_frame(det_interpreter, det_labels, frame, ct,
                  lane_tracker, frame_idx, lane_mask,
                  turn_interpreter, turn_input_size,
                  last_turn_probs, last_alert_time,
                  do_detect=True, prev_rects=None):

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

    # ------------------- 차선 -------------------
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

    # ------------------- 차량별 시각화 + ALERT -------------------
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
            x2 = min(W - 1, int(x2)); y2 = min(H - 1, int(y2))
            crop = orig[y1:y2, x1:x2]

            # ✅ TOPK + 주기적으로만 추론, 나머지는 캐시 확률 사용
            if best in turn_targets and (frame_idx % TURN_INFER_INTERVAL == 0):
                probs = infer_turn(turn_interpreter, turn_input_size, crop)
                last_turn_probs[id_] = probs
            else:
                probs = last_turn_probs.get(id_, {lab: 0.0 for lab in TURN_LABELS})

            pred = max(probs, key=probs.get)
            conf = float(probs[pred])

            # ✅ 기본 박스 색
            color = (0, 165, 255) if conf >= TURN_SCORE_TH else (0, 255, 0)

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.circle(vis, (cx, cy), 4, color, -1)

            text = f"ID:{id_} {pred} ({conf:.2f})"
            cv2.putText(vis, text, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # ------------------- ✅ ALERT 조건 -------------------
            turn_on = (pred in ("left", "right", "both")) and (conf >= TURN_SCORE_TH)
            overlapped, ov_ratio, ov_hits = lane_overlap(lane_mask, (x1, y1, x2, y2))

            if turn_on and overlapped:
                alert_color = (0, 0, 255)

                # 1) bbox 강조
                cv2.rectangle(vis, (x1, y1), (x2, y2), alert_color, 3)

                # 2) 방향 화살표
                draw_turn_arrow(vis, cx, cy, pred, alert_color)

                # 3) 전역 ALERT 문구(가독성 위해 외곽선 느낌)
                msg = f"ALERT! ID:{id_} -> {pred.upper()}"
                cv2.putText(vis, msg, (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, alert_color, 4)
                cv2.putText(vis, msg, (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

                # 4) 쿨다운 걸고 콘솔/비프
                now_t = time.time()
                if now_t - last_alert_time[id_] >= ALERT_COOLDOWN_SEC:
                    if ENABLE_BEEP:
                        sys.stdout.write("\a")
                        sys.stdout.flush()
                    print(f"[ALERT] ID={id_}, dir={pred}, conf={conf:.2f}, "
                          f"lane_overlap={ov_ratio:.4f} ({ov_hits}px)", flush=True)
                    last_alert_time[id_] = now_t

    return vis, lane_mask, rects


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
    last_turn_probs = {}
    last_alert_time = defaultdict(lambda: 0.0)  # ✅ 추가

    # FPS
    fps_t = time.time()
    fps_c = 0
    fps_text = "FPS:0"

    # 이미지 모드
    if args.image:
        frame = cv2.imread(args.image)
        vis, _, _ = process_frame(
            det_interpreter, det_labels, frame, ct,
            lane_tracker, 0, None,
            turn_interpreter, turn_input_size,
            last_turn_probs, last_alert_time,
            do_detect=True, prev_rects=None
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
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        print("[Camera Mode]")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        do_detect = (frame_idx % DETECT_INTERVAL == 0)

        frame, lane_mask, last_rects = process_frame(
            det_interpreter, det_labels, frame, ct,
            lane_tracker, frame_idx, lane_mask,
            turn_interpreter, turn_input_size,
            last_turn_probs, last_alert_time,
            do_detect=do_detect, prev_rects=last_rects
        )

        # FPS 계산
        fps_c += 1
        now = time.time()
        if now - fps_t > 1:
            fps = fps_c / (now - fps_t)
            fps_text = f"FPS:{fps:.1f}"
            fps_c = 0
            fps_t = now

        cv2.putText(frame, fps_text, FPS_TEXT_POS,
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Lane + Detection + Tracking + Turn + ALERT", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

