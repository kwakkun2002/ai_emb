import argparse
import cv2
import numpy as np
import time
import sys
import math
from PIL import Image
from collections import defaultdict, OrderedDict

from pycoral.adapters import common, detect
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter


# =========================
# 설정 (원하면 CLI로도 바꿀 수 있게 해둠)
# =========================
MODEL_PATH = "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite"
LABEL_PATH = "coco_labels.txt"
THRESHOLD = 0.5

DETECT_INTERVAL = 3         # SSD를 N프레임에 1번만
TURN_INFER_INTERVAL = 3     # turn 분류도 N프레임에 1번만
TOPK_TURN = 1               # 가까운 차량 TOPK대만 turn 분류
LANE_UPDATE_INTERVAL = 8    # 차선 업데이트 주기

CAM_W, CAM_H = 800, 480
FPS_TEXT_POS = (CAM_W - 180, 30)

# ✅ Turn classifier (EdgeTPU) - 4-class
TURN_MODEL_PATH = "both_left_off_right_edgetpu_1126.tflite"
TURN_LABELS = ["both", "left", "off", "right"]
TURN_SCORE_TH = 0.3  # on-score 기준 임계값

# ✅ ALERT 파라미터 (lane-mask와 bbox 겹침)
LANE_OVERLAP_MIN_PIXELS = 80
LANE_OVERLAP_MIN_RATIO  = 0.002
LANE_RED_THRESH = 120

ALERT_COOLDOWN_SEC = 1.0
ENABLE_BEEP = True


# =========================
# Turn Post-Processing (네가 준 그대로)
# =========================
class TurnPostProcessor:
    def __init__(self, fps, on_sec=0.1, off_sec=0.6, conf_th=0.6):
        self.on_th  = max(1, int(math.ceil(on_sec  * fps)))
        self.off_th = max(1, int(math.ceil(off_sec * fps)))
        self.conf_th = conf_th
        self.active = defaultdict(lambda: "off")
        self.off_cnt = defaultdict(int)
        self.run_label = defaultdict(lambda: None)
        self.run_len = defaultdict(int)

    def update(self, track_id, label, conf):
        if conf < self.conf_th:
            label = "unknown"
        label = (label or "unknown").lower()

        if self.run_label[track_id] == label:
            self.run_len[track_id] += 1
        else:
            self.run_label[track_id] = label
            self.run_len[track_id] = 1

        cur = self.active[track_id]

        if cur == "off":
            if label in {"left","right","both"} and self.run_len[track_id] >= self.on_th:
                self.active[track_id] = label
                self.off_cnt[track_id] = 0
            return self.active[track_id]

        if label == cur:
            self.off_cnt[track_id] = 0
            return self.active[track_id]

        if label == "off":
            self.off_cnt[track_id] += 1
            if self.off_cnt[track_id] >= self.off_th:
                self.active[track_id] = "off"
                self.off_cnt[track_id] = 0
            return self.active[track_id]

        if label in {"left","right","both"} and self.run_len[track_id] >= self.on_th:
            self.active[track_id] = label
            self.off_cnt[track_id] = 0
        return self.active[track_id]


# =========================
# tracker (tracker.py 없어도 되는 fallback)
#   - 반환: {id: (cx, cy)}
# =========================
try:
    from tracker import CentroidTracker  # 너가 쓰던 tracker.py 있으면 이거 사용
except Exception:
    class CentroidTracker:
        def __init__(self, maxDisappeared=5, maxDistance=60):
            self.nextObjectID = 0
            self.objects = OrderedDict()     # id -> (cx, cy)
            self.disappeared = OrderedDict() # id -> count
            self.maxDisappeared = maxDisappeared
            self.maxDistance = maxDistance

        def _register(self, centroid):
            self.objects[self.nextObjectID] = centroid
            self.disappeared[self.nextObjectID] = 0
            self.nextObjectID += 1

        def _deregister(self, objectID):
            self.objects.pop(objectID, None)
            self.disappeared.pop(objectID, None)

        @staticmethod
        def _to_xyxy(r):
            # r: tuple or BBox-like
            if hasattr(r, "xmin"):
                return int(r.xmin), int(r.ymin), int(r.xmax), int(r.ymax)
            x1, y1, x2, y2 = r
            return int(x1), int(y1), int(x2), int(y2)

        def update(self, rects):
            if len(rects) == 0:
                for objectID in list(self.disappeared.keys()):
                    self.disappeared[objectID] += 1
                    if self.disappeared[objectID] > self.maxDisappeared:
                        self._deregister(objectID)
                return dict(self.objects)

            inputCentroids = np.zeros((len(rects), 2), dtype="int")
            for (i, r) in enumerate(rects):
                x1, y1, x2, y2 = self._to_xyxy(r)
                cX = int((x1 + x2) / 2.0)
                cY = int((y1 + y2) / 2.0)
                inputCentroids[i] = (cX, cY)

            if len(self.objects) == 0:
                for i in range(0, len(inputCentroids)):
                    self._register(tuple(inputCentroids[i]))
                return dict(self.objects)

            objectIDs = list(self.objects.keys())
            objectCentroids = np.array(list(self.objects.values()))

            D = np.linalg.norm(objectCentroids[:, None, :] - inputCentroids[None, :, :], axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows = set()
            usedCols = set()

            for (row, col) in zip(rows, cols):
                if row in usedRows or col in usedCols:
                    continue
                if D[row, col] > self.maxDistance:
                    continue
                objectID = objectIDs[row]
                self.objects[objectID] = tuple(inputCentroids[col])
                self.disappeared[objectID] = 0
                usedRows.add(row)
                usedCols.add(col)

            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            unusedCols = set(range(0, len(inputCentroids))).difference(usedCols)

            if D.shape[0] >= len(inputCentroids):
                for row in unusedRows:
                    objectID = objectIDs[row]
                    self.disappeared[objectID] += 1
                    if self.disappeared[objectID] > self.maxDisappeared:
                        self._deregister(objectID)
            else:
                for col in unusedCols:
                    self._register(tuple(inputCentroids[col]))

            return dict(self.objects)


# =========================
# LaneTracker (너 코드 그대로)
# =========================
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


# =========================
# Lane overlap helper (너 코드 그대로)
# =========================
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


# =========================
# Turn inference helper (전체 확률 추출)
# =========================
def _softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-9)

def infer_turn(turn_interpreter, turn_input_size, crop_bgr):
    tw, th = turn_input_size
    probs = {lab: 0.0 for lab in TURN_LABELS}

    if crop_bgr.shape[0] < 30 or crop_bgr.shape[1] < 30:
        return probs

    crop_resized = cv2.resize(crop_bgr, (tw, th))
    crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)

    common.set_input(turn_interpreter, crop_rgb)
    turn_interpreter.invoke()

    out = common.output_tensor(turn_interpreter, 0).flatten()
    od = turn_interpreter.get_output_details()[0]
    scale, zero = od.get("quantization", (1.0, 0))

    x = out.astype(np.float32)
    # dequant if needed
    if scale and scale > 0 and (out.dtype in (np.uint8, np.int8, np.int16, np.int32)):
        x = scale * (x - float(zero))

    # 확률/로짓 구분(대충)
    s = float(x.sum())
    if np.any(x < -0.5) or np.any(x > 1.5) or abs(s - 1.0) > 0.25:
        x = _softmax(x)
    else:
        x = np.clip(x, 0.0, 1.0)
        x = x / (x.sum() + 1e-9)

    for i, lab in enumerate(TURN_LABELS):
        if i < len(x):
            probs[lab] = float(x[i])

    return probs


# =========================
# PIL resample 호환
# =========================
def _pil_resample():
    try:
        return Image.Resampling.LANCZOS
    except Exception:
        return Image.ANTIALIAS


# =========================
# 메인 프레임 처리
# =========================
def process_frame(det_interpreter, det_labels, frame, ct,
                  lane_tracker, frame_idx, lane_mask,
                  turn_interpreter, turn_input_size,
                  last_turn_probs, last_alert_time,
                  turn_pp,
                  do_detect=True, prev_rects=None):

    orig = frame
    H, W = orig.shape[:2]

    # ------------------- 차량 검출 (프레임 스킵) -------------------
    if do_detect:
        rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)

        _, scale = common.set_resized_input(
            det_interpreter, pil.size,
            lambda s: pil.resize(s, _pil_resample())
        )
        det_interpreter.invoke()
        objs = detect.get_objects(det_interpreter, THRESHOLD, scale)

        rects = []
        for obj in objs:
            name = det_labels.get(obj.id, "").lower()
            if ("car" in name) or ("truck" in name) or ("bus" in name):
                bb = obj.bbox
                # BBox -> (x1,y1,x2,y2)
                rects.append((int(bb.xmin), int(bb.ymin), int(bb.xmax), int(bb.ymax)))
    else:
        rects = prev_rects or []

    # ------------------- 추적 -------------------
    objects = ct.update(rects)   # {id: (cx, cy)}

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
        md = 1e9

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

            raw_pred = max(probs, key=probs.get)
            raw_conf = float(probs[raw_pred])

            # ✅ off 말고 on-score(=left/right/both 최대치)
            on_score = float(max(probs.get("left", 0.0), probs.get("right", 0.0), probs.get("both", 0.0)))

            # ✅ 안정화 라벨
            stable_pred = turn_pp.update(id_, raw_pred, raw_conf)

            # ✅ 색상: stable 기준
            if stable_pred == "left":
                color = (255, 0, 0)
            elif stable_pred == "right":
                color = (0, 0, 255)
            elif stable_pred == "both":
                color = (0, 255, 255)
            elif stable_pred == "unknown":
                color = (128, 128, 128)
            else:
                color = (0, 255, 0)

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.circle(vis, (cx, cy), 4, color, -1)

            text = f"ID:{id_} {stable_pred} on={on_score:.2f} | raw:{raw_pred}({raw_conf:.2f})"
            cv2.putText(vis, text, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # ------------------- ✅ ALERT 조건: stable + on_score -------------------
            turn_on = (stable_pred in ("left", "right", "both")) and (on_score >= TURN_SCORE_TH)
            overlapped, ov_ratio, ov_hits = lane_overlap(lane_mask, (x1, y1, x2, y2))

            if turn_on and overlapped:
                alert_color = (0, 0, 255)

                cv2.rectangle(vis, (x1, y1), (x2, y2), alert_color, 3)
                draw_turn_arrow(vis, cx, cy, stable_pred, alert_color)

                msg = f"ALERT! ID:{id_} -> {stable_pred.upper()}"
                cv2.putText(vis, msg, (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, alert_color, 4)
                cv2.putText(vis, msg, (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

                now_t = time.time()
                if now_t - last_alert_time[id_] >= ALERT_COOLDOWN_SEC:
                    if ENABLE_BEEP:
                        sys.stdout.write("\a")
                        sys.stdout.flush()
                    print(f"[ALERT] ID={id_}, dir={stable_pred}, on={on_score:.2f}, raw={raw_pred}:{raw_conf:.2f}, "
                          f"lane_overlap={ov_ratio:.4f} ({ov_hits}px)", flush=True)
                    last_alert_time[id_] = now_t

    return vis, lane_mask, rects


# =========================
# 메인
# =========================
def main():
    global MODEL_PATH, LABEL_PATH, THRESHOLD
    global DETECT_INTERVAL, TURN_INFER_INTERVAL, TOPK_TURN, LANE_UPDATE_INTERVAL
    global TURN_MODEL_PATH, TURN_SCORE_TH

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str)
    parser.add_argument("--video", type=str)

    parser.add_argument("--det_model", type=str, default=MODEL_PATH)
    parser.add_argument("--label_path", type=str, default=LABEL_PATH)
    parser.add_argument("--det_th", type=float, default=THRESHOLD)

    parser.add_argument("--turn_model", type=str, default=TURN_MODEL_PATH)
    parser.add_argument("--turn_th", type=float, default=TURN_SCORE_TH)

    parser.add_argument("--detect_interval", type=int, default=DETECT_INTERVAL)
    parser.add_argument("--turn_interval", type=int, default=TURN_INFER_INTERVAL)
    parser.add_argument("--topk_turn", type=int, default=TOPK_TURN)
    parser.add_argument("--lane_interval", type=int, default=LANE_UPDATE_INTERVAL)

    # post-processing
    parser.add_argument("--pp_fps", type=float, default=30.0)
    parser.add_argument("--pp_on_sec", type=float, default=0.1)
    parser.add_argument("--pp_off_sec", type=float, default=0.6)
    parser.add_argument("--pp_conf_th", type=float, default=None, help="default=turn_th")

    args = parser.parse_args()

    # apply args -> globals used in funcs
    MODEL_PATH = args.det_model
    LABEL_PATH = args.label_path
    THRESHOLD = args.det_th

    DETECT_INTERVAL = args.detect_interval
    TURN_INFER_INTERVAL = args.turn_interval
    TOPK_TURN = args.topk_turn
    LANE_UPDATE_INTERVAL = args.lane_interval

    TURN_MODEL_PATH = args.turn_model
    TURN_SCORE_TH = args.turn_th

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
    last_alert_time = defaultdict(lambda: 0.0)

    # FPS overlay
    fps_t = time.time()
    fps_c = 0
    fps_text = "FPS:0"

    # 이미지 모드
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise RuntimeError(f"failed to read image: {args.image}")

        # post-proc fps는 이미지면 그냥 pp_fps 사용
        pp_conf = args.pp_conf_th if args.pp_conf_th is not None else TURN_SCORE_TH
        turn_pp = TurnPostProcessor(args.pp_fps, args.pp_on_sec, args.pp_off_sec, pp_conf)

        vis, _, _ = process_frame(
            det_interpreter, det_labels, frame, ct,
            lane_tracker, 0, None,
            turn_interpreter, turn_input_size,
            last_turn_probs, last_alert_time,
            turn_pp,
            do_detect=True, prev_rects=None
        )
        cv2.imwrite("result.jpg", vis)
        print("Saved result.jpg")
        return

    # 비디오 또는 카메라
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError(f"failed to open video: {args.video}")
        print("[Video Mode]")
    else:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        if not cap.isOpened():
            raise RuntimeError("failed to open camera")
        print("[Camera Mode]")

    # post-proc fps: 비디오면 파일 fps 우선
    fps_for_pp = args.pp_fps
    if args.video:
        f = cap.get(cv2.CAP_PROP_FPS)
        if f is not None and f > 1:
            fps_for_pp = float(f)

    pp_conf = args.pp_conf_th if args.pp_conf_th is not None else TURN_SCORE_TH
    turn_pp = TurnPostProcessor(fps_for_pp, args.pp_on_sec, args.pp_off_sec, pp_conf)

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
            turn_pp,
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

        cv2.imshow("Lane + Detection + Tracking + Turn(Post) + ALERT", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

