import argparse
import time
import math
from collections import defaultdict, deque

import cv2
import numpy as np

from pycoral.utils.edgetpu import make_interpreter
from pycoral.adapters import common, detect


# ---------------------------
# Post Processing (너가 준 것 그대로)
# ---------------------------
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


# ---------------------------
# 아주 간단한 Centroid Tracker
# ---------------------------
class CentroidTracker:
    def __init__(self, max_lost=15, dist_th=80):
        self.next_id = 0
        self.objects = {}     # id -> (cx, cy)
        self.lost = {}        # id -> lost_frames
        self.max_lost = max_lost
        self.dist_th = dist_th

    def _register(self, c):
        oid = self.next_id
        self.next_id += 1
        self.objects[oid] = c
        self.lost[oid] = 0
        return oid

    def _deregister(self, oid):
        self.objects.pop(oid, None)
        self.lost.pop(oid, None)

    def update(self, rects):
        # rects: [(x1,y1,x2,y2), ...]
        if len(rects) == 0:
            for oid in list(self.lost.keys()):
                self.lost[oid] += 1
                if self.lost[oid] > self.max_lost:
                    self._deregister(oid)
            return {}

        centroids = np.array([((x1+x2)//2, (y1+y2)//2) for x1,y1,x2,y2 in rects], dtype=np.int32)

        if len(self.objects) == 0:
            out = {}
            for i, c in enumerate(centroids):
                oid = self._register(tuple(c))
                out[oid] = rects[i]
            return out

        obj_ids = list(self.objects.keys())
        obj_cs  = np.array([self.objects[oid] for oid in obj_ids], dtype=np.int32)

        # 거리 매칭
        D = np.linalg.norm(obj_cs[:, None, :] - centroids[None, :, :], axis=2)
        used_obj = set()
        used_det = set()
        out = {}

        # 가장 가까운 것부터 greedy
        pairs = [(i, j, D[i, j]) for i in range(D.shape[0]) for j in range(D.shape[1])]
        pairs.sort(key=lambda x: x[2])

        for i, j, dist in pairs:
            if i in used_obj or j in used_det:
                continue
            if dist > self.dist_th:
                continue
            oid = obj_ids[i]
            self.objects[oid] = tuple(centroids[j])
            self.lost[oid] = 0
            used_obj.add(i)
            used_det.add(j)
            out[oid] = rects[j]

        # 매칭 안 된 기존 객체는 lost++
        for i, oid in enumerate(obj_ids):
            if i not in used_obj:
                self.lost[oid] += 1
                if self.lost[oid] > self.max_lost:
                    self._deregister(oid)

        # 새 detection은 register
        for j in range(len(rects)):
            if j not in used_det:
                oid = self._register(tuple(centroids[j]))
                out[oid] = rects[j]

        return out


# ---------------------------
# TFLite output -> probs
# ---------------------------
def get_probs(interpreter):
    out = common.output_tensor(interpreter, 0).flatten()
    details = interpreter.get_output_details()[0]
    scale, zero = details.get("quantization", (1.0, 0))
    if scale and scale > 0:
        probs = scale * (out.astype(np.float32) - float(zero))
    else:
        probs = out.astype(np.float32)
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="0", help="0 for webcam, or path to video file")
    ap.add_argument("--det_model", required=True)
    ap.add_argument("--turn_model", required=True)
    ap.add_argument("--det_th", type=float, default=0.5)
    ap.add_argument("--turn_th", type=float, default=0.6)
    ap.add_argument("--det_interval", type=int, default=3)
    ap.add_argument("--turn_interval", type=int, default=2)
    ap.add_argument("--fps", type=float, default=30.0, help="for post-processing thresholds")
    args = ap.parse_args()

    # ✅ 네 모델 class order(학습 로그 기준)
    TURN_CLASSES = ["both", "left", "off", "right"]

    det_itp = make_interpreter(args.det_model); det_itp.allocate_tensors()
    turn_itp = make_interpreter(args.turn_model); turn_itp.allocate_tensors()

    det_w, det_h = common.input_size(det_itp)
    cls_w, cls_h = common.input_size(turn_itp)

    cap = cv2.VideoCapture(0 if args.video == "0" else args.video)
    if not cap.isOpened():
        raise RuntimeError("VideoCapture open failed")

    tracker = CentroidTracker(max_lost=12, dist_th=90)
    pp = TurnPostProcessor(fps=args.fps, on_sec=0.1, off_sec=0.6, conf_th=args.turn_th)

    # track_id -> (raw_label, raw_conf, probs)
    last_pred = defaultdict(lambda: ("off", 1.0, None))

    t0 = time.time()
    frame_idx = 0
    fps_q = deque(maxlen=30)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        H, W = frame.shape[:2]
        frame_idx += 1

        # 1) detection (interval)
        rects = []
        if frame_idx % args.det_interval == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            inp = cv2.resize(rgb, (det_w, det_h))
            common.set_input(det_itp, inp)
            det_itp.invoke()
            objs = detect.get_objects(det_itp, args.det_th)

            sx = W / det_w
            sy = H / det_h

            for o in objs:
                # COCO: 3=car, 6=bus, 8=truck 등. 여기선 널널하게 bbox만 씀 (차량 외 섞이면 class_id 필터 추가)
                bb = o.bbox
                x1 = int(bb.xmin * sx); y1 = int(bb.ymin * sy)
                x2 = int(bb.xmax * sx); y2 = int(bb.ymax * sy)

                # clamp
                x1 = max(0, min(W-1, x1)); x2 = max(0, min(W-1, x2))
                y1 = max(0, min(H-1, y1)); y2 = max(0, min(H-1, y2))
                if x2 <= x1 or y2 <= y1:
                    continue
                rects.append((x1, y1, x2, y2))

        # 2) tracker update
        tracked = tracker.update(rects)  # {id: rect}

        # 3) turn inference (interval) for each tracked car
        do_turn = (frame_idx % args.turn_interval == 0)
        for tid, (x1, y1, x2, y2) in tracked.items():
            if do_turn:
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crop_inp = cv2.resize(crop_rgb, (cls_w, cls_h)).astype(np.uint8)

                common.set_input(turn_itp, crop_inp)
                turn_itp.invoke()
                probs = get_probs(turn_itp)

                k = int(np.argmax(probs))
                raw_label = TURN_CLASSES[k] if k < len(TURN_CLASSES) else "unknown"
                raw_conf = float(probs[k])
                last_pred[tid] = (raw_label, raw_conf, probs)

            raw_label, raw_conf, probs = last_pred[tid]
            stable = pp.update(tid, raw_label, raw_conf)

            # 4) draw
            color = (0, 255, 0)
            if stable == "left":
                color = (255, 0, 0)
            elif stable == "right":
                color = (0, 0, 255)
            elif stable == "both":
                color = (0, 255, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            txt = f"ID{tid} {stable} | raw:{raw_label}:{raw_conf:.2f}"
            cv2.putText(frame, txt, (x1, max(20, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # FPS 표시
        now = time.time()
        fps_q.append(now)
        if len(fps_q) >= 2:
            fps = (len(fps_q)-1) / (fps_q[-1]-fps_q[0] + 1e-9)
            cv2.putText(frame, f"FPS {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        cv2.imshow("turn", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

