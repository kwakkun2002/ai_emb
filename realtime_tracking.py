import argparse
import cv2
import numpy as np
import time
import os
from PIL import Image
from collections import deque  # 깜빡이 기록용

from pycoral.adapters import common
from pycoral.adapters import detect
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter

# Tracking (NumPy 버전 tracker.py가 같은 폴더에 있어야 함)
from tracker import CentroidTracker

# --- 설정 ---
MODEL_PATH = 'ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite'
LABEL_PATH = 'coco_labels.txt'
INPUT_IMAGE = 'real_street.jpg'
OUTPUT_IMAGE = 'result_image.jpg'
THRESHOLD = 0.5
CAMERA_ID = 0

# --------------------------
# [NEW] 깜빡이 모니터 클래스
# --------------------------
class BlinkerMonitor:
    def __init__(self, history_len=10, threshold=10):
        # 차 ID별 밝기 기록 { car_id: {'left': deque(), 'right': deque()} }
        self.history = {}
        self.history_len = history_len
        self.threshold = threshold  # 밝기 표준편차 임계값 (이보다 크면 깜빡임)

    def update(self, frame, car_id, bbox):
        # 화면 크기 확인
        h_img, w_img = frame.shape[:2]
        xmin, ymin, xmax, ymax = bbox

        # [중요] 좌표가 화면 밖으로 나가지 않게 보정 (Clamping)
        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(w_img, xmax), min(h_img, ymax)

        w = xmax - xmin
        h = ymax - ymin

        # 너무 작으면 분석 불가
        if w < 20 or h < 20: return None

        # 차의 하단(램프 위치 추정) 영역 설정
        lamp_y = int(ymin + (h * 0.6))
        
        # 좌/우 램프 영역 추출
        left_roi = frame[lamp_y:ymax, xmin:int(xmin + w * 0.25)]
        right_roi = frame[lamp_y:ymax, int(xmax - w * 0.25):xmax]

        # ROI가 비어있으면 패스
        if left_roi.size == 0 or right_roi.size == 0: return None

        # 흑백 변환 후 평균 밝기 계산
        try:
            l_val = np.mean(cv2.cvtColor(left_roi, cv2.COLOR_BGR2GRAY))
            r_val = np.mean(cv2.cvtColor(right_roi, cv2.COLOR_BGR2GRAY))
        except cv2.error:
            return None

        # 기록 저장 (ID별로 큐 생성)
        if car_id not in self.history:
            self.history[car_id] = {
                'left': deque(maxlen=self.history_len),
                'right': deque(maxlen=self.history_len)
            }

        self.history[car_id]['left'].append(l_val)
        self.history[car_id]['right'].append(r_val)

        # 데이터가 충분히 모였을 때 표준편차 분석
        status = []
        if len(self.history[car_id]['left']) == self.history_len:
            l_std = np.std(self.history[car_id]['left'])
            r_std = np.std(self.history[car_id]['right'])

            if l_std > self.threshold: status.append("L <")
            if r_std > self.threshold: status.append("> R")

        return " ".join(status) if status else None

    def cleanup(self, active_ids):
        # 추적에서 사라진 ID는 메모리에서 삭제
        tracked_keys = list(self.history.keys())
        for key in tracked_keys:
            if key not in active_ids:
                del self.history[key]


# --------------------------
# 차선 인식 함수
# --------------------------
def detect_lanes(frame):
    height, width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)
    polygon = np.array([[
        (0, height),
        (width // 2, height // 2),
        (width, height)
    ]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    masked_edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180, 50, minLineLength=50, maxLineGap=100)
    line_image = np.zeros_like(frame)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 5)

    combined_image = cv2.addWeighted(frame, 0.8, line_image, 1, 1)
    return combined_image


# --------------------------
# 객체 인식 + 추적 + 깜빡이 처리 함수
# --------------------------
def process_frame(interpreter, labels, frame, ct, blinker_monitor):
    # --- PART 1: 차선 인식 ---
    frame = detect_lanes(frame)

    # --- PART 2: EdgeTPU 객체 탐지 ---
    cv2_im_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(cv2_im_rgb)

    _, scale = common.set_resized_input(
        interpreter, pil_im.size, lambda size: pil_im.resize(size, Image.ANTIALIAS)
    )
    interpreter.invoke()
    objs = detect.get_objects(interpreter, THRESHOLD, scale)

    rects = []  # 추적 대상 박스 리스트

    # 탐지된 객체 중 차량만 필터링
    for obj in objs:
        xmin, ymin, xmax, ymax = obj.bbox
        label_name = labels.get(obj.id, str(obj.id)).lower()

        if 'car' in label_name or 'bus' in label_name or 'truck' in label_name:
            rects.append((xmin, ymin, xmax, ymax))
        
        # (디버깅용) 모든 인식된 객체에 아주 얇은 초록 박스
        # cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 1)

    # --- PART 3: 추적기 업데이트 ---
    # objects 딕셔너리 반환 -> {ID: (centerX, centerY)}
    objects = ct.update(rects)

    # --- PART 4: 깜빡이 모니터 정리 (사라진 차 삭제) ---
    blinker_monitor.cleanup(objects.keys())

    # --- PART 5: 결과 매칭 및 그리기 ---
    # 추적기는 중심점만 가지고 있으므로, 원본 박스(rects)와 매칭해야 그림을 그릴 수 있음
    for (objectID, centroid) in objects.items():
        
        # 현재 프레임의 rects 중에서 이 centroid와 가장 가까운 박스를 찾음
        closest_rect = None
        min_dist = 99999
        
        for rect in rects:
            cx = (rect[0] + rect[2]) // 2
            cy = (rect[1] + rect[3]) // 2
            # 거리 계산
            d = np.sqrt((cx - centroid[0])**2 + (cy - centroid[1])**2)
            if d < min_dist:
                min_dist = d
                closest_rect = rect
        
        # 매칭된 박스가 있고 거리가 가까우면(50픽셀 이내) 그리기
        if closest_rect and min_dist < 50:
            xmin, ymin, xmax, ymax = closest_rect
            
            # [NEW] 깜빡이 분석 실행
            blink_status = blinker_monitor.update(frame, objectID, closest_rect)
            
            # 기본 색상 (초록)
            color = (0, 255, 0)
            text = f"ID {objectID}"
            
            # 깜빡이 감지 시 (노란색 + 텍스트 추가)
            if blink_status:
                color = (0, 255, 255) 
                text += f" [{blink_status}]"
                thickness = 3
            else:
                thickness = 2

            # 박스 및 텍스트 그리기
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, thickness)
            cv2.putText(frame, text, (xmin, ymin - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # 중심점 표시
            cv2.circle(frame, (centroid[0], centroid[1]), 4, color, -1)

    return frame


# --------------------------
# 메인 함수
# --------------------------
def main():
    parser = argparse.ArgumentParser(description='Lane + Object + Tracking + Blinker')
    parser.add_argument('--image', action='store_true', help='Use image mode')
    args = parser.parse_args()

    # 모델/라벨 로드
    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    labels = read_label_file(LABEL_PATH)

    # [NEW] 추적기 및 깜빡이 모니터 초기화
    ct = CentroidTracker(maxDisappeared=5)  # 5프레임 안 보이면 삭제
    blinker_monitor = BlinkerMonitor(history_len=10, threshold=12) 
    # threshold: 10~15 사이 조절 (낮을수록 민감)

    # --- IMAGE MODE ---
    if args.image:
        print(f"Image Mode: {INPUT_IMAGE}")
        if not os.path.exists(INPUT_IMAGE):
            print(f"Image not found: {INPUT_IMAGE}")
            return

        frame = cv2.imread(INPUT_IMAGE)
        if frame is None: return

        # 이미지 모드에서도 함수 호출 방식 동일
        result_frame = process_frame(interpreter, labels, frame, ct, blinker_monitor)
        cv2.imwrite(OUTPUT_IMAGE, result_frame)
        print(f"Saved result → {OUTPUT_IMAGE}")
        return

    # --- CAMERA MODE ---
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(3, 640)
    cap.set(4, 480)

    fps_start_time = time.time()
    fps_counter = 0
    fps_text = "FPS: 0"

    print("Camera Mode Started! (Press 'q' to quit)")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # 메인 처리 함수 호출 (ct, blinker_monitor 전달)
        frame = process_frame(interpreter, labels, frame, ct, blinker_monitor)

        # FPS 계산
        fps_counter += 1
        if (time.time() - fps_start_time) > 1:
            fps = fps_counter / (time.time() - fps_start_time)
            fps_text = f"FPS: {fps:.1f}"
            fps_counter = 0
            fps_start_time = time.time()

        cv2.putText(frame, fps_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Lane + Object + Tracking + Blinker', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
