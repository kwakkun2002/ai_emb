import cv2
import numpy as np
import time
from PIL import Image
from pycoral.adapters import common
from pycoral.adapters import detect
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter

# --- 설정 ---
MODEL_PATH = 'ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite'
LABEL_PATH = 'coco_labels.txt'
THRESHOLD = 0.5
CAMERA_ID = 0

# 깜빡이 감지 민감도 설정
# 노란색/주황색 범위 (HSV 색상 공간)
LOWER_YELLOW = np.array([15, 100, 200]) # Hue(색상), Sat(채도), Val(밝기) - 밝은 노랑만
UPPER_YELLOW = np.array([35, 255, 255])
MIN_PIXEL_COUNT = 10  # 이 개수 이상의 노란 픽셀이 있어야 '켜짐'으로 인정

def detect_lanes(frame):
    """기초 차선 인식 (이전과 동일)"""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)
    polygon = np.array([[(0, height), (width // 2, height // 2), (width, height)]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    masked_edges = cv2.bitwise_and(edges, mask)
    
    lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180, 50, minLineLength=50, maxLineGap=100)
    
    line_image = np.zeros_like(frame)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 5)
            
    return cv2.addWeighted(frame, 0.8, line_image, 1, 1)

def check_turn_signals(frame, bbox):
    """
    자동차 바운딩 박스 내에서 좌/우 깜빡이(밝은 노란색) 감지
    (수정됨: 좌표가 화면 밖으로 나가는 에러 방지 추가)
    """
    # 전체 화면 크기 가져오기
    frame_h, frame_w = frame.shape[:2]
    
    xmin, ymin, xmax, ymax = bbox

    # 1. [중요] 좌표가 화면 밖으로 나가지 않게 잡아주기 (Clamping)
    xmin = max(0, xmin)
    ymin = max(0, ymin)
    xmax = min(frame_w, xmax)
    ymax = min(frame_h, ymax)

    w = xmax - xmin
    h = ymax - ymin
    
    # 2. 자르고 난 크기가 유효한지 한 번 더 체크
    if w <= 5 or h <= 5: # 너무 작은 박스(5픽셀 미만)는 무시
        return None

    # 자동차 영역 추출
    car_roi = frame[ymin:ymax, xmin:xmax]
    
    # 3. [안전장치] 혹시라도 이미지가 비어있으면 바로 리턴 (에러 방지 핵심)
    if car_roi.size == 0:
        return None

    try:
        # HSV로 변환 (색상 감지를 위해)
        hsv = cv2.cvtColor(car_roi, cv2.COLOR_BGR2HSV)
    except cv2.error:
        # 만약 여기서 또 에러가 나면 그냥 무시하고 넘어감
        return None
    
    # 노란색 마스크 생성
    mask = cv2.inRange(hsv, LOWER_YELLOW, UPPER_YELLOW)
    
    # 좌/우 영역 분리 (차량의 하단 절반만 사용)
    left_roi = mask[int(h/2):, 0:int(w/2)]
    right_roi = mask[int(h/2):, int(w/2):]

    left_on = cv2.countNonZero(left_roi) > MIN_PIXEL_COUNT
    right_on = cv2.countNonZero(right_roi) > MIN_PIXEL_COUNT
    
    if left_on and right_on:
        return "Warning (Both)"
    elif left_on:
        return "Left Turn <"
    elif right_on:
        return "Right Turn >"
    else:
        return None

def main():
    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    labels = read_label_file(LABEL_PATH)

    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(3, 640)
    cap.set(4, 480)

    print("시스템 시작... (종료: q)")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # 1. 차선 인식 (시각적 효과)
        frame = detect_lanes(frame)

        # 2. 객체 인식 (Coral AI)
        cv2_im_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(cv2_im_rgb)
        _, scale = common.set_resized_input(interpreter, pil_im.size, lambda size: pil_im.resize(size, Image.ANTIALIAS))
        interpreter.invoke()
        objs = detect.get_objects(interpreter, THRESHOLD, scale)

        for obj in objs:
            # 자동차(Car), 버스(Bus), 트럭(Truck)일 때만 깜빡이 검사
            # COCO ID: Car(2), Bus(5), Truck(7) -> labels 파일에 따라 다를 수 있으니 이름으로 확인
            label_name = labels.get(obj.id, str(obj.id)).lower()
            
            bbox = obj.bbox
            xmin, ymin, xmax, ymax = bbox
            
            # 기본 박스 그리기 (빨강)
            color = (0, 0, 255) 
            signal_status = None
            
            if 'car' in label_name or 'bus' in label_name or 'truck' in label_name:
                # 3. 깜빡이 감지 로직 실행
                signal_status = check_turn_signals(frame, (xmin, ymin, xmax, ymax))
                
                if signal_status:
                    color = (0, 255, 255) # 깜빡이 켜지면 노란 박스로 변경
            
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
            
            # 라벨 출력
            display_text = f"{labels.get(obj.id, str(obj.id))}"
            if signal_status:
                display_text += f" [{signal_status}]"
                
            cv2.putText(frame, display_text, (xmin, ymin - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.imshow('Car + Lane + Signal', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
