import argparse
import cv2
import numpy as np
import time
import os
from PIL import Image
from pycoral.adapters import common
from pycoral.adapters import detect
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter

# --- 설정 ---
MODEL_PATH = 'ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite'
LABEL_PATH = 'coco_labels.txt'
INPUT_IMAGE = 'real_street.jpg'   # [추가] 입력 이미지 경로
OUTPUT_IMAGE = 'result_image.jpg'  # [추가] 결과 저장 경로
THRESHOLD = 0.5
CAMERA_ID = 0

def detect_lanes(frame):
    """
    OpenCV를 이용한 기초적인 차선 인식 함수 (Canny Edge + Hough Transform)
    """
    height, width = frame.shape[:2]

    # 1. 흑백 변환 및 블러 (노이즈 제거)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. 엣지 검출 (Canny)
    edges = cv2.Canny(blur, 50, 150)

    # 3. 관심 영역(ROI) 설정 - 화면 하단 삼각형 모양만 봄
    mask = np.zeros_like(edges)
    polygon = np.array([[
        (0, height),                # 왼쪽 아래
        (width // 2, height // 2),  # 중앙 (소실점 부근)
        (width, height)             # 오른쪽 아래
    ]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    masked_edges = cv2.bitwise_and(edges, mask)

    # 4. 직선 검출 (허프 변환)
    lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180, 50, minLineLength=50, maxLineGap=100)

    # 5. 원본 영상에 선 그리기 (파란색)
    line_image = np.zeros_like(frame)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 5) # 파란색 선, 두께 5

    # 6. 원본과 합성
    combined_image = cv2.addWeighted(frame, 0.8, line_image, 1, 1)
    return combined_image

def process_frame(interpreter, labels, frame):
    """
    단일 프레임(이미지)에 대해 차선 인식 및 객체 인식을 수행하는 함수
    """
    # --- [PART 1] 차선 인식 (CPU 처리) ---
    # frame = detect_lanes(frame)

    # --- [PART 2] 객체 인식 (TPU 처리) ---
    cv2_im_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(cv2_im_rgb)

    _, scale = common.set_resized_input(
        interpreter, pil_im.size, lambda size: pil_im.resize(size, Image.ANTIALIAS))
    interpreter.invoke()
    objs = detect.get_objects(interpreter, THRESHOLD, scale)

    for obj in objs:
        bbox = obj.bbox
        xmin, ymin, xmax, ymax = bbox

        # 빨간 박스 그리기
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 0, 255), 2)

        label_name = labels.get(obj.id, str(obj.id))
        cv2.putText(frame, label_name, (xmin, ymin - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    return frame

def main():
    # 1. 인자 파싱 설정
    parser = argparse.ArgumentParser(description='Lane and Object Detection')
    parser.add_argument('--image', action='store_true', help='Run in image mode instead of camera mode')
    args = parser.parse_args()

    # 2. TPU 모델 로드 (공통)
    try:
        interpreter = make_interpreter(MODEL_PATH)
        interpreter.allocate_tensors()
        labels = read_label_file(LABEL_PATH)
    except Exception as e:
        print(f"Error: Model or Label file issue.\n{e}")
        return

    # 3. 실행 모드 분기
    if args.image:
        # --- [모드 1] 이미지 파일 처리 ---
        print(f"Running in Image Mode. Target: {INPUT_IMAGE}")

        if not os.path.exists(INPUT_IMAGE):
            print(f"Error: Input image file '{INPUT_IMAGE}' not found.")
            return

        # 이미지 읽기
        frame = cv2.imread(INPUT_IMAGE)
        if frame is None:
            print("Error: Failed to load image.")
            return

        # 처리 실행
        result_frame = process_frame(interpreter, labels, frame)

        # 결과 저장
        cv2.imwrite(OUTPUT_IMAGE, result_frame)
        print(f"Processing complete. Result saved to {OUTPUT_IMAGE}")

    else:
        # --- [모드 2] 카메라 스트림 처리 ---
        cap = cv2.VideoCapture(CAMERA_ID)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        fps_start_time = time.time()
        fps_counter = 0
        fps_text = "FPS: 0"

        print("Starting Camera Mode! Press 'q' to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 프레임 처리 (함수로 분리하여 재사용)
            frame = process_frame(interpreter, labels, frame)

            # --- FPS 및 출력 ---
            fps_counter += 1
            if (time.time() - fps_start_time) > 1:
                fps = fps_counter / (time.time() - fps_start_time)
                fps_text = f"FPS: {fps:.1f}"
                fps_counter = 0
                fps_start_time = time.time()

            cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow('Lane + Object Detection', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
