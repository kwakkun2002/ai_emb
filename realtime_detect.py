import cv2
import time
from PIL import Image
from pycoral.adapters import common
from pycoral.adapters import detect
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter

# --- 설정 ---
MODEL_PATH = 'ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite'
LABEL_PATH = 'coco_labels.txt'
THRESHOLD = 0.5   # 50% 이상 확실할 때만 표시
CAMERA_ID = 0     # 웹캠이 안 켜지면 1로 바꿔보세요

def main():
    # 1. Edge TPU 모델 로드
    print("모델을 로딩 중입니다...")
    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    labels = read_label_file(LABEL_PATH)

    # 2. 카메라 초기화
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return

    print("카메라 시작! (종료하려면 'q'를 누르세요)")

    fps_start_time = time.time()
    fps_counter = 0
    fps_text = "FPS: 0"

    while True:
        # 3. 프레임 읽기
        ret, frame = cap.read()
        if not ret:
            break

        # 4. OpenCV(BGR) 이미지를 PIL(RGB) 이미지로 변환
        # (Coral은 RGB 형식을 원합니다)
        cv2_im = frame
        cv2_im_rgb = cv2.cvtColor(cv2_im, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(cv2_im_rgb)

        # 5. 입력 크기 조정 및 추론 (ANTIALIAS 적용됨)
        _, scale = common.set_resized_input(
            interpreter, pil_im.size, lambda size: pil_im.resize(size, Image.ANTIALIAS))
        interpreter.invoke()
        objs = detect.get_objects(interpreter, THRESHOLD, scale)

        # 6. 결과 그리기 (OpenCV 기능 사용)
        for obj in objs:
            bbox = obj.bbox
            
            # 박스 그리기
            xmin, ymin, xmax, ymax = bbox
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)

            # 텍스트(라벨 + 확률) 표시
            label_name = labels.get(obj.id, str(obj.id))
            percent = int(100 * obj.score)
            label_text = f'{label_name} ({percent}%)'
            
            # 텍스트 배경 박스 (가독성 위해)
            label_size, base_line = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (xmin, ymin - label_size[1] - 10), (xmin + label_size[0], ymin), (0, 255, 0), -1)
            cv2.putText(frame, label_text, (xmin, ymin - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # 7. FPS 계산 및 표시
        fps_counter += 1
        if (time.time() - fps_start_time) > 1:
            fps = fps_counter / (time.time() - fps_start_time)
            fps_text = f"FPS: {fps:.1f}"
            fps_counter = 0
            fps_start_time = time.time()
        
        cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # 8. 화면 출력
        cv2.imshow('Coral Real-time Object Detection', frame)

        # 'q' 키를 누르면 종료
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 정리
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
