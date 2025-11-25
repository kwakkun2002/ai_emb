import os
import pathlib
from PIL import Image
from PIL import ImageDraw
from pycoral.adapters import common
from pycoral.adapters import detect
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter

# --- 설정 ---
MODEL_PATH = 'ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite'
LABEL_PATH = 'coco_labels.txt'
INPUT_IMAGE = 'real_street.jpg'
OUTPUT_IMAGE = 'result_image.jpg'
THRESHOLD = 0.4

def main():
    # 1. Edge TPU 인터프리터 초기화
    try:
        interpreter = make_interpreter(MODEL_PATH)
        interpreter.allocate_tensors()
    except Exception as e:
        print(f"Error: Could not find Edge TPU or model file path is incorrect.\nDetails: {e}")
        return

    # 2. 라벨 읽기
    try:
        labels = read_label_file(LABEL_PATH)
    except:
        print("Warning: Label file not found, displaying as IDs.")
        labels = {}

    # 3. 이미지 불러오기 및 리사이즈
    if not os.path.exists(INPUT_IMAGE):
        print(f"Error: {INPUT_IMAGE} file not found.")
        return

    image = Image.open(INPUT_IMAGE)

    if image.mode != 'RGB':
        image = image.convert('RGB')

    # [수정된 부분] Image.Resampling.LANCZOS -> Image.ANTIALIAS
    _, scale = common.set_resized_input(
        interpreter, image.size, lambda size: image.resize(size, Image.ANTIALIAS))

    # 4. 추론 실행
    print("Computing...")
    interpreter.invoke()

    # 5. 결과 가져오기
    objs = detect.get_objects(interpreter, THRESHOLD, scale)
    print(f"Number of objects detected: {len(objs)}")

    # 6. 결과 그리기
    draw = ImageDraw.Draw(image)
    for obj in objs:
        bbox = obj.bbox
        draw.rectangle([(bbox.xmin, bbox.ymin), (bbox.xmax, bbox.ymax)],
                       outline='red', width=5)

        label_name = labels.get(obj.id, str(obj.id))
        print(f"  - {label_name}: {obj.score:.2f}")
        draw.text((bbox.xmin + 10, bbox.ymin + 10),
                  f'{label_name}\n{obj.score:.2f}', fill='red')

    # 7. 저장
    image.save(OUTPUT_IMAGE)
    print(f"Result saved to {OUTPUT_IMAGE}.")

if __name__ == '__main__':
    main()
