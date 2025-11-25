import argparse
import numpy as np
from PIL import Image
from pathlib import Path
from pycoral.adapters import common, classify
from pycoral.utils.edgetpu import make_interpreter

CLASS_NAMES = ['both', 'left', 'off', 'right']  # 4개 라벨

def load_image(path, img_size=(224, 224)):
    img = Image.open(path).convert("RGB")
    img = img.resize(img_size)
    return img

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="EdgeTPU model path")
    parser.add_argument("--image_dir", type=str, required=True, help="image directory path")
    parser.add_argument("--extensions", type=str, default="jpg,jpeg,png,bmp", 
                        help="comma-separated image extensions")
    args = parser.parse_args()
    
    # 1) EdgeTPU 인터프리터 로드
    interpreter = make_interpreter(args.model)
    interpreter.allocate_tensors()
    
    input_size = common.input_size(interpreter)
    
    print("=== Model Info ===")
    print(f"Input size: {input_size}")
    print()
    
    # 2) 이미지 파일 목록 수집
    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        print(f"Error: Directory '{args.image_dir}' does not exist")
        return
    
    extensions = args.extensions.split(",")
    image_files = []
    for ext in extensions:
        image_files.extend(image_dir.glob(f"*.{ext}"))
        image_files.extend(image_dir.glob(f"*.{ext.upper()}"))
    
    image_files = sorted(list(set(image_files)))  # 중복 제거 및 정렬
    
    if not image_files:
        print(f"No image files found in '{args.image_dir}'")
        return
    
    print(f"Found {len(image_files)} image(s) in '{args.image_dir}'")
    print("=" * 60)
    print()
    
    # 3) 각 이미지에 대해 추론 수행
    for img_path in image_files:
        print(f"Processing: {img_path.name}")
        
        try:
            # 이미지 로드 및 리사이즈
            img = load_image(str(img_path), img_size=input_size)
            
            # EdgeTPU 입력 설정
            common.set_input(interpreter, img)
            
            # 추론
            interpreter.invoke()
            
            # 결과 가져오기
            classes = classify.get_classes(interpreter, top_k=len(CLASS_NAMES))
            
            # 확률 딕셔너리 생성
            probs = {lab: 0.0 for lab in CLASS_NAMES}
            for c in classes:
                if c.id < len(CLASS_NAMES):
                    probs[CLASS_NAMES[c.id]] = float(c.score)
            
            # 확률 출력
            for label in CLASS_NAMES:
                print(f"  {label:>5}: {probs[label]:.4f}")
            
            # 예측 결과
            pred_label = max(probs, key=probs.get)
            pred_conf = probs[pred_label]
            
            print(f"  → Prediction: {pred_label} ({pred_conf:.4f})")
            print()
            
        except Exception as e:
            print(f"  Error processing {img_path.name}: {str(e)}")
            print()
    
    print("=" * 60)
    print("Inference completed for all images")

if __name__ == "__main__":
    main()
