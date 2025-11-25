from pathlib import Path
import cv2
from pycoral.adapters import common, classify
from pycoral.utils.edgetpu import make_interpreter

def classify_images_in_dir(
    dir_path,
    model_path="please.tflite",
    class_names=("both", "left", "off", "right"),
    exts=(".jpg", ".jpeg", ".png", ".bmp"),
    recursive=False
):
    """
    EdgeTPU TFLite 분류모델로 디렉토리 내 이미지들 inference 후 결과 출력.

    Returns:
        results: list of dict
            [{"file": str, "pred": str, "conf": float, "probs": {cls: p}}, ...]
    """
    dir_path = Path(dir_path)

    # 1) 모델 로드
    interpreter = make_interpreter(str(model_path))
    interpreter.allocate_tensors()
    in_w, in_h = common.input_size(interpreter)

    # 2) 파일 목록
    files = []
    if recursive:
        for e in exts:
            files += list(dir_path.rglob(f"*{e}"))
            files += list(dir_path.rglob(f"*{e.upper()}"))
    else:
        for e in exts:
            files += list(dir_path.glob(f"*{e}"))
            files += list(dir_path.glob(f"*{e.upper()}"))

    files = sorted(set(files))

    results = []
    if not files:
        print(f"[!] no images in {dir_path}")
        return results

    # 3) inference loop
    for fp in files:
        img_bgr = cv2.imread(str(fp))
        if img_bgr is None:
            print(f"[skip] cannot read: {fp}")
            continue

        img_resized = cv2.resize(img_bgr, (in_w, in_h))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

        common.set_input(interpreter, img_rgb)
        interpreter.invoke()

        # top_k = 클래스 수 만큼 뽑아서 probs dict 구성
        classes = classify.get_classes(interpreter, top_k=len(class_names))
        probs = {c: 0.0 for c in class_names}
        for c in classes:
            if 0 <= c.id < len(class_names):
                probs[class_names[c.id]] = float(c.score)

        pred = max(probs, key=probs.get)
        conf = float(probs[pred])

        print(
            f"{fp.name:40s}  pred={pred:5s}  conf={conf:.3f}  "
            f"probs={ {k: round(v,3) for k,v in probs.items()} }"
        )

        results.append({
            "file": str(fp),
            "pred": pred,
            "conf": conf,
            "probs": probs
        })

    return results


results = classify_images_in_dir(
    "./left",
    model_path="./last_chance.tflite",
    class_names=("both","left","off","right"),
    recursive=False
)

