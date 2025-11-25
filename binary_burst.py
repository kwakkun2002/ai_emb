import cv2
import time
from collections import deque

from pycoral.adapters import common, classify
from pycoral.utils.edgetpu import make_interpreter

# ---------------------------
# 설정
# ---------------------------
TURN_MODEL_PATH = "please.tflite"
# ✅ 이제 모델은 left/right만 있다고 가정
TURN_LABELS = ['left', 'right']  # 모델 출력 인덱스 순서

INFER_INTERVAL = 1  # 1이면 매 프레임 추론

TURN_SCORE_TH = 0.6  # left/right 신뢰도 기준

CAM_W, CAM_H = 800, 480 

# ✅ FPS는 오른쪽 위로 보내서 GATED랑 안 겹치게
FPS_TEXT_POS = (CAM_W - 180, 30)

# ✅ 버스트 감지 파라미터 (왼/오 잠깐이라도 튀면 잡기)
BURST_TH = 0.4   # left/right가 이 확률 이상이면 "강한 버스트"
BURST_K  = 2     # K 프레임 연속이면 버스트 인정
HOLD_SEC = 0.5   # 버스트 감지 후 표시 유지 시간(초)

# ---------------------------
# 깜빡임 게이트 (left/right 전용)
# ---------------------------
def blink_gate_v2(hist, min_len=4):
    """
    간단히: 최근 hist에서 다수결로 left/right 결정.
    hist가 너무 짧으면 있는 것 중에서 제일 많이 나온 것 사용.
    아무것도 없으면 'none'.
    """
    if not hist:
        return "none"

    if len(hist) < min_len:
        return max(set(hist), key=hist.count)

    return max(set(hist), key=hist.count)

# ---------------------------
# Turn inference (전체 프레임)
# ---------------------------
def infer_turn_all(turn_interpreter, turn_input_size, frame_bgr):
    tw, th = turn_input_size

    resized = cv2.resize(frame_bgr, (tw, th))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    common.set_input(turn_interpreter, rgb)  # uint8 그대로
    turn_interpreter.invoke()

    classes = classify.get_classes(turn_interpreter, top_k=len(TURN_LABELS))
    probs = {lab: 0.0 for lab in TURN_LABELS}
    for c in classes:
        if c.id < len(TURN_LABELS):
            probs[TURN_LABELS[c.id]] = float(c.score)

    top_label = max(probs.items(), key=lambda x: x[1])[0]
    top_score = probs[top_label]
    return top_label, top_score, probs

# ---------------------------
# 메인 (카메라만) - left/right + 버스트 버전
# ---------------------------
def main():
    turn_interpreter = make_interpreter(TURN_MODEL_PATH)
    turn_interpreter.allocate_tensors()
    turn_input_size = common.input_size(turn_interpreter)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    print("[Camera Mode: Left/Right Only + Burst]  press 'q' to quit")

    hist = deque(maxlen=12)

    # 초기값
    last_pred = "none"
    last_probs = {lab: 0.0 for lab in TURN_LABELS}

    # ✅ 버스트/홀드 상태
    burst_cnt = {"left": 0, "right": 0}
    hold_left = 0
    hold_right = 0
    fps_est = 30.0
    hold_frames = int(HOLD_SEC * fps_est)

    fps_t = time.time()
    fps_c = 0
    fps_text = "FPS:0"
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # INFER_INTERVAL에 따라 추론
        if frame_idx % INFER_INTERVAL == 0:
            last_pred, _, last_probs = infer_turn_all(
                turn_interpreter, turn_input_size, frame
            )

        # 히스토리 쌓기 (left/right 또는 none)
        hist.append(last_pred)

        # ---------------------------
        # ✅ 버스트 감지 로직 (왼/오 쪽 확률이 BURST_TH 넘고 K프레임 지속)
        # ---------------------------
        for side in ("left", "right"):
            if last_pred == side and last_probs.get(side, 0.0) >= BURST_TH:
                burst_cnt[side] += 1
            else:
                burst_cnt[side] = 0

        # 버스트 인정되면 홀드 채우기
        if burst_cnt["left"] >= BURST_K:
            hold_left = hold_frames
        if burst_cnt["right"] >= BURST_K:
            hold_right = hold_frames

        # 홀드 우선으로 gated 결정
        if hold_left > 0 and hold_right > 0:
            # 둘 다 홀드면 확률 높은 쪽
            gated = "left" if last_probs.get("left", 0.0) >= last_probs.get("right", 0.0) else "right"
        elif hold_left > 0:
            gated = "left"
        elif hold_right > 0:
            gated = "right"
        else:
            gated = blink_gate_v2(hist)

        # 홀드 감소
        hold_left = max(0, hold_left - 1)
        hold_right = max(0, hold_right - 1)

        # ---------------------------
        # 표시 색상
        # ---------------------------
        color = (0, 255, 0)  # 기본 초록
        if gated in ("left", "right") and last_probs.get(gated, 0.0) >= TURN_SCORE_TH:
            # 신뢰도 충분할 때 주황
            color = (0, 165, 255)

        vis = frame.copy()

        # ✅ gated 출력 (왼쪽 위)
        cv2.putText(
            vis, f"GATED: {gated}", (10, 38),
            cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3
        )

        # 모든 확률 출력 (left/right)
        y = 80
        for lab in TURN_LABELS:
            p = float(last_probs.get(lab, 0.0))
            cv2.putText(
                vis, f"{lab}: {p:.3f}", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
            )
            y += 28

        # FPS 계산 (+ hold_frames 갱신)
        fps_c += 1
        now = time.time()
        if now - fps_t > 1:
            fps_est = fps_c / (now - fps_t)
            fps_text = f"FPS:{fps_est:.1f}"
            fps_c = 0
            fps_t = now
            hold_frames = max(1, int(HOLD_SEC * fps_est))

        # ✅ FPS 출력 (오른쪽 위)
        cv2.putText(
            vis, fps_text, FPS_TEXT_POS,
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )

        cv2.imshow("Blinker Left/Right (Camera) + Burst", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

