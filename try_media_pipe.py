# mediapipe_collect.py

import time
import argparse
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp


GESTURES = ["up", "down", "left", "right"]


def clamp_box(x1, y1, x2, y2, w, h):
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return x1, y1, x2, y2


def hand_bbox_from_landmarks(lms, w, h, pad_px=30):
    xs = np.array([p.x for p in lms], dtype=np.float32) * w
    ys = np.array([p.y for p in lms], dtype=np.float32) * h
    x1 = int(xs.min() - pad_px)
    y1 = int(ys.min() - pad_px)
    x2 = int(xs.max() + pad_px)
    y2 = int(ys.max() + pad_px)
    return clamp_box(x1, y1, x2, y2, w, h)


def make_dirs(base_dir: Path):
    for g in GESTURES:
        (base_dir / g).mkdir(parents=True, exist_ok=True)


def dist(a, b):
    return float(np.linalg.norm(a - b))


def is_fist(lm_px: np.ndarray) -> bool:
    wrist = lm_px[0].astype(np.float32)
    mid_mcp = lm_px[9].astype(np.float32)
    palm = max(dist(wrist, mid_mcp), 1.0)

    tips = [4, 8, 12, 16, 20]
    avg = sum(dist(lm_px[t].astype(np.float32), wrist) for t in tips) / 5.0
    return avg < 0.90 * palm


def finger_extended(lm_px: np.ndarray, tip: int, pip: int, wrist: int = 0) -> bool:
    wt = dist(lm_px[tip], lm_px[wrist])
    wp = dist(lm_px[pip], lm_px[wrist])
    return wt > wp * 1.08


def is_pointing(lm_px: np.ndarray) -> bool:
    idx = finger_extended(lm_px, 8, 6)
    mid = finger_extended(lm_px, 12, 10)
    ring = finger_extended(lm_px, 16, 14)
    pink = finger_extended(lm_px, 20, 18)
    return idx and (not mid) and (not ring) and (not pink)


def point_direction(lm_px: np.ndarray) -> str:
    mcp = lm_px[5].astype(np.float32)
    tip = lm_px[8].astype(np.float32)
    v = tip - mcp

    vx, vy = float(v[0]), float(v[1])
    if abs(vx) > abs(vy):
        return "right" if vx > 0 else "left"
    else:
        return "down" if vy > 0 else "up"


def draw_banner(frame, label, detected, mode_text):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 92), (0, 0, 0), -1)
    frame[:] = (0.55 * overlay + 0.45 * frame).astype(frame.dtype)

    cv2.putText(frame, f"auto label: {label}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, f"hand: {'detected' if detected else 'not detected'}", (12, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (210, 210, 210), 2)
    cv2.putText(frame, mode_text, (12, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 255, 200), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="dataset/train")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--pad", type=int, default=35)
    ap.add_argument("--cooldown", type=float, default=0.10)
    ap.add_argument("--draw_smooth", type=float, default=0.35)
    ap.add_argument("--stable_frames", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out)
    make_dirs(out_dir)

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    print("Auto-labeling: point with index finger to set up/down/left/right.")
    print("Drawing: make a fist to start drawing; open hand to stop.")
    print("Space saves the crop into the current auto label folder.  c clears drawing.  Esc quits.")

    last_save_t = 0.0
    canvas = None

    drawing = False
    prev_pt = None
    smooth_pt = None

    stable_label = "up"
    stable_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if args.flip:
                frame = cv2.flip(frame, 1)

            if canvas is None:
                canvas = np.zeros_like(frame)

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            crop = None
            auto_label = stable_label
            mode_text = "mode: waiting"

            if res.multi_hand_landmarks:
                lms = res.multi_hand_landmarks[0].landmark
                lm_px = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float32)

                x1, y1, x2, y2 = hand_bbox_from_landmarks(lms, w, h, pad_px=args.pad)
                crop = frame[y1:y2, x1:x2].copy()
                crop = cv2.resize(crop, (args.size, args.size), interpolation=cv2.INTER_LINEAR)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)

                fist_now = is_fist(lm_px)
                pointing_now = is_pointing(lm_px)

                if fist_now:
                    mode_text = "mode: DRAWING (fist)"
                    if not drawing:
                        drawing = True
                        prev_pt = None
                        smooth_pt = None

                    pt = lm_px[8].copy()
                    if smooth_pt is None:
                        smooth_pt = pt
                    else:
                        smooth_pt = (1 - args.draw_smooth) * smooth_pt + args.draw_smooth * pt

                    p = tuple(smooth_pt.astype(int))
                    if prev_pt is not None:
                        cv2.line(canvas, prev_pt, p, (0, 255, 255), 3, cv2.LINE_AA)
                    prev_pt = p

                else:
                    drawing = False
                    prev_pt = None
                    smooth_pt = None

                    if pointing_now:
                        mode_text = "mode: AUTO LABEL (pointing)"
                        label_now = point_direction(lm_px)

                        if label_now == stable_label:
                            stable_count += 1
                        else:
                            stable_label = label_now
                            stable_count = 1

                        if stable_count >= args.stable_frames:
                            auto_label = stable_label
                        else:
                            auto_label = stable_label

                    else:
                        mode_text = "mode: waiting (make a point gesture)"

            combined = cv2.addWeighted(frame, 1.0, canvas, 0.9, 0)
            draw_banner(combined, auto_label, detected=(crop is not None), mode_text=mode_text)
            cv2.imshow("collect", combined)

            key = cv2.waitKey(1)
            if key == -1:
                continue
            key = key & 0xFF

            if key == 27:
                break

            if key == ord("c"):
                canvas[:] = 0
                print("cleared drawing")

            if key == 32:
                now = time.time()
                if now - last_save_t < args.cooldown:
                    continue
                if crop is None:
                    continue

                stamp = time.strftime("%Y%m%d_%H%M%S")
                fname = f"{stamp}_{int(now*1000)%100000}.jpg"
                save_path = out_dir / auto_label / fname
                cv2.imwrite(str(save_path), crop)
                last_save_t = now
                print("saved:", save_path)

    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
