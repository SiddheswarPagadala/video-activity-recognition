import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time
import collections

# ======================================================
# SETTINGS
# ======================================================

VIDEO_PATH = "videos/test4.mp4"

YOLO_CONF        = 0.25
YOLO_INPUT_SIZE  = 640
PROCESS_EVERY_N  = 2

SAMPLE_GAP = 8      # compare position every 8 frames

# ── Thresholds ────────────────────────────────────────
# Movement: pixels moved over SAMPLE_GAP frames
WALK_THRESHOLD  = 30   # above this = definitely Walking
STAND_THRESHOLD = 15    # below this = definitely NOT walking (Standing/Sitting)
# Between 8–18 = ambiguous, decided by ratio

# Ratio = h/w of bounding box
# Sitting person (wide body, legs out): ratio ~0.6–1.1
# Standing/Walking person (tall upright): ratio ~1.5–3.5
SITTING_RATIO   = 1.45   # h/w below this = Sitting posture
# ──────────────────────────────────────────────────────

HISTORY_LEN    = 25

DISPLAY_WIDTH  = 1280
DISPLAY_HEIGHT = 720

# ======================================================
# LOAD YOLO
# ======================================================

model = YOLO("yolov8n.pt")
model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
print("YOLO loaded.")

# ======================================================
# TRACKER
# ======================================================

tracker = DeepSort(
    max_age=40,
    n_init=2,
    max_cosine_distance=0.5,
    nn_budget=100,
    override_track_class=None,
    embedder="mobilenet",
    half=True,
    bgr=True,
)

# ======================================================
# STATE
# ======================================================

position_history = {}
activity_history = {}
track_state      = {}
frame_index      = 0
last_tracks      = []
fps_display      = 0.0

# ======================================================
# VIDEO
# ======================================================

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("Video not found:", VIDEO_PATH)
    exit()

native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
native_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
native_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Video: {native_w}x{native_h} @ {native_fps:.1f} FPS")
print("Press Q to quit.\n")

# ======================================================
# ACTIVITY LOGIC
# ======================================================

def classify_activity(movement_px, ratio, prev_activity="Standing"):
    """
    Combined movement + posture classification with hysteresis.
    """
    is_sitting_shape = ratio < SITTING_RATIO
    
    # Hysteresis: if the person was previously sitting, require MORE movement to stand up and walk
    walk_thresh = WALK_THRESHOLD
    if is_sitting_shape or prev_activity == "Sitting":
        walk_thresh *= 2.0  # Increase threshold if they look like they are sitting

    is_clearly_walking = movement_px > walk_thresh
    is_clearly_still   = movement_px < STAND_THRESHOLD

    if is_sitting_shape and not is_clearly_walking:
        return "Sitting"
    elif is_clearly_walking:
        return "Walking"
    elif is_clearly_still:
        return "Standing"
    else:
        if is_sitting_shape:
            return "Sitting"
        else:
            return "Standing"

# ======================================================
# MAIN LOOP
# ======================================================

while True:
    t_start = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    frame_index += 1

    # ── YOLO + DeepSort every N frames ────────────────────────
    if frame_index % PROCESS_EVERY_N == 0:
        results = model(frame, conf=YOLO_CONF,
                        imgsz=YOLO_INPUT_SIZE, verbose=False)[0]

        detections = []
        for box in results.boxes:
            if int(box.cls[0]) != 0:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w = x2 - x1
            h = y2 - y1
            if w < 20 or h < 40 or w > native_w * 0.5:
                continue
            detections.append(([x1, y1, w, h], float(box.conf[0]), None))

        last_tracks = tracker.update_tracks(detections, frame=frame)

    # ── Classify & draw ───────────────────────────────────────
    person_count   = 0
    terminal_lines = []

    for track in last_tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, r, b = map(int, track.to_ltrb())

        l = max(0, l);  t = max(0, t)
        r = min(native_w - 1, r);  b = min(native_h - 1, b)

        w = r - l
        h = b - t
        if w <= 0 or h <= 0:
            continue

        cx = l + w // 2
        cy = t + h // 2
        person_count += 1

        raw_ratio = h / float(w)

        # ── EMA Smoothing ─────────────────────────────────────
        if track_id not in track_state:
            track_state[track_id] = {'cx': cx, 'cy': cy, 'ratio': raw_ratio}
        else:
            alpha = 0.5
            track_state[track_id]['cx']    = alpha * cx    + (1 - alpha) * track_state[track_id]['cx']
            track_state[track_id]['cy']    = alpha * cy    + (1 - alpha) * track_state[track_id]['cy']
            track_state[track_id]['ratio'] = alpha * raw_ratio + (1 - alpha) * track_state[track_id]['ratio']

        sm_cx    = track_state[track_id]['cx']
        sm_cy    = track_state[track_id]['cy']
        sm_ratio = track_state[track_id]['ratio']

        # ── Frame-based movement ──────────────────────────────
        if track_id not in position_history:
            position_history[track_id] = collections.deque(maxlen=SAMPLE_GAP + 1)
        position_history[track_id].append((frame_index, sm_cx, sm_cy))

        movement_px = 0.0
        phist = position_history[track_id]
        if len(phist) >= SAMPLE_GAP:
            old_frame, old_cx, old_cy = phist[0]
            if frame_index - old_frame > 0:
                movement_px = np.sqrt(
                    (sm_cx - old_cx) ** 2 + (sm_cy - old_cy) ** 2
                )

        # ── Activity classification ───────────────────────────
        prev_act = "Standing"
        if track_id in activity_history and len(activity_history[track_id]) > 0:
            h_len = activity_history[track_id]
            prev_act = max(set(h_len), key=h_len.count)

        activity = classify_activity(movement_px, sm_ratio, prev_act)

        # ── Smoothing ─────────────────────────────────────────
        if track_id not in activity_history:
            activity_history[track_id] = collections.deque(maxlen=HISTORY_LEN)
        activity_history[track_id].append(activity)
        hist = activity_history[track_id]
        final_activity = max(set(hist), key=hist.count)

        terminal_lines.append(
            f"ID {track_id:>3} -> {final_activity:<9} "
            f"move={movement_px:5.1f}px/{SAMPLE_GAP}f  ratio={sm_ratio:.2f}"
        )

        # ── Color ─────────────────────────────────────────────
        color = {
            "Walking":  (0,   255,   0),
            "Standing": (0,   220, 255),
            "Sitting":  (0,   140, 255),
        }[final_activity]

        # ── Draw ──────────────────────────────────────────────
        cv2.rectangle(frame, (l, t), (r, b), color, 2)
        label = f"ID {track_id} - {final_activity}"
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        label_y = max(t, th + 10)
        cv2.rectangle(frame,
                      (l, label_y - th - 7),
                      (l + tw + 4, label_y),
                      color, -1)
        cv2.putText(frame, label, (l + 2, label_y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 2)

    # ── FPS ───────────────────────────────────────────────────
    proc = time.time() - t_start
    fps_display = 0.9 * fps_display + 0.1 * (1.0 / max(proc, 1e-6))

    # ── HUD ───────────────────────────────────────────────────
    cv2.putText(frame, f"People: {person_count}",
                (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 3)
    cv2.putText(frame, f"FPS: {fps_display:.1f}",
                (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 200, 255), 2)

    for i, (lbl, col) in enumerate([
        ("Walking",  (0, 255, 0)),
        ("Standing", (0, 220, 255)),
        ("Sitting",  (0, 140, 255)),
    ]):
        y = 140 + i * 30
        cv2.rectangle(frame, (20, y-16), (38, y), col, -1)
        cv2.putText(frame, lbl, (44, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

    # ── Terminal ──────────────────────────────────────────────
    print(f"\nFrame {frame_index} | People: {person_count} | FPS: {fps_display:.1f}")
    for line in terminal_lines:
        print(line)
    print("-" * 55)

    # ── Display ───────────────────────────────────────────────
    out = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    cv2.imshow("Human Activity Recognition", out)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\nDone.")
