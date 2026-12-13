"""Excerpt of OpenShorts' main.py (MIT, see LICENSE; commit in README.md): the TRACK reframing parts only.

LOCAL PATCH (lss): upstream main.py is the whole application (downloads, Gemini, uploads). The modules next to this
file do `import main as m` and need only the camera, the speaker tracker, the detectors and the scene classifier.
Those are copied verbatim below; everything else is left out. Two changes, both marked "LOCAL PATCH":
  1. the import header;
  2. YOLO (ultralytics, AGPL-3.0) is optional: imported and loaded on first use, only with LSS_REFRAME_YOLO=1.
"""
import os
import threading

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

import frame_sampler

# --- Constants ---
ASPECT_RATIO = 9 / 16

# LOCAL PATCH (lss): upstream loads YOLO at import time. Off by default here: without it detect_person_yolo finds
# nobody and the camera holds its position while no face is visible.
YOLO_ENABLED = os.environ.get("LSS_REFRAME_YOLO", "0").strip() == "1"
model = None
_DEFAULT_YOLO_MODEL = None
_yolo_device_ready = False


def _load_yolo():
    """Load the YOLO weights once (call with _YOLO_LOCK held)."""
    global model, _DEFAULT_YOLO_MODEL
    if model is None:
        from ultralytics import YOLO
        model = YOLO(os.environ["YOLO_MODEL_PATH"])
        _DEFAULT_YOLO_MODEL = model

# --- MediaPipe Setup ---
# Use standard Face Detection (BlazeFace) for speed. Each worker thread gets
# its own lightweight FaceDetection instance via _mp_local so CLIP_WORKERS
# run face detection in full parallel with zero lock contention.
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
_DEFAULT_FACE_DETECTION = face_detection
_mp_local = threading.local()

# Consecutive detections a large target move must survive before the camera
# follows it (see SmoothedCameraman.update_target). Env-overridable so the
# damping can be dialled back without a deploy; 1 restores the old behaviour.
JUMP_CONFIRM_FRAMES = max(int(os.environ.get("JUMP_CONFIRM_FRAMES", "3")), 1)

# Reset the tracker and the cameraman's damping at every scene cut, so the
# first face found in the new shot is framed instantly instead of being treated
# as a suspicious "jump" from the previous shot's subject (see
# SmoothedCameraman.begin_scene). 0 restores the old behaviour.
SCENE_CUT_RESET = os.environ.get("SCENE_CUT_RESET", "1") != "0"


class SmoothedCameraman:
    """
    Handles smooth camera movement.
    Simplified Logic: "Heavy Tripod"
    Only moves if the subject leaves the center safe zone.
    Moves slowly and linearly.
    """
    def __init__(self, output_width, output_height, video_width, video_height, aspect_ratio=ASPECT_RATIO):
        self.output_width = output_width
        self.output_height = output_height
        self.video_width = video_width
        self.video_height = video_height
        self.aspect_ratio = aspect_ratio

        # Initial State
        self.current_center_x = video_width / 2
        self.target_center_x = video_width / 2

        # Calculate crop dimensions once
        self.crop_height = video_height
        self.crop_width = int(self.crop_height * aspect_ratio)
        if self.crop_width > video_width:
             self.crop_width = video_width
             self.crop_height = int(self.crop_width / aspect_ratio)
             
        # Safe Zone: 20% of the video width
        # As long as the target is within this zone relative to current center, DO NOT MOVE.
        self.safe_zone_radius = self.crop_width * 0.25

        # A target that teleports further than the safe zone in one detection is
        # far more often a detector error — a second face, a false positive, a
        # box snapping to a different body part — than a person who actually
        # moved that far. Committing to it immediately is what made the camera
        # swing: measured on real user footage, 22% of target updates jumped
        # more than the entire safe zone. So a big move has to REPEAT this many
        # times before the camera follows it; a wrong reading disappears on the
        # next detection and never moves the frame.
        #
        # The cost is latency on a genuinely fast move: at DETECT_STRIDE=4 and
        # 30fps, three confirmations is ~0.4s. That reads as an operator being
        # unhurried, which is the look we want, and it is far cheaper than the
        # whip-panning it replaces.
        #
        # Measured over 262s of TRACK footage from two real user videos
        # (26-jul-2026), confirm=1 -> 3: in-scene reversals 0.41/s -> 0.13/s
        # (-69%), camera travel 91px/s -> 60px/s (-34%). Per scene, 54 of 84 get
        # calmer and 23 are unchanged — but 7 get BUSIER, up to 59 -> 108px/s,
        # because committing later can leave the camera further to travel. Net
        # strongly positive, not universally so.
        self.jump_confirm_frames = JUMP_CONFIRM_FRAMES
        self._pending_target = None
        self._pending_count = 0
        self._snap_pending = False

    def begin_scene(self):
        """Forget the previous shot's subject at a scene cut.

        The jump damping above exists to reject detector noise INSIDE a shot.
        Across a cut it does the opposite of what is wanted: the new shot's face
        is (by construction) far from the old target, so it was held back for
        JUMP_CONFIRM_FRAMES detections and the camera then panned towards it at
        pan speed. On a real two-camera podcast (24-aug-2026) that showed up as
        a headless torso for 1.5s after every cut while the frame slid over to
        the speaker. The snap at the scene's first frame did not help: the
        target it snapped to was still the previous shot's.

        So: drop any pending jump, and cut (rather than pan) to the first target
        accepted in the new shot.
        """
        self._pending_target = None
        self._pending_count = 0
        self._snap_pending = True

    def update_target(self, face_box):
        """Update the target centre from a detection, ignoring lone big jumps."""
        if not face_box:
            return
        x, y, w, h = face_box
        new_center = x + w / 2

        if self._snap_pending:
            self._snap_pending = False
            self._pending_target = None
            self._pending_count = 0
            self.target_center_x = new_center
            self.current_center_x = new_center
            return

        if abs(new_center - self.target_center_x) > self.safe_zone_radius:
            # Same big move as last time? Count it. Otherwise start counting
            # afresh — two contradictory outliers must not confirm each other.
            if (self._pending_target is not None
                    and abs(new_center - self._pending_target) <= self.safe_zone_radius):
                self._pending_count += 1
            else:
                self._pending_target = new_center
                self._pending_count = 1
            if self._pending_count < self.jump_confirm_frames:
                return  # not convinced yet — hold the frame

        self._pending_target = None
        self._pending_count = 0
        self.target_center_x = new_center
    
    def get_crop_box(self, force_snap=False):
        """
        Returns the (x1, y1, x2, y2) for the current frame.
        """
        if force_snap:
            self.current_center_x = self.target_center_x
        else:
            diff = self.target_center_x - self.current_center_x
            
            # SIMPLIFIED LOGIC:
            # 1. Is the target outside the safe zone?
            if abs(diff) > self.safe_zone_radius:
                # 2. If yes, move towards it slowly (Linear Speed)
                # Determine direction
                direction = 1 if diff > 0 else -1
                
                # Speed: 2 pixels per frame (Slow pan)
                # If the distance is HUGE (scene change or fast movement), speed up slightly
                if abs(diff) > self.crop_width * 0.5:
                    speed = 15.0 # Fast re-frame
                else:
                    speed = 3.0  # Slow, steady pan
                
                self.current_center_x += direction * speed
                
                # Check if we overshot (prevent oscillation)
                new_diff = self.target_center_x - self.current_center_x
                if (direction == 1 and new_diff < 0) or (direction == -1 and new_diff > 0):
                    self.current_center_x = self.target_center_x
            
            # If inside safe zone, DO NOTHING (Stationary Camera)
                
        # Clamp center
        half_crop = self.crop_width / 2
        
        if self.current_center_x - half_crop < 0:
            self.current_center_x = half_crop
        if self.current_center_x + half_crop > self.video_width:
            self.current_center_x = self.video_width - half_crop
            
        x1 = int(self.current_center_x - half_crop)
        x2 = int(self.current_center_x + half_crop)
        
        x1 = max(0, x1)
        x2 = min(self.video_width, x2)
        
        y1 = 0
        y2 = self.video_height
        
        return x1, y1, x2, y2

class SpeakerTracker:
    """
    Tracks speakers over time to prevent rapid switching and handle temporary obstructions.
    """
    def __init__(self, stabilization_frames=15, cooldown_frames=30):
        self.active_speaker_id = None
        self.speaker_scores = {}  # {id: score}
        self.last_seen = {}       # {id: frame_number}
        self.locked_counter = 0   # How long we've been locked on current speaker
        
        # Hyperparameters
        self.stabilization_threshold = stabilization_frames # Frames needed to confirm a new speaker
        self.switch_cooldown = cooldown_frames              # Minimum frames before switching again
        self.last_switch_frame = -1000
        
        # ID tracking
        self.next_id = 0
        self.known_faces = [] # [{'id': 0, 'center': x, 'last_frame': 123}]

    def reset(self):
        """Forget every speaker at a scene cut.

        Identity, hysteresis and the switch cooldown are all about continuity
        within a shot. After a cut none of it applies: the sticky x3 bonus and
        the cooldown were holding the previous shot's speaker (returning None)
        for up to 30 frames while a new face sat unframed.
        """
        self.active_speaker_id = None
        self.speaker_scores = {}
        self.last_seen = {}
        self.locked_counter = 0
        self.last_switch_frame = -1000
        self.known_faces = []

    def get_target(self, face_candidates, frame_number, width):
        """
        Decides which face to focus on.
        face_candidates: list of {'box': [x,y,w,h], 'score': float}
        """
        current_candidates = []
        
        # 1. Match faces to known IDs (simple distance tracking)
        for face in face_candidates:
            x, y, w, h = face['box']
            center_x = x + w / 2
            
            best_match_id = -1
            min_dist = width * 0.15 # Reduced matching radius to avoid jumping in groups
            
            # Try to match with known faces seen recently
            for kf in self.known_faces:
                if frame_number - kf['last_frame'] > 30: # Forgot faces older than 1s (was 2s)
                    continue
                    
                dist = abs(center_x - kf['center'])
                if dist < min_dist:
                    min_dist = dist
                    best_match_id = kf['id']
            
            # If no match, assign new ID
            if best_match_id == -1:
                best_match_id = self.next_id
                self.next_id += 1
            
            # Update known face
            self.known_faces = [kf for kf in self.known_faces if kf['id'] != best_match_id]
            self.known_faces.append({'id': best_match_id, 'center': center_x, 'last_frame': frame_number})
            
            current_candidates.append({
                'id': best_match_id,
                'box': face['box'],
                'score': face['score']
            })

        # 2. Update Scores with decay
        for pid in list(self.speaker_scores.keys()):
             self.speaker_scores[pid] *= 0.85 # Faster decay (was 0.9)
             if self.speaker_scores[pid] < 0.1:
                 del self.speaker_scores[pid]

        # Add new scores
        for cand in current_candidates:
            pid = cand['id']
            # Score is purely based on size (proximity) now that we don't have mouth
            raw_score = cand['score'] / (width * width * 0.05)
            self.speaker_scores[pid] = self.speaker_scores.get(pid, 0) + raw_score

        # 3. Determine Best Speaker
        if not current_candidates:
            # If no one found, maintain last active speaker if cooldown allows
            # to avoid black screen or jump to 0,0
            return None 
            
        best_candidate = None
        max_score = -1
        
        for cand in current_candidates:
            pid = cand['id']
            total_score = self.speaker_scores.get(pid, 0)
            
            # Hysteresis: HUGE Bonus for current active speaker
            if pid == self.active_speaker_id:
                total_score *= 3.0 # Sticky factor
                
            if total_score > max_score:
                max_score = total_score
                best_candidate = cand

        # 4. Decide Switch
        if best_candidate:
            target_id = best_candidate['id']
            
            if target_id == self.active_speaker_id:
                self.locked_counter += 1
                return best_candidate['box']
            
            # New person. The cooldown must hold whether or not the current
            # speaker happens to be detected in THIS frame.
            #
            # It used to fall through and switch when the active speaker was
            # missing from the candidate list — a blink, a head turn or one
            # motion-blurred frame was enough. That is precisely when the
            # cooldown is needed, so it only ever fired when it wasn't: 3 of 7
            # target switches measured on a 12s clip (25-jul-2026) jumped the
            # cooldown this way, and every jump drags the camera across frame.
            #
            # Returning None holds instead: the caller only calls
            # update_target() on a truthy box, so the camera keeps its current
            # target and finishes whatever move it was making. The hold is
            # bounded by the cooldown itself — once it expires, a speaker who
            # really did leave the shot is switched away from normally.
            if frame_number - self.last_switch_frame < self.switch_cooldown:
                old_cand = next((c for c in current_candidates if c['id'] == self.active_speaker_id), None)
                return old_cand['box'] if old_cand else None

            self.active_speaker_id = target_id
            self.last_switch_frame = frame_number
            self.locked_counter = 0
            return best_candidate['box']
            
        return None

# Detectors never need full-resolution frames: MediaPipe returns relative
# coords and YOLO boxes are scaled back up. Running them on a ≤640px copy cuts
# per-frame preprocessing cost hard, which is what dominates CPU-only renders.
DETECT_MAX_WIDTH = 640
# Lock for monkeypatched detectors; default MediaPipe runs lock-free per thread
# via _mp_local, and YOLO uses its own _YOLO_LOCK so it never blocks MediaPipe.
DETECT_LOCK = threading.Lock()
_YOLO_LOCK = threading.Lock()
_MP_INIT_LOCK = threading.Lock()
# Detect every Nth frame; SmoothedCameraman interpolates between updates.
DETECT_STRIDE = max(int(os.environ.get("DETECT_STRIDE", "4")), 1)
# YOLO fallback (no face found) is far heavier than MediaPipe — extra throttle.
YOLO_FALLBACK_STRIDE = DETECT_STRIDE * 2


def _get_face_detector():
    """Return a thread-local MediaPipe FaceDetection instance so parallel clip
    workers never contend on DETECT_LOCK. Construction is serialized via
    _MP_INIT_LOCK because MediaPipe/TFLite C++ graph init is not thread-safe."""
    det = getattr(_mp_local, "face_detection", None)
    if det is None:
        with _MP_INIT_LOCK:
            det = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
        _mp_local.face_detection = det
    return det


def _ensure_yolo_device():
    global _yolo_device_ready
    if _yolo_device_ready:
        return
    _yolo_device_ready = True
    if os.environ.get("YOLO_GPU", "1").strip() == "0" or model is not _DEFAULT_YOLO_MODEL:
        return
    try:
        import torch
        if torch.cuda.is_available():
            model.to("cuda")
    except Exception:
        pass


def _detection_frame(frame):
    """Downscaled copy for detectors. Returns (small_frame, scale) with
    scale mapping small-frame pixel coords back to the original frame."""
    h, w = frame.shape[:2]
    if w <= DETECT_MAX_WIDTH:
        return frame, 1.0
    scale = w / DETECT_MAX_WIDTH
    small = cv2.resize(frame, (DETECT_MAX_WIDTH, max(int(h / scale), 2)),
                       interpolation=cv2.INTER_AREA)
    return small, scale


def detect_face_candidates_rgb(rgb_frame):
    """Face detection on an already-downscaled RGB24 frame (skips cvtColor + resize)."""
    height, width, _ = rgb_frame.shape
    if not rgb_frame.flags.c_contiguous:
        rgb_frame = np.ascontiguousarray(rgb_frame)
    if face_detection is _DEFAULT_FACE_DETECTION:
        results = _get_face_detector().process(rgb_frame)
    else:
        with DETECT_LOCK:
            results = face_detection.process(rgb_frame)
    if not results.detections:
        return []
    candidates = []
    for detection in results.detections:
        bboxC = detection.location_data.relative_bounding_box
        x = int(bboxC.xmin * width)
        y = int(bboxC.ymin * height)
        w = int(bboxC.width * width)
        h = int(bboxC.height * height)
        candidates.append({'box': [x, y, w, h], 'score': w * h})
    return candidates


def detect_face_candidates(frame):
    """
    Returns list of all detected faces using lightweight FaceDetection.
    Boxes are in ORIGINAL frame coordinates (detection runs downscaled;
    MediaPipe's relative coords make the mapping exact).
    """
    height, width, _ = frame.shape
    small, _scale = _detection_frame(frame)
    rgb_frame = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    if face_detection is _DEFAULT_FACE_DETECTION:
        results = _get_face_detector().process(rgb_frame)
    else:
        with DETECT_LOCK:
            results = face_detection.process(rgb_frame)
    
    candidates = []
    
    if not results.detections:
        return []
        
    for detection in results.detections:
        bboxC = detection.location_data.relative_bounding_box
        x = int(bboxC.xmin * width)
        y = int(bboxC.ymin * height)
        w = int(bboxC.width * width)
        h = int(bboxC.height * height)
        
        candidates.append({
            'box': [x, y, w, h],
            'score': w * h # Area as score
        })
            
    return candidates

def _best_person_box(result, scale):
    best_box = None
    max_area = 0
    for box in result.boxes:
        x1, y1, x2, y2 = [int(i * scale) for i in box.xyxy[0]]
        w = x2 - x1
        h = y2 - y1
        area = w * h
        if area > max_area:
            max_area = area
            best_box = [x1, y1, w, int(h * 0.4)]
    return best_box


def detect_persons_yolo_batch(frames):
    """Batched GPU FP16 YOLO person detection over multiple BGR frames in ONE call."""
    if not frames:
        return []
    if not YOLO_ENABLED:  # LOCAL PATCH (lss)
        return [None] * len(frames)
    prepped = []
    scales = []
    for f in frames:
        small, sc = _detection_frame(f)
        prepped.append(np.ascontiguousarray(small) if not small.flags.c_contiguous else small)
        scales.append(sc)
    with _YOLO_LOCK:
        _load_yolo()  # LOCAL PATCH (lss)
        _ensure_yolo_device()
        use_half = (model is _DEFAULT_YOLO_MODEL
                    and str(getattr(model, "device", "")).startswith("cuda"))
        if use_half:
            results = model(prepped, verbose=False, classes=[0], half=True)
        else:
            results = model(prepped, verbose=False, classes=[0])
    return [_best_person_box(r, sc) for r, sc in zip(results, scales)]


def detect_person_yolo(frame):
    """
    Fallback: Detect largest person using YOLO when face detection fails.
    Returns [x, y, w, h] of the person's 'upper body' approximation, in
    ORIGINAL frame coordinates (inference runs on a downscaled copy).
    """
    if not YOLO_ENABLED:  # LOCAL PATCH (lss)
        return None
    small, scale = _detection_frame(frame)
    # Use the globally loaded model under its own lock so it never blocks MediaPipe.
    with _YOLO_LOCK:
        _load_yolo()  # LOCAL PATCH (lss)
        _ensure_yolo_device()
        use_half = (model is _DEFAULT_YOLO_MODEL
                    and str(getattr(model, "device", "")).startswith("cuda"))
        if use_half:
            results = model(small, verbose=False, classes=[0], half=True)
        else:
            results = model(small, verbose=False, classes=[0]) # class 0 is person

    if not results:
        return None
    return _best_person_box(results[0], scale)

# NOTE: a "route text-heavy scenes to GENERAL" rule was tried here and removed
# on 26-jul-2026. The problem it targets is real — a screencast that happens to
# contain one face gets cropped to the face and its headlines come out cut
# mid-word — but edge density is the wrong signal for it. Measured: a
# constructed talking-head-beside-a-chart scored 0.012 while the SAME shot
# without the panels scored 0.029, because a flat panel of text has far fewer
# edges than ordinary scene detail. Canny measures visual busyness, not text.
# A real fix needs an actual text detector (MSER/EAST) validated against clips
# that contain the failure mode; this corpus has almost none.


def analyze_scenes_strategy(video_path, scenes, analysis=None):
    """
    Analyzes each scene to determine if it should be TRACK (Single person) or GENERAL (Group/Wide).
    Returns list of strategies corresponding to scenes.
    """
    strategies = []
    if analysis is not None:
        fps = analysis.fps or 30.0
        counts_per_scene = [[] for _ in scenes]
        for si, (start, end) in enumerate(scenes):
            s_f, e_f = start.get_frames(), end.get_frames()
            margin = min(2, max(0, (e_f - s_f - 1) // 2))
            frames_to_check = sorted(set(
                int(round(f)) for f in np.linspace(s_f + margin, e_f - 1 - margin, 5)
            ))
            for f_idx in frames_to_check:
                frame = analysis.frame_at(f_idx)
                if frame is None or frame.mean() < 16:
                    continue
                candidates = analysis.faces_at(f_idx, orig_coords=False)
                counts_per_scene[si].append(len(candidates))
        for face_counts in counts_per_scene:
            avg_faces = sum(face_counts) / len(face_counts) if face_counts else 0
            strategies.append('GENERAL' if (avg_faces > 1.2 or avg_faces < 0.5) else 'TRACK')
        max_flip_frames = int(2.0 * fps)
        for i in range(1, len(strategies) - 1):
            dur = scenes[i][1].get_frames() - scenes[i][0].get_frames()
            if (dur < max_flip_frames
                    and strategies[i - 1] == strategies[i + 1] != strategies[i]):
                strategies[i] = strategies[i - 1]
        return strategies

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return ['TRACK'] * len(scenes)

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        # Every scene's samples first, then one forward pass over the clip
        # (frame_sampler): same frames, same detector calls in the same order.
        plan = []
        for si, (start, end) in enumerate(scenes):
            s_f, e_f = start.get_frames(), end.get_frames()
            # Sample 5 frames spread across the scene, clamped inside it (the old
            # start+5/end-5 samples landed outside scenes shorter than ~10 frames).
            margin = min(2, max(0, (e_f - s_f - 1) // 2))
            frames_to_check = sorted(set(
                int(round(f)) for f in np.linspace(s_f + margin, e_f - 1 - margin, 5)
            ))
            plan.extend((si, f_idx) for f_idx in frames_to_check)

        counts_per_scene = [[] for _ in scenes]
        frames = frame_sampler.read_at_path(video_path, cap, [f_idx for _si, f_idx in plan])
        for (si, _f_idx), frame in tqdm(zip(plan, frames), total=len(plan),
                                        desc="   Analyzing Scenes"):
            if frame is None:
                continue

            # Near-black frames (fades, cut-to-black) carry no faces and used
            # to drag single-person scenes into GENERAL. Skip them.
            if frame.mean() < 16:
                continue

            # Detect faces
            candidates = detect_face_candidates(frame)
            counts_per_scene[si].append(len(candidates))

        for face_counts in counts_per_scene:
            # Decision Logic
            if not face_counts:
                avg_faces = 0
            else:
                avg_faces = sum(face_counts) / len(face_counts)

            # Strategy:
            # 0 faces -> GENERAL (Landscape/B-roll)
            # 1 face -> TRACK
            # > 1.2 faces -> GENERAL (Group)

            if avg_faces > 1.2 or avg_faces < 0.5:
                strategies.append('GENERAL')
            else:
                strategies.append('TRACK')

    finally:
        cap.release()

    # Hysteresis: a short scene whose two neighbors agree on the opposite
    # strategy is almost always a sampling miss (profile face, insert shot).
    # Each TRACK<->GENERAL flip is a full on-screen layout change, so flapping
    # is worse than an occasional wrong-but-stable choice.
    max_flip_frames = int(2.0 * fps)
    for i in range(1, len(strategies) - 1):
        dur = scenes[i][1].get_frames() - scenes[i][0].get_frames()
        if (dur < max_flip_frames
                and strategies[i - 1] == strategies[i + 1] != strategies[i]):
            strategies[i] = strategies[i - 1]

    return strategies

def detect_scenes(video_path):
    import scene_detection
    return scene_detection.detect_scenes(video_path)

def get_video_resolution(video_path):
    probe = cv2.VideoCapture(video_path)
    try:
        if not probe.isOpened():
            raise IOError(f"cannot open video: {video_path}")
        return (int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        probe.release()
