from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import cv2
import kociemba
import numpy as np


WINDOW_NAME = "Rubik Cube Scanner"
REPORT_PATH = Path("scan_report.json")
FPS_REPORT_PATH = Path("fps_report.json")
FPS_SUMMARY_PATH = Path("fps_summary.json")
SCAN_PREDICTIONS_PATH = Path("scan_predictions.txt")
REPORTS_DIR = Path("reports")
SCAN_SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"
EXPERIMENT_CONFIG_PATH = Path("experiment_config.json")
GROUND_TRUTH_PATH = Path("ground_truth_faces.json")
DISPLAY_FRAME_SIZE = (1280, 720)
FACE_ORDER = ["U", "R", "F", "D", "L", "B"]
COLOR_ORDER = ["W", "R", "G", "Y", "O", "B"]
COLOR_TO_FACE = {"W": "U", "R": "R", "G": "F", "Y": "D", "O": "L", "B": "B"}
FACE_TO_COLOR = {value: key for key, value in COLOR_TO_FACE.items()}
COLOR_NAMES = {"W": "WHITE", "R": "RED", "G": "GREEN", "Y": "YELLOW", "O": "ORANGE", "B": "BLUE"}
COLOR_NAMES_PL = {"W": "bialym", "R": "czerwonym", "G": "zielonym", "Y": "zoltym", "O": "pomaranczowym", "B": "niebieskim"}
SCAN_ORDER = ["W", "R", "G", "Y", "O", "B"]
SCAN_GUIDES = {
    "W": {"top": "B", "right": "R", "hint": "biala do kamery, niebieski center u gory"},
    "R": {"top": "W", "right": "B", "hint": "czerwona do kamery, bialy center u gory"},
    "G": {"top": "W", "right": "R", "hint": "zielona do kamery, bialy center u gory"},
    "Y": {"top": "G", "right": "R", "hint": "zolta do kamery, zielony center u gory"},
    "O": {"top": "W", "right": "G", "hint": "pomaranczowa do kamery, bialy center u gory"},
    "B": {"top": "W", "right": "O", "hint": "niebieska do kamery, bialy center u gory"},
}
STABILIZATION_WINDOW = 7
PREPROCESS_VARIANT = "balanced_clahe"
PREPROCESS_DESCRIPTION = "Gaussian blur + gray-world + CLAHE"
FONT_TITLE = cv2.FONT_HERSHEY_DUPLEX
FONT_BODY = cv2.FONT_HERSHEY_SIMPLEX
BG_COLOR = (18, 22, 28)
PANEL_COLOR = (28, 34, 42)
PANEL_ALT = (36, 43, 53)
TEXT_MAIN = (235, 240, 245)
TEXT_MUTED = (170, 180, 192)
ACCENT = (0, 200, 255)
SUCCESS = (90, 220, 140)
ERROR = (80, 120, 255)
ARROW_LEFT = {81, 2424832}
ARROW_UP = {82, 2490368}
ARROW_RIGHT = {83, 2555904}
ARROW_DOWN = {84, 2621440}
UNDO_KEYS = {8, ord("z"), ord("Z")}
DRAW_COLORS = {
    "W": (245, 245, 245),
    "R": (0, 0, 255),
    "G": (0, 190, 0),
    "Y": (0, 255, 255),
    "O": (0, 140, 255),
    "B": (255, 0, 0),
    "?": (90, 90, 90),
}
KEY_TO_COLOR = {
    ord("w"): "W",
    ord("r"): "R",
    ord("g"): "G",
    ord("y"): "Y",
    ord("o"): "O",
    ord("b"): "B",
}
REVIEW_BUTTONS = {
    "notation": (38, 300, 180, 338),
    "beginner": (192, 300, 400, 338),
    "prev": (38, 622, 174, 664),
    "next": (188, 622, 400, 664),
}
REVIEW_MOUSE_ACTION: str | None = None


def configure_opencv_logging() -> None:
    if hasattr(cv2, "setLogLevel"):
        try:
            cv2.setLogLevel(0)
        except Exception:
            pass


def open_camera_capture(camera_index: int) -> cv2.VideoCapture:
    if hasattr(cv2, "CAP_DSHOW"):
        return cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    return cv2.VideoCapture(camera_index)


def standardize_frame(frame: np.ndarray) -> np.ndarray:
    target_width, target_height = DISPLAY_FRAME_SIZE
    source_height, source_width = frame.shape[:2]
    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

    canvas = np.full((target_height, target_width, 3), BG_COLOR, dtype=np.uint8)
    offset_x = (target_width - resized_width) // 2
    offset_y = (target_height - resized_height) // 2
    canvas[offset_y:offset_y + resized_height, offset_x:offset_x + resized_width] = resized
    return canvas


def window_was_closed() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except Exception:
        return True


def enforce_window_aspect(frame: np.ndarray) -> None:
    if not hasattr(cv2, "getWindowImageRect"):
        return
    try:
        _x, _y, window_w, window_h = cv2.getWindowImageRect(WINDOW_NAME)
    except Exception:
        return
    if window_w <= 0 or window_h <= 0:
        return
    target_aspect = frame.shape[1] / frame.shape[0]
    current_aspect = window_w / window_h
    if abs(current_aspect - target_aspect) < 0.015:
        return
    if current_aspect > target_aspect:
        window_w = max(320, int(round(window_h * target_aspect)))
    else:
        window_h = max(240, int(round(window_w / target_aspect)))
    cv2.resizeWindow(WINDOW_NAME, window_w, window_h)


def show_frame(frame: np.ndarray) -> None:
    enforce_window_aspect(frame)
    cv2.imshow(WINDOW_NAME, frame)


def handle_mouse_event(event: int, x: int, y: int, _flags: int, _param: object) -> None:
    global REVIEW_MOUSE_ACTION
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    for action, (left, top, right, bottom) in REVIEW_BUTTONS.items():
        if left <= x <= right and top <= y <= bottom:
            REVIEW_MOUSE_ACTION = action
            return


@dataclass
class StickerReading:
    bgr: list[float]
    hsv: list[float]
    lab: list[float]
    color_code: str
    confidence: float


@dataclass
class FaceCapture:
    center_color: str
    stickers: list[StickerReading]
    captured_at: float
    brightness_mean: float
    saturation_mean: float


@dataclass
class FpsPhaseTracker:
    phase: str
    total_frames: int = 0
    total_duration_seconds: float = 0.0
    samples: list[dict] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)
    _segment_started_at: float | None = None
    _segment_started_perf: float | None = None
    _segment_frames: int = 0
    _window_started_perf: float | None = None
    _window_frames: int = 0

    def start_segment(self) -> None:
        if self._segment_started_perf is not None:
            return
        now_perf = time.perf_counter()
        self._segment_started_at = time.time()
        self._segment_started_perf = now_perf
        self._segment_frames = 0
        self._window_started_perf = now_perf
        self._window_frames = 0

    def record_frame(self) -> None:
        if self._segment_started_perf is None:
            self.start_segment()
        self.total_frames += 1
        self._segment_frames += 1
        self._window_frames += 1
        now_perf = time.perf_counter()
        if self._window_started_perf is not None and now_perf - self._window_started_perf >= 1.0:
            self._flush_window(now_perf)

    def end_segment(self) -> None:
        if self._segment_started_perf is None:
            return
        now_perf = time.perf_counter()
        self._flush_window(now_perf)
        duration = max(0.0, now_perf - self._segment_started_perf)
        self.total_duration_seconds += duration
        self.segments.append(
            {
                "started_at": self._segment_started_at,
                "ended_at": time.time(),
                "duration_seconds": round(duration, 3),
                "frames": self._segment_frames,
                "average_fps": round(self._segment_frames / duration, 3) if duration > 0 else None,
            }
        )
        self._segment_started_at = None
        self._segment_started_perf = None
        self._segment_frames = 0
        self._window_started_perf = None
        self._window_frames = 0

    def snapshot(self) -> dict:
        duration = self.total_duration_seconds
        frames = self.total_frames
        if self._segment_started_perf is not None:
            duration += max(0.0, time.perf_counter() - self._segment_started_perf)
        sample_fps = [sample["average_fps"] for sample in self.samples]
        return {
            "phase": self.phase,
            "frames": frames,
            "active_duration_seconds": round(duration, 3),
            "average_fps": round(frames / duration, 3) if duration > 0 else None,
            "sample_min_fps": round(min(sample_fps), 3) if sample_fps else None,
            "sample_max_fps": round(max(sample_fps), 3) if sample_fps else None,
            "sample_mean_fps": round(float(np.mean(sample_fps)), 3) if sample_fps else None,
            "samples": self.samples,
            "segments": self.segments,
        }

    def _flush_window(self, now_perf: float) -> None:
        if self._window_started_perf is None or self._window_frames == 0:
            return
        duration = max(0.0, now_perf - self._window_started_perf)
        if duration > 0:
            self.samples.append(
                {
                    "captured_at": time.time(),
                    "duration_seconds": round(duration, 3),
                    "frames": self._window_frames,
                    "average_fps": round(self._window_frames / duration, 3),
                }
            )
        self._window_started_perf = now_perf
        self._window_frames = 0


@dataclass
class FpsTracker:
    phases: dict[str, FpsPhaseTracker] = field(
        default_factory=lambda: {
            "scanning": FpsPhaseTracker("scanning"),
            "review": FpsPhaseTracker("review"),
        }
    )
    active_phase: str | None = None

    def start_phase(self, phase: str) -> None:
        if self.active_phase == phase:
            return
        self.end_active_phase()
        self.phases[phase].start_segment()
        self.active_phase = phase

    def record_frame(self, phase: str) -> None:
        self.start_phase(phase)
        self.phases[phase].record_frame()

    def end_active_phase(self) -> None:
        if self.active_phase is None:
            return
        self.phases[self.active_phase].end_segment()
        self.active_phase = None

    def snapshot(self) -> dict:
        return {
            "generated_at": time.time(),
            "phases": {phase: tracker.snapshot() for phase, tracker in self.phases.items()},
        }


@dataclass
class ScanReport:
    started_at: float = field(default_factory=time.time)
    experiment: dict = field(default_factory=dict)
    trial: dict = field(default_factory=dict)
    captures: list[dict] = field(default_factory=list)
    classification: list[dict] = field(default_factory=list)
    solver: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    performance: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def save(self, path: Path) -> None:
        payload = {
            "started_at": self.started_at,
            "experiment": self.experiment,
            "trial": self.trial,
            "captures": self.captures,
            "classification": self.classification,
            "solver": self.solver,
            "metrics": self.metrics,
            "performance": self.performance,
            "notes": self.notes,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@dataclass
class ReviewState:
    faces: dict[str, list[str]]
    solution: str | None
    cube_state: str | None
    error_message: str | None
    selected_face_idx: int = 0
    selected_sticker_idx: int = 0
    solution_mode: str = "notation"
    current_move_idx: int = 0
    current_faces: dict[str, list[str]] | None = None

    def solution_moves(self) -> list[str]:
        return self.solution.split() if self.solution else []


def load_optional_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Plik {path} musi zawierac obiekt JSON.")
    return data


def slugify(value: str) -> str:
    cleaned = []
    for char in value.lower():
        if char.isalnum():
            cleaned.append(char)
        elif char in {" ", "-", "_"}:
            cleaned.append("_")
    slug = "".join(cleaned).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "unnamed"


def save_scan_screenshots(
    raw_frame: np.ndarray,
    annotated_frame: np.ndarray,
    report: ScanReport,
    center_color: str,
    captured_at: float,
) -> dict[str, str]:
    trial_id = slugify(str(report.trial.get("trial_id", f"trial_{int(report.started_at)}")))
    screenshot_dir = SCAN_SCREENSHOTS_DIR / trial_id
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(captured_at))
    millis = int((captured_at % 1) * 1000)
    prefix = f"{timestamp}_{millis:03d}__{center_color}"
    paths = {
        "raw": screenshot_dir / f"{prefix}__raw.png",
        "annotated": screenshot_dir / f"{prefix}__annotated.png",
    }
    saved_paths: dict[str, str] = {}
    for variant, path in paths.items():
        frame = raw_frame if variant == "raw" else annotated_frame
        if cv2.imwrite(str(path), frame):
            saved_paths[variant] = str(path)
        else:
            report.notes.append(f"Nie udalo sie zapisac screenshotu: {path}")
    return saved_paths


def save_scan_predictions_report(captures: dict[str, FaceCapture], report: ScanReport) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    lines = []
    for center_color in SCAN_ORDER:
        if center_color not in captures:
            continue
        predicted_colors = "".join(sticker.color_code for sticker in captures[center_color].stickers)
        lines.append(f"{center_color}_PRED:{predicted_colors}")
    payload = "\n".join(lines) + ("\n" if lines else "")
    SCAN_PREDICTIONS_PATH.write_text(payload, encoding="utf-8")

    trial_id = slugify(str(report.trial.get("trial_id", f"trial_{int(report.started_at)}")))
    archive_path = REPORTS_DIR / f"{trial_id}__predictions.txt"
    archive_path.write_text(payload, encoding="utf-8")
    report.trial["predictions_report"] = str(archive_path)


def normalize_ground_truth_faces(payload: dict) -> dict[str, list[str]]:
    normalized: dict[str, list[str]] = {}
    for face_id in FACE_ORDER:
        labels = payload.get(face_id)
        if not isinstance(labels, list) or len(labels) != 9:
            raise ValueError(f"Ground truth dla sciany {face_id} musi byc lista 9 etykiet.")
        normalized[face_id] = [str(label).upper() for label in labels]
    return normalized


def compute_frame_observations(frame: np.ndarray) -> dict[str, float]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return {
        "brightness_mean": round(float(np.mean(hsv[:, :, 2])), 2),
        "saturation_mean": round(float(np.mean(hsv[:, :, 1])), 2),
        "contrast_std": round(float(np.std(gray)), 2),
        "blur_laplacian_var": round(float(laplacian.var()), 2),
    }


def list_available_cameras(max_index: int = 6) -> list[int]:
    available: list[int] = []
    for camera_index in range(max_index):
        cap = open_camera_capture(camera_index)
        if not cap.isOpened():
            cap.release()
            continue
        ok, _ = cap.read()
        cap.release()
        if ok:
            available.append(camera_index)
    return available


def choose_camera_index_ui() -> int:
    available = list_available_cameras()
    if not available:
        raise RuntimeError("Nie wykryto zadnej dostepnej kamery.")

    selected = 0
    while True:
        canvas_h = max(460, 170 + len(available) * 74 + 58)
        canvas = np.full((canvas_h, 820, 3), BG_COLOR, dtype=np.uint8)
        cv2.rectangle(canvas, (26, 24), (794, canvas_h - 24), PANEL_COLOR, -1)
        cv2.putText(canvas, "Wybierz kamere", (48, 72), FONT_TITLE, 0.95, TEXT_MAIN, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "Strzalki lub W/S zmieniaja wybor. ENTER zatwierdza. Q lub ESC konczy.",
            (48, 108),
            FONT_BODY,
            0.58,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

        y = 168
        for idx, camera_index in enumerate(available):
            top = y + idx * 74
            fill = PANEL_ALT if idx == selected else (24, 29, 36)
            border = ACCENT if idx == selected else (58, 66, 78)
            cv2.rectangle(canvas, (46, top - 34), (774, top + 30), fill, -1)
            cv2.rectangle(canvas, (46, top - 34), (774, top + 30), border, 2 if idx == selected else 1)
            if idx == selected:
                cv2.rectangle(canvas, (46, top - 34), (54, top + 30), ACCENT, -1)
            cv2.putText(canvas, f"Kamera {camera_index}", (72, top - 4), FONT_TITLE, 0.72, TEXT_MAIN, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Indeks urzadzenia: {camera_index}", (72, top + 22), FONT_BODY, 0.5, TEXT_MUTED, 1, cv2.LINE_AA)

        show_frame(canvas)
        key = cv2.waitKeyEx(0)
        if window_was_closed():
            raise KeyboardInterrupt
        if key in (ord("q"), 27):
            raise KeyboardInterrupt
        if key in (13, 10):
            return available[selected]
        if key in ARROW_LEFT or key in ARROW_UP or key in (ord("a"), ord("w")):
            selected = (selected - 1) % len(available)
        if key in ARROW_RIGHT or key in ARROW_DOWN or key in (ord("d"), ord("s")):
            selected = (selected + 1) % len(available)


def normalize_frame(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    working = frame.copy()
    working = cv2.GaussianBlur(working, (5, 5), 0)
    working = gray_world_balance(working)
    lab = cv2.cvtColor(working, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_channel)
    normalized_lab = cv2.merge((l_equalized, a_channel, b_channel))
    normalized_bgr = cv2.cvtColor(normalized_lab, cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2HSV)
    return normalized_bgr, hsv, normalized_lab


def gray_world_balance(frame: np.ndarray) -> np.ndarray:
    float_frame = frame.astype(np.float32)
    channel_means = float_frame.mean(axis=(0, 1))
    gray_mean = float(channel_means.mean())
    scales = gray_mean / np.maximum(channel_means, 1.0)
    balanced = float_frame * scales.reshape((1, 1, 3))
    return np.clip(balanced, 0, 255).astype(np.uint8)


def hue_distance(h1: float, h2: float) -> float:
    diff = abs(h1 - h2) % 180.0
    return min(diff, 180.0 - diff)


def circular_hue_mean(hues: np.ndarray) -> float:
    angles = hues.astype(np.float32) * (2.0 * np.pi / 180.0)
    sin_mean = float(np.sin(angles).mean())
    cos_mean = float(np.cos(angles).mean())
    angle = np.arctan2(sin_mean, cos_mean)
    if angle < 0:
        angle += 2.0 * np.pi
    return float(angle * 180.0 / (2.0 * np.pi))


def representative_roi_values(
    roi_bgr: np.ndarray,
    roi_hsv: np.ndarray,
    roi_lab: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bgr = np.median(roi_bgr.reshape(-1, 3), axis=0)
    lab = np.median(roi_lab.reshape(-1, 3), axis=0)
    hsv_pixels = roi_hsv.reshape(-1, 3)
    hsv = np.array(
        [
            circular_hue_mean(hsv_pixels[:, 0]),
            float(np.median(hsv_pixels[:, 1])),
            float(np.median(hsv_pixels[:, 2])),
        ],
        dtype=np.float32,
    )
    return bgr, hsv, lab


def score_margin_confidence(scores: dict[str, float], low: float = 0.45, high: float = 0.92) -> tuple[str, float]:
    label = min(scores, key=scores.get)
    sorted_scores = sorted(scores.values())
    margin = sorted_scores[1] - sorted_scores[0] if len(sorted_scores) > 1 else 0.0
    confidence = max(low, min(high, low + margin / 75.0))
    return label, confidence


def warm_color_scores(blue: float, green: float, red: float, h: float, a: float, b: float) -> dict[str, float]:
    total = max(red + green + blue, 1.0)
    red_ratio = red / total
    green_ratio = green / total
    return {
        "Y": abs(a - 104) * 1.15 + abs(b - 207) * 0.8 + hue_distance(h, 33) * 1.1 + abs(red_ratio - 0.46) * 85 + abs(green_ratio - 0.49) * 85,
        "O": abs(a - 146) * 1.0 + abs(b - 192) * 0.75 + hue_distance(h, 19) * 0.8 + abs(red_ratio - 0.58) * 70 + abs(green_ratio - 0.37) * 70,
        "R": abs(a - 183) * 1.05 + abs(b - 172) * 0.7 + min(hue_distance(h, 3), hue_distance(h, 178)) * 0.45 + abs(red_ratio - 0.70) * 70 + abs(green_ratio - 0.18) * 55,
    }


def is_weak_light_orange_candidate(blue: float, green: float, red: float, h: float, a: float, b: float) -> bool:
    total = max(red + green + blue, 1.0)
    green_ratio = green / total
    red_ratio = red / total
    return (
        9 <= h <= 18.5
        and 150 <= a <= 178
        and b >= 185
        and green - blue >= 45
        and green_ratio >= 0.25
        and red_ratio <= 0.72
    )


def classify_warm_color(blue: float, green: float, red: float, h: float, s: float, v: float, a: float, b: float) -> tuple[str, float]:
    red_hue = h >= 170 or h <= 8

    if is_weak_light_orange_candidate(blue, green, red, h, a, b):
        return "O", 0.86

    # Zimne swiatlo potrafi przesunac pomaranczowy w okolice czerwonego hue.
    # LAB zwykle nadal zostawia go mniej "magenta" niz prawdziwy czerwony.
    if red_hue and 145 <= a <= 176 and b >= 155 and green >= 20 and red - green < 155:
        return "O", 0.78

    scores = warm_color_scores(blue, green, red, h, a, b)
    if 9 <= h <= 18.5 and b >= 185 and green - blue >= 35:
        scores["O"] -= 18
        scores["R"] += 24
    if red_hue and a < 178 and b >= 155 and green >= 20:
        scores["R"] += 18
        scores["O"] -= 8
    label, confidence = score_margin_confidence(scores, low=0.52, high=0.96)
    if s < 80 or v < 80:
        confidence = min(confidence, 0.72)
    return label, confidence


def is_cool_white_candidate(blue: float, green: float, red: float, s: float, v: float, a: float, b: float) -> bool:
    channel_span = max(red, green, blue) - min(red, green, blue)
    min_warm_channel = min(red, green)
    return (
        v > 125
        and min_warm_channel > 85
        and s < 155
        and abs(a - 128) < 26
        and b > 88
        and channel_span < 125
    )


def classify_color(bgr: np.ndarray, hsv: np.ndarray, lab: np.ndarray) -> tuple[str, float]:
    blue = float(bgr[0])
    green = float(bgr[1])
    red = float(bgr[2])
    h = float(hsv[0])
    s = float(hsv[1])
    v = float(hsv[2])
    a = float(lab[1])
    b = float(lab[2])

    brightness = (red + green + blue) / 3.0
    channel_span = max(red, green, blue) - min(red, green, blue)

    # Reguly dla najbardziej jednoznacznych przypadkow.
    if brightness > 150 and s < 60 and abs(red - green) < 45 and abs(red - blue) < 45:
        return "W", 0.92

    # W zimnym/slabym swietle biel moze miec niebieska dominante, ale nadal ma jasne R i G.
    if is_cool_white_candidate(blue, green, red, s, v, a, b):
        return "W", 0.86

    if green > 150 and green > red + 35 and green > blue + 35:
        return "G", 0.9

    if blue > 145 and blue > red + 45 and blue > green + 25 and s > 105 and b < 118 and red < 140:
        return "B", 0.92

    # Zolty, pomaranczowy i czerwony sa najbardziej wrazliwe na slabsze swiatlo.
    if red > 110 and red > blue + 30 and s > 70 and (green > 70 or a > 150):
        return classify_warm_color(blue, green, red, h, s, v, a, b)

    # Reguly pomocnicze HSV/LAB dla pozostalych kolorow.
    if s < 70 and v > 120 and abs(a - 128) < 18 and abs(b - 128) < 22:
        return "W", 0.78

    if 22 <= h <= 45 and s > 75 and v > 90 and a < 130 and b > 175:
        return "Y", 0.76

    if 38 <= h <= 92 and s > 65 and green >= red and green >= blue:
        return "G", 0.74

    if 95 <= h <= 145 and s > 85 and blue >= red and blue >= green and b < 125:
        return "B", 0.78

    # Fallback oparty na prostym scorowaniu odleglosci od prototypow kolorow.
    fallback_scores = {
        "W": max(0, s - 90) * 1.0 + max(0, 135 - v) * 0.5 + abs(a - 128) * 1.1 + max(0, 95 - b) * 1.0 + channel_span * 0.35,
        "Y": abs(a - 104) * 1.0 + abs(b - 207) * 0.8 + hue_distance(h, 33) * 1.2,
        "O": abs(a - 146) * 0.95 + abs(b - 192) * 0.75 + hue_distance(h, 19) * 0.85,
        "R": abs(a - 183) * 1.0 + abs(b - 172) * 0.7 + min(hue_distance(h, 3), hue_distance(h, 178)) * 0.55,
        "G": abs(h - 60) * 2.2 + abs(green - 170) * 0.25,
        "B": hue_distance(h, 108) * 1.35 + max(0, b - 120) * 1.2 + max(0, red - 135) * 0.7 + max(0, 95 - s) * 0.8 + abs(blue - 185) * 0.16,
    }
    label = min(fallback_scores, key=fallback_scores.get)
    sorted_scores = sorted(fallback_scores.values())
    margin = sorted_scores[1] - sorted_scores[0] if len(sorted_scores) > 1 else 0.0
    confidence = max(0.35, min(0.75, 0.4 + margin / 80.0))
    return label, confidence


def build_center_grid(frame_shape: tuple[int, int, int]) -> list[tuple[int, int, int, int]]:
    height, width = frame_shape[:2]
    size = min(width, height) // 8
    gap = max(size // 8, 6)
    total = size * 3 + gap * 2
    start_x = width // 2 - total // 2
    start_y = height // 2 - total // 2
    rects = []
    for row in range(3):
        for col in range(3):
            rects.append((start_x + col * (size + gap), start_y + row * (size + gap), size, size))
    return rects


def extract_stickers_from_rects(frame: np.ndarray, rects: list[tuple[int, int, int, int]]) -> list[StickerReading]:
    normalized_bgr, hsv_frame, lab_frame = normalize_frame(frame)
    stickers: list[StickerReading] = []
    for x, y, w, h in rects:
        margin = max(6, w // 4)
        roi_bgr = normalized_bgr[y + margin:y + h - margin, x + margin:x + w - margin]
        roi_hsv = hsv_frame[y + margin:y + h - margin, x + margin:x + w - margin]
        roi_lab = lab_frame[y + margin:y + h - margin, x + margin:x + w - margin]
        bgr_value, hsv_value, lab_value = representative_roi_values(roi_bgr, roi_hsv, roi_lab)
        color_code, confidence = classify_color(bgr_value, hsv_value, lab_value)
        stickers.append(StickerReading(bgr_value.tolist(), hsv_value.tolist(), lab_value.tolist(), color_code, confidence))
    return stickers


def extract_center_face(frame: np.ndarray) -> tuple[list[StickerReading], list[np.ndarray]]:
    rects = build_center_grid(frame.shape)
    stickers = extract_stickers_from_rects(frame, rects)
    polygons = []
    for x, y, w, h in rects:
        polygons.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int32))
    return stickers, polygons


def aggregate_sticker_history(history: list[list[StickerReading]]) -> list[StickerReading]:
    if not history:
        return []

    aggregated: list[StickerReading] = []
    for idx in range(len(history[-1])):
        bgr_values = np.array([frame_stickers[idx].bgr for frame_stickers in history], dtype=np.float32)
        hsv_values = np.array([frame_stickers[idx].hsv for frame_stickers in history], dtype=np.float32)
        lab_values = np.array([frame_stickers[idx].lab for frame_stickers in history], dtype=np.float32)
        bgr = np.median(bgr_values, axis=0)
        hsv = np.array(
            [
                circular_hue_mean(hsv_values[:, 0]),
                float(np.median(hsv_values[:, 1])),
                float(np.median(hsv_values[:, 2])),
            ],
            dtype=np.float32,
        )
        lab = np.median(lab_values, axis=0)
        color_code, confidence = classify_color(bgr, hsv, lab)
        aggregated.append(StickerReading(bgr.tolist(), hsv.tolist(), lab.tolist(), color_code, confidence))
    return aggregated


def next_scan_color(captures: dict[str, FaceCapture]) -> str | None:
    for color in SCAN_ORDER:
        if color not in captures:
            return color
    return None


def force_center_color(stickers: list[StickerReading], center_color: str) -> list[StickerReading]:
    forced = list(stickers)
    center = forced[4]
    forced[4] = StickerReading(center.bgr, center.hsv, center.lab, center_color, max(center.confidence, 0.99))
    return forced


def undo_last_capture(captures: dict[str, FaceCapture], report: ScanReport) -> str | None:
    for color in reversed(SCAN_ORDER):
        if color not in captures:
            continue
        del captures[color]
        for idx in range(len(report.captures) - 1, -1, -1):
            if report.captures[idx].get("center_color") == color:
                del report.captures[idx]
                break
        return color
    return None


def face_preview(stickers: list[StickerReading]) -> list[str]:
    return [sticker.color_code for sticker in stickers]


def draw_polygon_overlay(frame: np.ndarray, polygons: list[np.ndarray], stickers: list[StickerReading]) -> None:
    for polygon, sticker in zip(polygons, stickers):
        color = DRAW_COLORS.get(sticker.color_code, DRAW_COLORS["?"])
        overlay = frame.copy()
        cv2.fillConvexPoly(overlay, polygon, color)
        cv2.addWeighted(overlay, 0.28, frame, 0.72, 0, frame)
        cv2.polylines(frame, [polygon], True, (245, 245, 245), 2, cv2.LINE_AA)


def draw_face_preview(frame: np.ndarray, origin_x: int, origin_y: int, labels: list[str], selected_idx: int | None = None) -> None:
    size = 24
    gap = 3
    for row in range(3):
        for col in range(3):
            idx = row * 3 + col
            label = labels[idx]
            x = origin_x + col * (size + gap)
            y = origin_y + row * (size + gap)
            cv2.rectangle(frame, (x, y), (x + size, y + size), DRAW_COLORS.get(label, DRAW_COLORS["?"]), -1)
            border = (20, 20, 20)
            thick = 1
            if selected_idx == idx:
                border = (255, 255, 255)
                thick = 3
            cv2.rectangle(frame, (x, y), (x + size, y + size), border, thick)


def draw_detection_orientation_bars(frame: np.ndarray, polygons: list[np.ndarray], expected_center: str | None) -> None:
    if not polygons or expected_center is None:
        return
    guide = SCAN_GUIDES.get(expected_center)
    if not guide:
        return
    points = np.vstack(polygons).reshape(-1, 2)
    left, top = np.min(points, axis=0)
    right, bottom = np.max(points, axis=0)
    left = int(left)
    top = int(top)
    right = int(right)
    bottom = int(bottom)
    top_color = DRAW_COLORS[guide["top"]]
    right_color = DRAW_COLORS[guide["right"]]
    cv2.rectangle(frame, (left, max(0, top - 34)), (right, max(0, top - 10)), top_color, -1)
    cv2.rectangle(frame, (right + 10, top), (right + 34, bottom), right_color, -1)
    cv2.rectangle(frame, (left, max(0, top - 34)), (right, max(0, top - 10)), (245, 245, 245), 1)
    cv2.rectangle(frame, (right + 10, top), (right + 34, bottom), (245, 245, 245), 1)
    cv2.putText(frame, "TOP", (left + 10, max(18, top - 15)), FONT_BODY, 0.5, (20, 24, 28), 1, cv2.LINE_AA)
    cv2.putText(frame, "RIGHT", (right + 44, top + 30), FONT_BODY, 0.48, TEXT_MAIN, 1, cv2.LINE_AA)


def draw_cube_net(frame: np.ndarray, faces: dict[str, list[str]], selected_face: str | None = None, selected_idx: int | None = None) -> None:
    positions = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}
    cell = 22
    gap = 4
    face_span = cell * 3 + gap * 2
    origin_x = frame.shape[1] - (face_span * 4 + 80)
    origin_y = 140

    cv2.putText(frame, "Siatka kostki", (origin_x, origin_y - 25), FONT_TITLE, 0.72, TEXT_MAIN, 1, cv2.LINE_AA)
    for face_id in FACE_ORDER:
        grid_x, grid_y = positions[face_id]
        start_x = origin_x + grid_x * (face_span + 18)
        start_y = origin_y + grid_y * (face_span + 18)
        labels = faces.get(face_id, ["?"] * 9)
        preview = [FACE_TO_COLOR.get(label, "?") if label in FACE_TO_COLOR else "?" for label in labels]
        draw_face_preview(frame, start_x, start_y, preview, selected_idx if selected_face == face_id else None)
        cv2.putText(frame, face_id, (start_x + 22, start_y - 10), FONT_BODY, 0.58, TEXT_MAIN, 1, cv2.LINE_AA)


def draw_scan_ui(
    frame: np.ndarray,
    polygons: list[np.ndarray],
    stickers: list[StickerReading],
    captures: dict[str, FaceCapture],
    expected_center: str | None,
    stabilized_frames: int,
    status_message: str | None = None,
) -> np.ndarray:
    canvas = frame.copy()
    draw_polygon_overlay(canvas, polygons, stickers)
    draw_detection_orientation_bars(canvas, polygons, expected_center)

    live_faces = {COLOR_TO_FACE[color]: [COLOR_TO_FACE[s.color_code] for s in captures[color].stickers] for color in captures}
    draw_cube_net(canvas, live_faces)

    center_color = stickers[4].color_code
    panel_x = 18
    panel_y = 18
    panel_w = 330
    panel_h = 270
    banner_color = DRAW_COLORS.get(expected_center or center_color, ACCENT)
    cv2.rectangle(canvas, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (24, 29, 36), -1)
    cv2.rectangle(canvas, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), banner_color, 3)
    cv2.putText(canvas, "Skanowanie", (panel_x + 22, panel_y + 34), FONT_TITLE, 0.66, TEXT_MAIN, 1, cv2.LINE_AA)
    guide = SCAN_GUIDES.get(expected_center or "")
    current_label = COLOR_NAMES[expected_center] if expected_center else "KOMPLET"
    cv2.putText(canvas, f"Teraz skanuj: {current_label}", (panel_x + 22, panel_y + 78), FONT_TITLE, 0.58, TEXT_MAIN, 1, cv2.LINE_AA)
    hotkeys = [
        "SPACJA  zapisz sciane",
        "Z       cofnij ostatni skan",
        "ENTER   przejdz do wyniku",
        "R       reset",
        "Q       wyjdz",
    ]
    y = panel_y + 120
    for line in hotkeys:
        cv2.putText(canvas, line, (panel_x + 22, y), FONT_BODY, 0.48, TEXT_MUTED, 1, cv2.LINE_AA)
        y += 24
    if guide:
        note_y = y + 18
        cv2.line(canvas, (panel_x + 22, note_y - 20), (panel_x + panel_w - 22, note_y - 20), (54, 64, 76), 1, cv2.LINE_AA)
        cv2.putText(canvas, "TOP i RIGHT sa oznaczone przy siatce.", (panel_x + 22, note_y), FONT_BODY, 0.38, TEXT_MUTED, 1, cv2.LINE_AA)
    return canvas


def rotate_face_labels(labels: list[str], turns: int) -> list[str]:
    matrix = np.array(labels).reshape((3, 3))
    return np.rot90(matrix, -turns).reshape(9).tolist()


def build_face_results(
    captures: dict[str, FaceCapture],
    report: ScanReport,
) -> dict[str, list[str]]:
    results: dict[str, list[str]] = {}
    report.classification = []
    for color_code in COLOR_ORDER:
        if color_code not in captures:
            continue
        face_id = COLOR_TO_FACE[color_code]
        labels = [COLOR_TO_FACE[s.color_code] for s in captures[color_code].stickers]
        labels[4] = face_id
        results[face_id] = labels
    for color_code in COLOR_ORDER:
        if color_code not in captures:
            continue
        face_id = COLOR_TO_FACE[color_code]
        labels = results[face_id]
        report.classification.append(
            {
                "center_color": color_code,
                "face_id": face_id,
                "labels": labels,
                "raw_colors": [s.color_code for s in captures[color_code].stickers],
                "confidence_mean": round(float(np.mean([s.confidence for s in captures[color_code].stickers])), 3),
                "confidence_min": round(float(np.min([s.confidence for s in captures[color_code].stickers])), 3),
            }
        )
    return results


def sync_report_faces(report: ScanReport, faces: dict[str, list[str]]) -> None:
    report.classification = []
    for face_id in FACE_ORDER:
        labels = faces[face_id]
        report.classification.append(
            {
                "face_id": face_id,
                "labels": labels,
                "raw_colors": [FACE_TO_COLOR[label] for label in labels],
            }
        )


def compute_multiclass_metrics(predicted: dict[str, list[str]], ground_truth: dict[str, list[str]]) -> dict:
    total = 0
    correct = 0
    face_matches = 0
    confusion = {actual: {pred: 0 for pred in FACE_ORDER} for actual in FACE_ORDER}
    per_class = {face: {"tp": 0, "fp": 0, "fn": 0} for face in FACE_ORDER}

    for face_id in FACE_ORDER:
        predicted_labels = predicted[face_id]
        truth_labels = ground_truth[face_id]
        if predicted_labels == truth_labels:
            face_matches += 1
        for actual, pred in zip(truth_labels, predicted_labels):
            total += 1
            confusion[actual][pred] += 1
            if actual == pred:
                correct += 1
                per_class[actual]["tp"] += 1
            else:
                per_class[pred]["fp"] += 1
                per_class[actual]["fn"] += 1

    return {
        "stickers_total": total,
        "stickers_correct": correct,
        "stickers_incorrect": total - correct,
        "sticker_accuracy": round(correct / total, 4) if total else 0.0,
        "faces_total": len(FACE_ORDER),
        "faces_exact_match": face_matches,
        "face_accuracy": round(face_matches / len(FACE_ORDER), 4),
        "confusion_matrix": confusion,
        "per_class": per_class,
    }


def attach_metrics(report: ScanReport, faces: dict[str, list[str]], ground_truth: dict[str, list[str]] | None) -> None:
    metrics = {
        "capture_count": len(report.captures),
        "mean_capture_confidence": round(
            float(np.mean([capture["mean_confidence"] for capture in report.captures])),
            4,
        ) if report.captures else None,
        "preprocess_variant": report.trial.get("preprocess_variant"),
    }
    if ground_truth:
        metrics["ground_truth_available"] = True
        metrics["classification"] = compute_multiclass_metrics(faces, ground_truth)
    else:
        metrics["ground_truth_available"] = False
    report.metrics = metrics


def build_report_paths(report: ScanReport) -> tuple[Path, Path]:
    REPORTS_DIR.mkdir(exist_ok=True)
    trial_id = slugify(str(report.trial.get("trial_id", f"trial_{int(report.started_at)}")))
    scene_label = slugify(str(report.trial.get("scene_label", "unlabeled_scene")))
    lighting = slugify(str(report.trial.get("lighting_condition", "unlabeled")))
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(report.started_at))
    filename = f"{trial_id}__{scene_label}__{lighting}__{timestamp}.json"
    return REPORT_PATH, REPORTS_DIR / filename


def save_reports(report: ScanReport, fps_tracker: FpsTracker) -> None:
    report.performance = fps_tracker.snapshot()
    latest_report_path, archive_report_path = build_report_paths(report)
    report.save(latest_report_path)
    report.save(archive_report_path)
    fps_payload = json.dumps(report.performance, indent=2)
    FPS_REPORT_PATH.write_text(fps_payload, encoding="utf-8")
    fps_archive_path = archive_report_path.with_name(f"{archive_report_path.stem}__fps.json")
    fps_archive_path.write_text(fps_payload, encoding="utf-8")
    save_fps_summary()


def save_fps_summary() -> None:
    runs: list[dict] = []
    for path in sorted(REPORTS_DIR.glob("*__fps.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        phases = payload.get("phases", {})
        runs.append(
            {
                "report": path.name,
                "scanning_average_fps": phases.get("scanning", {}).get("average_fps"),
                "review_average_fps": phases.get("review", {}).get("average_fps"),
            }
        )

    def summarize_phase(key: str) -> dict:
        values = [float(run[key]) for run in runs if run.get(key) is not None]
        return {
            "runs_with_data": len(values),
            "mean_fps": round(float(np.mean(values)), 3) if values else None,
            "min_fps": round(min(values), 3) if values else None,
            "max_fps": round(max(values), 3) if values else None,
        }

    summary = {
        "generated_at": time.time(),
        "runs_total": len(runs),
        "scanning": summarize_phase("scanning_average_fps"),
        "review": summarize_phase("review_average_fps"),
        "runs": runs,
    }
    FPS_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def build_cube_state(results: dict[str, list[str]]) -> str:
    return "".join("".join(results[face_id]) for face_id in FACE_ORDER)


def copy_faces(faces: dict[str, list[str]]) -> dict[str, list[str]]:
    return {face_id: labels[:] for face_id, labels in faces.items()}


def facelet_to_pose(face_id: str, idx: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    row, col = divmod(idx, 3)
    if face_id == "U":
        return (col - 1, 1, row - 1), (0, 1, 0)
    if face_id == "D":
        return (col - 1, -1, 1 - row), (0, -1, 0)
    if face_id == "F":
        return (col - 1, 1 - row, 1), (0, 0, 1)
    if face_id == "B":
        return (1 - col, 1 - row, -1), (0, 0, -1)
    if face_id == "R":
        return (1, 1 - row, 1 - col), (1, 0, 0)
    if face_id == "L":
        return (-1, 1 - row, col - 1), (-1, 0, 0)
    raise ValueError(f"Nieznana sciana: {face_id}")


def pose_to_facelet(coord: tuple[int, int, int], normal: tuple[int, int, int]) -> tuple[str, int]:
    x, y, z = coord
    if normal == (0, 1, 0):
        return "U", (z + 1) * 3 + (x + 1)
    if normal == (0, -1, 0):
        return "D", (1 - z) * 3 + (x + 1)
    if normal == (0, 0, 1):
        return "F", (1 - y) * 3 + (x + 1)
    if normal == (0, 0, -1):
        return "B", (1 - y) * 3 + (1 - x)
    if normal == (1, 0, 0):
        return "R", (1 - y) * 3 + (1 - z)
    if normal == (-1, 0, 0):
        return "L", (1 - y) * 3 + (z + 1)
    raise ValueError(f"Nieznany normal: {normal}")


def rotate_vector(vec: tuple[int, int, int], axis: str, direction: int) -> tuple[int, int, int]:
    x, y, z = vec
    if axis == "x":
        return (x, -direction * z, direction * y)
    if axis == "y":
        return (direction * z, y, -direction * x)
    if axis == "z":
        return (-direction * y, direction * x, z)
    raise ValueError(f"Nieznana os obrotu: {axis}")


def apply_single_turn(faces: dict[str, list[str]], face_id: str) -> dict[str, list[str]]:
    move_specs = {
        "U": ("y", 1, -1),
        "D": ("y", -1, 1),
        "F": ("z", 1, -1),
        "B": ("z", -1, 1),
        "R": ("x", 1, -1),
        "L": ("x", -1, 1),
    }
    axis, layer, direction = move_specs[face_id]
    updated = copy_faces(faces)
    axis_idx = {"x": 0, "y": 1, "z": 2}[axis]
    for source_face in FACE_ORDER:
        for idx, label in enumerate(faces[source_face]):
            coord, normal = facelet_to_pose(source_face, idx)
            if coord[axis_idx] != layer:
                continue
            next_coord = rotate_vector(coord, axis, direction)
            next_normal = rotate_vector(normal, axis, direction)
            target_face, target_idx = pose_to_facelet(next_coord, next_normal)
            updated[target_face][target_idx] = label
    return updated


def apply_move(faces: dict[str, list[str]], move: str) -> dict[str, list[str]]:
    face_id = move[0]
    turns = 2 if move.endswith("2") else 3 if move.endswith("'") else 1
    updated = copy_faces(faces)
    for _ in range(turns):
        updated = apply_single_turn(updated, face_id)
    return updated


def move_to_beginner_text(move: str) -> str:
    face_names = {
        "U": "gorna sciane",
        "D": "dolna sciane",
        "F": "przednia sciane",
        "B": "tylna sciane",
        "R": "prawa sciane",
        "L": "lewa sciane",
    }
    face_text = face_names.get(move[0], move[0])
    if move.endswith("2"):
        return f"Obroc {face_text} o 180 stopni."
    direction = "przeciwnie do ruchu wskazowek zegara" if move.endswith("'") else "zgodnie z ruchem wskazowek zegara"
    return f"Obroc {face_text} o 90 stopni {direction}."


def reset_solution_progress(state: ReviewState) -> None:
    state.current_move_idx = 0
    state.current_faces = copy_faces(state.faces)


def advance_solution_step(state: ReviewState) -> None:
    if not state.solution:
        return
    moves = state.solution_moves()
    if state.current_move_idx < len(moves):
        set_solution_step(state, state.current_move_idx + 1)


def retreat_solution_step(state: ReviewState) -> None:
    if not state.solution:
        return
    if state.current_move_idx > 0:
        set_solution_step(state, state.current_move_idx - 1)


def set_solution_step(state: ReviewState, step_idx: int) -> None:
    moves = state.solution_moves()
    bounded_idx = max(0, min(step_idx, len(moves)))
    faces = copy_faces(state.faces)
    for move in moves[:bounded_idx]:
        faces = apply_move(faces, move)
    state.current_faces = faces
    state.current_move_idx = bounded_idx


def rotation_distance(turns: int) -> int:
    turns %= 4
    return min(turns, 4 - turns)


def orientation_rank(rotations: dict[str, int], solution: str) -> tuple[int, int, int]:
    changed_faces = sum(1 for turns in rotations.values() if turns % 4)
    turn_distance = sum(rotation_distance(turns) for turns in rotations.values())
    move_count = len(solution.split())
    return turn_distance, changed_faces, move_count


def orient_results(results: dict[str, list[str]], report: ScanReport) -> tuple[dict[str, list[str]], str, str, dict[str, int]]:
    valid_candidates: list[tuple[tuple[int, int, int], dict[str, int], dict[str, list[str]], str, str]] = []
    for turns_tuple in product(range(4), repeat=6):
        rotations = dict(zip(FACE_ORDER, turns_tuple))
        oriented = {face_id: rotate_face_labels(results[face_id], rotations[face_id]) for face_id in FACE_ORDER}
        cube_state = build_cube_state(oriented)
        try:
            solution = kociemba.solve(cube_state)
        except Exception:
            continue
        valid_candidates.append((orientation_rank(rotations, solution), rotations, oriented, cube_state, solution))
    if not valid_candidates:
        raise ValueError("Nie znaleziono poprawnej orientacji scian.")
    valid_candidates.sort(key=lambda item: item[0])
    rank, rotations, oriented_results, cube_state, solution = valid_candidates[0]
    best_rank_count = sum(1 for item in valid_candidates if item[0] == rank)
    report.notes.append(f"Poprawne orientacje brute-force: {len(valid_candidates)}")
    report.notes.append(
        "Ranking orientacji: "
        f"dystans={rank[0]}, zmienione_sciany={rank[1]}, ruchy={rank[2]}, remisow={best_rank_count}"
    )
    report.notes.append("Wybrane obroty: " + ", ".join(f"{face}={rotations[face] * 90}" for face in FACE_ORDER))
    if best_rank_count > 1:
        report.notes.append("Orientacja niejednoznaczna: kilka kandydatow ma ten sam najlepszy ranking.")
    return oriented_results, cube_state, solution, rotations


def evaluate_faces(
    faces: dict[str, list[str]],
    report: ScanReport,
    ground_truth: dict[str, list[str]] | None,
) -> tuple[dict[str, list[str]], str | None, str | None, str | None]:
    try:
        oriented_faces, cube_state, solution, rotations = orient_results(faces, report)
        sync_report_faces(report, oriented_faces)
        attach_metrics(report, oriented_faces, ground_truth)
        report.solver = {
            "cube_state": cube_state,
            "solution": solution,
            "move_count": len(solution.split()),
            "mapping_assumption": "U=W, R=R, F=G, D=Y, L=O, B=B",
            "status": "ok",
            "orientation_recovered": any(turns % 4 for turns in rotations.values()),
            "orientation_rotations": {face: rotations[face] * 90 for face in FACE_ORDER},
        }
        return oriented_faces, cube_state, solution, None
    except Exception as exc:
        sync_report_faces(report, faces)
        attach_metrics(report, faces, ground_truth)
        cube_state = build_cube_state(faces) if all(face in faces for face in FACE_ORDER) else None
        report.solver = {
            "cube_state": cube_state,
            "solution": None,
            "move_count": None,
            "mapping_assumption": "U=W, R=R, F=G, D=Y, L=O, B=B",
            "status": "invalid_state",
            "error": str(exc),
        }
        return faces, None, None, str(exc)


def build_review_state(
    captures: dict[str, FaceCapture],
    report: ScanReport,
    ground_truth: dict[str, list[str]] | None,
) -> ReviewState:
    results = build_face_results(captures, report)
    reviewed_faces, cube_state, solution, error_message = evaluate_faces(results, report, ground_truth)
    state = ReviewState(reviewed_faces, solution, cube_state, error_message)
    reset_solution_progress(state)
    return state


def handle_review_key(
    state: ReviewState,
    key: int,
    report: ScanReport,
    ground_truth: dict[str, list[str]] | None,
) -> str:
    if key in (ord("q"), 27):
        return "quit"
    if key in (ord("s"), ord("S")):
        return "scan"
    if key == ord("1"):
        state.solution_mode = "notation"
    if key == ord("2"):
        state.solution_mode = "beginner"
    if key in (ord("n"), ord("N")) and state.solution:
        advance_solution_step(state)
    if key in (ord("p"), ord("P")) and state.solution:
        retreat_solution_step(state)
    if key in ARROW_LEFT:
        state.selected_sticker_idx = state.selected_sticker_idx - 1 if state.selected_sticker_idx % 3 else state.selected_sticker_idx + 2
    if key in ARROW_RIGHT:
        state.selected_sticker_idx = state.selected_sticker_idx + 1 if state.selected_sticker_idx % 3 != 2 else state.selected_sticker_idx - 2
    if key in ARROW_UP:
        state.selected_sticker_idx = (state.selected_sticker_idx - 3) % 9
    if key in ARROW_DOWN:
        state.selected_sticker_idx = (state.selected_sticker_idx + 3) % 9
    if key == ord("["):
        state.selected_face_idx = (state.selected_face_idx - 1) % len(FACE_ORDER)
    if key == ord("]"):
        state.selected_face_idx = (state.selected_face_idx + 1) % len(FACE_ORDER)

    if key in KEY_TO_COLOR and state.selected_sticker_idx != 4:
        face_id = FACE_ORDER[state.selected_face_idx]
        state.faces[face_id][state.selected_sticker_idx] = COLOR_TO_FACE[KEY_TO_COLOR[key]]
        state.faces, state.cube_state, state.solution, state.error_message = evaluate_faces(state.faces, report, ground_truth)
        reset_solution_progress(state)
    return "continue"


def draw_review_ui(base_frame: np.ndarray, state: ReviewState) -> np.ndarray:
    canvas = base_frame.copy()
    overlay = np.full((base_frame.shape[0], 430, 3), BG_COLOR, dtype=np.uint8)
    canvas[:, :430] = overlay
    cv2.rectangle(canvas, (18, 18), (412, base_frame.shape[0] - 18), (24, 29, 36), -1)
    cv2.rectangle(canvas, (18, 18), (412, base_frame.shape[0] - 18), (64, 76, 90), 1)
    cv2.putText(canvas, "Wynik i korekta", (38, 56), FONT_TITLE, 0.8, TEXT_MAIN, 1, cv2.LINE_AA)
    info = [
        "[] sciana  |  strzalki pole  |  W/R/G/Y/O/B kolor",
        "S skanowanie  |  ENTER raport  |  Q koniec",
    ]
    y = 90
    for line in info:
        cv2.putText(canvas, line, (38, y), FONT_BODY, 0.44, TEXT_MUTED, 1, cv2.LINE_AA)
        y += 22

    face_id = FACE_ORDER[state.selected_face_idx]
    cv2.rectangle(canvas, (38, 142), (400, 204), PANEL_COLOR, -1)
    cv2.rectangle(canvas, (38, 142), (400, 204), (64, 76, 90), 1)
    cv2.putText(canvas, f"Sciana: {face_id}", (54, 172), FONT_TITLE, 0.62, ACCENT, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Pole: {state.selected_sticker_idx}", (220, 172), FONT_BODY, 0.54, TEXT_MAIN, 1, cv2.LINE_AA)
    cv2.putText(canvas, "Korekta dotyczy stanu startowego.", (54, 194), FONT_BODY, 0.38, TEXT_MUTED, 1, cv2.LINE_AA)

    shown_faces = state.current_faces or state.faces
    draw_cube_net(canvas, shown_faces, face_id, state.selected_sticker_idx if state.current_move_idx == 0 else None)

    if state.solution:
        moves = state.solution_moves()
        total = len(moves)
        active_move_idx = min(state.current_move_idx, total - 1) if total else 0
        next_move = moves[state.current_move_idx] if state.current_move_idx < total else None
        cv2.putText(canvas, "Prezentacja", (38, 252), FONT_TITLE, 0.66, TEXT_MAIN, 1, cv2.LINE_AA)
        cv2.putText(canvas, "Kliknij przycisk albo uzyj: 1, 2, P, N", (38, 280), FONT_BODY, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
        for action, label in (("notation", "Notacja"), ("beginner", "Dla poczatkujacych")):
            left, top, right, bottom = REVIEW_BUTTONS[action]
            active = action == state.solution_mode
            cv2.rectangle(canvas, (left, top), (right, bottom), PANEL_ALT if active else (30, 36, 44), -1)
            cv2.rectangle(canvas, (left, top), (right, bottom), ACCENT if active else (58, 66, 78), 1)
            cv2.putText(canvas, label, (left + 12, top + 25), FONT_BODY, 0.48, TEXT_MAIN, 1, cv2.LINE_AA)

        cv2.putText(canvas, f"Krok {state.current_move_idx}/{total}", (38, 372), FONT_BODY, 0.58, TEXT_MAIN, 1, cv2.LINE_AA)
        if state.solution_mode == "notation":
            x = 38
            y = 410
            for idx, move in enumerate(moves):
                token = f"{idx + 1}.{move}"
                text_size = cv2.getTextSize(token, FONT_BODY, 0.46, 1)[0]
                token_w = text_size[0] + 18
                if x + token_w > 400:
                    x = 38
                    y += 36
                is_current = idx == active_move_idx and state.current_move_idx < total
                bg = PANEL_ALT if is_current else (30, 36, 44)
                border = SUCCESS if is_current else (54, 64, 76)
                cv2.rectangle(canvas, (x, y - 22), (x + token_w, y + 8), bg, -1)
                cv2.rectangle(canvas, (x, y - 22), (x + token_w, y + 8), border, 1)
                cv2.putText(canvas, token, (x + 8, y), FONT_BODY, 0.46, SUCCESS if is_current else TEXT_MAIN, 1, cv2.LINE_AA)
                x += token_w + 8
        elif next_move:
            move_text = move_to_beginner_text(next_move)
            cv2.putText(canvas, "Aktualny ruch:", (38, 420), FONT_TITLE, 0.54, TEXT_MAIN, 1, cv2.LINE_AA)
            words = move_text.split()
            line = []
            row = 452
            for word in words:
                if len(" ".join(line + [word])) > 38:
                    cv2.putText(canvas, " ".join(line), (38, row), FONT_BODY, 0.5, SUCCESS, 1, cv2.LINE_AA)
                    line = [word]
                    row += 25
                else:
                    line.append(word)
            if line:
                cv2.putText(canvas, " ".join(line), (38, row), FONT_BODY, 0.5, SUCCESS, 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "Kostka ulozona.", (38, 420), FONT_TITLE, 0.6, SUCCESS, 1, cv2.LINE_AA)

        for action, label in (("prev", "< Poprzedni"), ("next", "Nastepny >")):
            left, top, right, bottom = REVIEW_BUTTONS[action]
            enabled = state.current_move_idx > 0 if action == "prev" else state.current_move_idx < total
            cv2.rectangle(canvas, (left, top), (right, bottom), PANEL_ALT if enabled else (32, 36, 42), -1)
            cv2.rectangle(canvas, (left, top), (right, bottom), SUCCESS if enabled else (54, 60, 68), 1)
            cv2.putText(canvas, label, (left + 14, top + 27), FONT_BODY, 0.52, TEXT_MAIN if enabled else TEXT_MUTED, 1, cv2.LINE_AA)
    if state.error_message:
        cv2.putText(canvas, "Blad stanu kostki:", (38, 252), FONT_TITLE, 0.66, ERROR, 1, cv2.LINE_AA)
        cv2.putText(canvas, state.error_message[:52], (38, 284), FONT_BODY, 0.48, ERROR, 1, cv2.LINE_AA)
    return canvas


def capture_faces(
    camera_index: int,
    report: ScanReport,
    fps_tracker: FpsTracker,
    captures: dict[str, FaceCapture] | None = None,
) -> tuple[dict[str, FaceCapture], np.ndarray]:
    cap = open_camera_capture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Nie udalo sie otworzyc kamery.")

    captures = dict(captures or {})
    last_frame = None
    status_message = "Zeskanuj sciane wedlug lewego panelu: centrum, gora i prawa strona."
    sticker_history: deque[list[StickerReading]] = deque(maxlen=STABILIZATION_WINDOW)
    report.trial["preprocess_variant"] = PREPROCESS_VARIANT
    report.trial["stabilization_window"] = STABILIZATION_WINDOW
    report.trial["scan_order"] = SCAN_ORDER
    report.trial["scan_guides"] = SCAN_GUIDES
    fps_tracker.start_phase("scanning")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Nie udalo sie odczytac klatki z kamery.")
            frame = standardize_frame(frame)
            last_frame = frame.copy()
            stickers, polygons = extract_center_face(frame)
            sticker_history.append(stickers)
            stabilized_stickers = aggregate_sticker_history(list(sticker_history))
            display_stickers = stabilized_stickers or stickers
            expected_center = next_scan_color(captures)
            scan_view = draw_scan_ui(
                frame,
                polygons,
                display_stickers,
                captures,
                expected_center,
                len(sticker_history),
                status_message,
            )
            show_frame(scan_view)
            fps_tracker.record_frame("scanning")
            key = cv2.waitKeyEx(1)
            if window_was_closed():
                raise KeyboardInterrupt

            if key in (ord("q"), 27):
                raise KeyboardInterrupt
            if key == ord("r"):
                captures.clear()
                report.captures = []
                save_scan_predictions_report(captures, report)
                sticker_history.clear()
                status_message = "Reset wykonany. Zacznij skanowanie od pierwszej wskazanej sciany."
                report.notes.append("Reset skanu wykonany przez uzytkownika.")
                continue
            if key in UNDO_KEYS:
                undone = undo_last_capture(captures, report)
                save_scan_predictions_report(captures, report)
                sticker_history.clear()
                if undone:
                    status_message = f"Cofnieto sciane {undone}. Zeskanuj ja ponownie po sprawdzeniu kadru."
                    report.notes.append(f"Cofnieto ostatni skan: {undone}.")
                else:
                    status_message = "Nie ma jeszcze zadnej sciany do cofniecia."
                continue
            if key == 32:
                expected_center = next_scan_color(captures)
                if expected_center is None:
                    status_message = "Wszystkie sciany sa juz zapisane. ENTER przechodzi do review."
                    continue
                frame_observations = compute_frame_observations(frame)
                captured_at = time.time()
                stable_stickers = aggregate_sticker_history(list(sticker_history))
                center_detected = stable_stickers[4].color_code
                center_color = expected_center
                captured_stickers = force_center_color(stable_stickers, center_color)
                capture = FaceCapture(
                    center_color=center_color,
                    stickers=captured_stickers,
                    captured_at=captured_at,
                    brightness_mean=float(np.mean([s.hsv[2] for s in captured_stickers])),
                    saturation_mean=float(np.mean([s.hsv[1] for s in captured_stickers])),
                )
                captures[center_color] = capture
                save_scan_predictions_report(captures, report)
                next_color = next_scan_color(captures)
                if next_color:
                    status_message = (
                        f"Zapisano sciane {center_color}. Sprawdz miniatury; jesli jest blad, nacisnij Z. "
                        f"Potem skanuj sciane {next_color}."
                    )
                else:
                    status_message = "Zapisano komplet 6 scian. Sprawdz miniatury; Z cofa ostatni skan, ENTER przechodzi do review."
                annotated_scan_view = draw_scan_ui(
                    frame,
                    polygons,
                    captured_stickers,
                    captures,
                    next_color,
                    len(sticker_history),
                    status_message,
                )
                screenshot_paths = save_scan_screenshots(frame, annotated_scan_view, report, center_color, captured_at)
                report.captures.append(
                    {
                        "center_color": center_color,
                        "detected_center_color": center_detected,
                        "stabilized_frames": len(sticker_history),
                        "captured_at": captured_at,
                        "brightness_mean": round(capture.brightness_mean, 2),
                        "saturation_mean": round(capture.saturation_mean, 2),
                        "mean_confidence": round(float(np.mean([s.confidence for s in captured_stickers])), 3),
                        "screenshots": screenshot_paths,
                        "frame_observations": frame_observations,
                        "stickers": [
                            {
                                "index": idx,
                                "bgr": [round(float(value), 2) for value in sticker.bgr],
                                "hsv": [round(float(value), 2) for value in sticker.hsv],
                                "lab": [round(float(value), 2) for value in sticker.lab],
                                "color_code": sticker.color_code,
                                "confidence": round(float(sticker.confidence), 3),
                            }
                            for idx, sticker in enumerate(captured_stickers)
                        ],
                    }
                )
                sticker_history.clear()
            if key in (13, 10) and len(captures) == 6:
                return captures, last_frame
    finally:
        cap.release()


def run_app() -> None:
    global REVIEW_MOUSE_ACTION
    configure_opencv_logging()
    window_flags = cv2.WINDOW_NORMAL
    if hasattr(cv2, "WINDOW_KEEPRATIO"):
        window_flags |= cv2.WINDOW_KEEPRATIO
    cv2.namedWindow(WINDOW_NAME, window_flags)
    cv2.setMouseCallback(WINDOW_NAME, handle_mouse_event)
    cv2.resizeWindow(WINDOW_NAME, 1400, 788)
    report = ScanReport()
    fps_tracker = FpsTracker()
    experiment_config = load_optional_json(EXPERIMENT_CONFIG_PATH)
    ground_truth_payload = load_optional_json(GROUND_TRUTH_PATH)
    ground_truth = normalize_ground_truth_faces(ground_truth_payload) if ground_truth_payload else None
    report.experiment = {
        "name": experiment_config.get("experiment_name", "rubik_stage2_research"),
        "operator": experiment_config.get("operator", "unknown"),
        "dataset_split": experiment_config.get("dataset_split", "test"),
        "input_source": experiment_config.get("input_source", "camera"),
    }
    report.trial = {
        "trial_id": experiment_config.get("trial_id", f"trial_{int(report.started_at)}"),
        "scene_label": experiment_config.get("scene_label", "unlabeled_scene"),
        "lighting_condition": experiment_config.get("lighting_condition", "unlabeled"),
        "preprocess_variant": PREPROCESS_VARIANT,
        "ground_truth_path": str(GROUND_TRUTH_PATH) if ground_truth else None,
    }
    if experiment_config.get("notes"):
        report.notes.extend([str(note) for note in experiment_config["notes"]])
    camera_index = choose_camera_index_ui()
    report.notes.append(f"Wybrana kamera: {camera_index}")

    captures: dict[str, FaceCapture] = {}
    while True:
        try:
            captures, last_frame = capture_faces(camera_index, report, fps_tracker, captures)
        except KeyboardInterrupt:
            fps_tracker.end_active_phase()
            save_reports(report, fps_tracker)
            cv2.destroyAllWindows()
            return
        REVIEW_MOUSE_ACTION = None
        review = build_review_state(captures, report, ground_truth)
        fps_tracker.start_phase("review")

        while True:
            review_view = draw_review_ui(last_frame, review)
            show_frame(review_view)
            fps_tracker.record_frame("review")
            key = cv2.waitKeyEx(30)
            mouse_action = REVIEW_MOUSE_ACTION
            REVIEW_MOUSE_ACTION = None
            if mouse_action == "notation":
                review.solution_mode = "notation"
                continue
            if mouse_action == "beginner":
                review.solution_mode = "beginner"
                continue
            if mouse_action == "prev":
                retreat_solution_step(review)
                continue
            if mouse_action == "next":
                advance_solution_step(review)
                continue
            if window_was_closed():
                fps_tracker.end_active_phase()
                save_reports(report, fps_tracker)
                cv2.destroyAllWindows()
                return
            if key in (13, 10):
                review.faces, review.cube_state, review.solution, review.error_message = evaluate_faces(review.faces, report, ground_truth)
                reset_solution_progress(review)
                save_reports(report, fps_tracker)
                continue
            action = handle_review_key(review, key, report, ground_truth)
            if action == "quit":
                fps_tracker.end_active_phase()
                save_reports(report, fps_tracker)
                cv2.destroyAllWindows()
                return
            if action == "scan":
                break

    fps_tracker.end_active_phase()
    save_reports(report, fps_tracker)
    cv2.destroyAllWindows()


def main() -> None:
    try:
        run_app()
    except KeyboardInterrupt:
        cv2.destroyAllWindows()
    except Exception as exc:
        cv2.destroyAllWindows()
        print(f"Blad: {exc}")


if __name__ == "__main__":
    main()
