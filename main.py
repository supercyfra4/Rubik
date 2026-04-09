from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import cv2
import kociemba
import numpy as np


WINDOW_NAME = "Rubik Cube Scanner"
REPORT_PATH = Path("scan_report.json")
REPORTS_DIR = Path("reports")
EXPERIMENT_CONFIG_PATH = Path("experiment_config.json")
GROUND_TRUTH_PATH = Path("ground_truth_faces.json")
DISPLAY_FRAME_SIZE = (1280, 720)
FACE_ORDER = ["U", "R", "F", "D", "L", "B"]
COLOR_ORDER = ["W", "R", "G", "Y", "O", "B"]
COLOR_TO_FACE = {"W": "U", "R": "R", "G": "F", "Y": "D", "O": "L", "B": "B"}
FACE_TO_COLOR = {value: key for key, value in COLOR_TO_FACE.items()}
COLOR_NAMES = {"W": "WHITE", "R": "RED", "G": "GREEN", "Y": "YELLOW", "O": "ORANGE", "B": "BLUE"}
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
class ScanReport:
    started_at: float = field(default_factory=time.time)
    experiment: dict = field(default_factory=dict)
    trial: dict = field(default_factory=dict)
    captures: list[dict] = field(default_factory=list)
    classification: list[dict] = field(default_factory=list)
    solver: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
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
        canvas = np.full((460, 820, 3), BG_COLOR, dtype=np.uint8)
        cv2.rectangle(canvas, (26, 24), (794, 436), PANEL_COLOR, -1)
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

        y = 160
        for idx, camera_index in enumerate(available):
            top = y + idx * 56
            fill = PANEL_ALT if idx == selected else (24, 29, 36)
            border = ACCENT if idx == selected else (58, 66, 78)
            cv2.rectangle(canvas, (46, top - 28), (774, top + 18), fill, -1)
            cv2.rectangle(canvas, (46, top - 28), (774, top + 18), border, 2 if idx == selected else 1)
            if idx == selected:
                cv2.rectangle(canvas, (46, top - 28), (54, top + 18), ACCENT, -1)
            cv2.putText(canvas, f"Kamera {camera_index}", (72, top + 2), FONT_TITLE, 0.72, TEXT_MAIN, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Indeks urzadzenia: {camera_index}", (72, top + 26), FONT_BODY, 0.5, TEXT_MUTED, 1, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, canvas)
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


def classify_color(bgr: np.ndarray, hsv: np.ndarray, lab: np.ndarray) -> tuple[str, float]:
    blue = float(bgr[0])
    green = float(bgr[1])
    red = float(bgr[2])
    rg_diff = red - green
    rb_diff = red - blue
    h = float(hsv[0])
    s = float(hsv[1])
    v = float(hsv[2])
    a = float(lab[1])
    b = float(lab[2])

    brightness = (red + green + blue) / 3.0

    # Reguly BGR dla najbardziej jednoznacznych przypadkow.
    if brightness > 150 and s < 60 and abs(red - green) < 45 and abs(red - blue) < 45:
        return "W", 0.92

    if green > 150 and green > red + 35 and green > blue + 35:
        return "G", 0.9

    if blue > 145 and blue > red + 45 and blue > green + 25:
        return "B", 0.92

    if red > 150 and green > 130 and blue < 120 and abs(red - green) < 70:
        return "Y", 0.88

    # Rozroznienie czerwonego i pomaranczowego wymaga dodatkowych warunkow.
    if red > 120 and red > blue + 35 and s > 70:
        # Odcien jest tutaj najsilniejszym sygnalem rozdzielajacym.
        if h >= 170 or h <= 6:
            return "R", 0.96
        if 9 <= h <= 24 and green >= 85:
            return "O", 0.96

        # W strefie przejsciowej pomocna jest relacja miedzy kanalem czerwonym i zielonym.
        if green >= 95 and rg_diff <= 125:
            return "O", 0.88
        if green <= 80 and rg_diff >= 135:
            return "R", 0.88

        # Dodatkowe rozstrzygniecie w przestrzeni LAB.
        if b >= 170 and green > 90:
            return "O", 0.8
        if a >= 165 and green < 85:
            return "R", 0.8

    # Reguly pomocnicze HSV/LAB dla pozostalych kolorow.
    if s < 70 and v > 120 and abs(a - 128) < 18 and abs(b - 128) < 22:
        return "W", 0.78

    if 18 <= h <= 42 and s > 75 and v > 90:
        return "Y", 0.76

    if 38 <= h <= 92 and s > 65 and green >= red and green >= blue:
        return "G", 0.74

    if 95 <= h <= 145 and s > 65 and blue >= red and blue >= green:
        return "B", 0.78

    # Fallback oparty na prostym scorowaniu odleglosci od prototypow kolorow.
    fallback_scores = {
        "W": abs(s - 25) * 1.3 + abs(v - 220) * 0.5 + abs(a - 128) * 0.8 + abs(b - 128) * 0.8,
        "Y": abs(h - 30) * 2.6 + abs(red - green) * 0.5 + abs(blue - 60) * 0.4,
        "O": abs(h - 15) * 2.4 + abs(green - 120) * 0.45 + abs(red - 210) * 0.2,
        "R": min(abs(h - 0), abs(h - 179)) * 2.6 + abs(green - 70) * 0.4 + abs(red - 190) * 0.2 + abs(a - 170) * 0.55,
        "G": abs(h - 60) * 2.2 + abs(green - 170) * 0.25,
        "B": abs(h - 110) * 2.2 + abs(blue - 170) * 0.25,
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
        bgr_mean = roi_bgr.mean(axis=(0, 1))
        hsv_mean = roi_hsv.mean(axis=(0, 1))
        lab_mean = roi_lab.mean(axis=(0, 1))
        color_code, confidence = classify_color(bgr_mean, hsv_mean, lab_mean)
        stickers.append(StickerReading(bgr_mean.tolist(), hsv_mean.tolist(), lab_mean.tolist(), color_code, confidence))
    return stickers


def extract_center_face(frame: np.ndarray) -> tuple[list[StickerReading], list[np.ndarray]]:
    rects = build_center_grid(frame.shape)
    stickers = extract_stickers_from_rects(frame, rects)
    polygons = []
    for x, y, w, h in rects:
        polygons.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int32))
    return stickers, polygons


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
) -> np.ndarray:
    canvas = frame.copy()
    draw_polygon_overlay(canvas, polygons, stickers)

    live_faces = {COLOR_TO_FACE[color]: [COLOR_TO_FACE[s.color_code] for s in captures[color].stickers] for color in captures}
    draw_cube_net(canvas, live_faces)

    center_color = stickers[4].color_code
    center = stickers[4]
    cb, cg, cr = [int(round(value)) for value in center.bgr]
    cv2.rectangle(canvas, (16, 16), (760, 202), PANEL_COLOR, -1)
    cv2.rectangle(canvas, (16, 16), (760, 202), (56, 68, 82), 1)
    cv2.putText(canvas, "Tryb skanowania", (32, 46), FONT_TITLE, 0.74, TEXT_MAIN, 1, cv2.LINE_AA)
    lines = [
        f"Srodek: {center_color} / {COLOR_NAMES[center_color]} | stala siatka 3x3",
        "SPACJA = zapisz sciane, R = reset, ENTER = review po 6 scianach, Q = wyjdz",
        "Ustaw srodek skanowanej sciany w obrebie 9 pol AR na srodku kadru.",
        f"Zapisane: {' '.join(color for color in COLOR_ORDER if color in captures) or 'brak'}",
        f"Preprocessing: {PREPROCESS_VARIANT} | {PREPROCESS_DESCRIPTION}",
        f"CENTER BGR=({cb},{cg},{cr})",
    ]
    y = 76
    for line in lines:
        color = TEXT_MUTED if "CENTER " in line else TEXT_MAIN
        cv2.putText(canvas, line, (32, y), FONT_BODY, 0.56, color, 1, cv2.LINE_AA)
        y += 24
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


def build_cube_state(results: dict[str, list[str]]) -> str:
    return "".join("".join(results[face_id]) for face_id in FACE_ORDER)


def orient_results(results: dict[str, list[str]], report: ScanReport) -> tuple[dict[str, list[str]], str, str]:
    valid_candidates: list[tuple[int, dict[str, int], dict[str, list[str]], str, str]] = []
    for turns_tuple in product(range(4), repeat=6):
        rotations = dict(zip(FACE_ORDER, turns_tuple))
        oriented = {face_id: rotate_face_labels(results[face_id], rotations[face_id]) for face_id in FACE_ORDER}
        cube_state = build_cube_state(oriented)
        try:
            solution = kociemba.solve(cube_state)
        except Exception:
            continue
        valid_candidates.append((sum(turns_tuple), rotations, oriented, cube_state, solution))
    if not valid_candidates:
        raise ValueError("Nie znaleziono poprawnej orientacji scian.")
    valid_candidates.sort(key=lambda item: item[0])
    _, rotations, oriented_results, cube_state, solution = valid_candidates[0]
    report.notes.append(f"Poprawne orientacje brute-force: {len(valid_candidates)}")
    report.notes.append("Wybrane obroty: " + ", ".join(f"{face}={rotations[face] * 90}" for face in FACE_ORDER))
    return oriented_results, cube_state, solution


def evaluate_faces(
    faces: dict[str, list[str]],
    report: ScanReport,
    ground_truth: dict[str, list[str]] | None,
) -> tuple[dict[str, list[str]], str | None, str | None, str | None]:
    try:
        cube_state = build_cube_state(faces)
        solution = kociemba.solve(cube_state)
        sync_report_faces(report, faces)
        attach_metrics(report, faces, ground_truth)
        report.solver = {
            "cube_state": cube_state,
            "solution": solution,
            "move_count": len(solution.split()),
            "mapping_assumption": "U=W, R=R, F=G, D=Y, L=O, B=B",
            "status": "ok",
        }
        return faces, cube_state, solution, None
    except Exception as exc:
        try:
            oriented_faces, cube_state, solution = orient_results(faces, report)
            sync_report_faces(report, oriented_faces)
            attach_metrics(report, oriented_faces, ground_truth)
            report.solver = {
                "cube_state": cube_state,
                "solution": solution,
                "move_count": len(solution.split()),
                "mapping_assumption": "U=W, R=R, F=G, D=Y, L=O, B=B",
                "status": "ok",
                "orientation_recovered": True,
            }
            return oriented_faces, cube_state, solution, None
        except Exception:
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
    return ReviewState(reviewed_faces, solution, cube_state, error_message)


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
    return "continue"


def draw_review_ui(base_frame: np.ndarray, state: ReviewState) -> np.ndarray:
    canvas = base_frame.copy()
    overlay = np.full((base_frame.shape[0], 450, 3), BG_COLOR, dtype=np.uint8)
    canvas[:, :450] = overlay
    cv2.rectangle(canvas, (18, 18), (412, base_frame.shape[0] - 18), PANEL_COLOR, -1)
    cv2.rectangle(canvas, (18, 18), (412, base_frame.shape[0] - 18), (58, 66, 78), 1)
    cv2.putText(canvas, "Review / reczna korekta", (34, 52), FONT_TITLE, 0.82, TEXT_MAIN, 1, cv2.LINE_AA)
    info = [
        "[] zmieniaja sciane, strzalki poruszaja zaznaczenie",
        "W/R/G/Y/O/B ustawia kolor, srodek jest zablokowany",
        "S = powrot do skanowania, ENTER zapisuje raport, Q konczy program",
    ]
    y = 86
    for line in info:
        cv2.putText(canvas, line, (34, y), FONT_BODY, 0.48, TEXT_MUTED, 1, cv2.LINE_AA)
        y += 22

    face_id = FACE_ORDER[state.selected_face_idx]
    cv2.putText(canvas, f"Wybrana sciana: {face_id}", (34, 160), FONT_TITLE, 0.68, ACCENT, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Pole: {state.selected_sticker_idx}", (34, 190), FONT_BODY, 0.58, TEXT_MAIN, 1, cv2.LINE_AA)

    draw_cube_net(canvas, state.faces, face_id, state.selected_sticker_idx)

    if state.solution:
        cv2.putText(canvas, "Rozwiazanie:", (34, 252), FONT_TITLE, 0.66, TEXT_MAIN, 1, cv2.LINE_AA)
        wrapped = state.solution.split()
        line = []
        row = 284
        for move in wrapped:
            if len(" ".join(line + [move])) > 30:
                cv2.putText(canvas, " ".join(line), (34, row), FONT_BODY, 0.56, SUCCESS, 1, cv2.LINE_AA)
                line = [move]
                row += 26
            else:
                line.append(move)
        if line:
            cv2.putText(canvas, " ".join(line), (34, row), FONT_BODY, 0.56, SUCCESS, 1, cv2.LINE_AA)
    if state.error_message:
        cv2.putText(canvas, "Blad stanu kostki:", (34, 252), FONT_TITLE, 0.66, ERROR, 1, cv2.LINE_AA)
        cv2.putText(canvas, state.error_message[:52], (34, 284), FONT_BODY, 0.48, ERROR, 1, cv2.LINE_AA)
    return canvas


def capture_faces(
    camera_index: int,
    report: ScanReport,
    captures: dict[str, FaceCapture] | None = None,
) -> tuple[dict[str, FaceCapture], np.ndarray]:
    cap = open_camera_capture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Nie udalo sie otworzyc kamery.")

    captures = dict(captures or {})
    last_frame = None
    report.trial["preprocess_variant"] = PREPROCESS_VARIANT
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Nie udalo sie odczytac klatki z kamery.")
            frame = standardize_frame(frame)
            last_frame = frame.copy()
            stickers, polygons = extract_center_face(frame)
            scan_view = draw_scan_ui(frame, polygons, stickers, captures)
            cv2.imshow(WINDOW_NAME, scan_view)
            key = cv2.waitKeyEx(1)
            if window_was_closed():
                raise KeyboardInterrupt

            if key in (ord("q"), 27):
                raise KeyboardInterrupt
            if key == ord("r"):
                captures.clear()
                report.captures = []
                report.notes.append("Reset skanu wykonany przez uzytkownika.")
                continue
            if key == 32:
                frame_observations = compute_frame_observations(frame)
                captured_at = time.time()
                center_color = stickers[4].color_code
                capture = FaceCapture(
                    center_color=center_color,
                    stickers=stickers,
                    captured_at=captured_at,
                    brightness_mean=float(np.mean([s.hsv[2] for s in stickers])),
                    saturation_mean=float(np.mean([s.hsv[1] for s in stickers])),
                )
                captures[center_color] = capture
                report.captures.append(
                    {
                        "center_color": center_color,
                        "captured_at": captured_at,
                        "brightness_mean": round(capture.brightness_mean, 2),
                        "saturation_mean": round(capture.saturation_mean, 2),
                        "mean_confidence": round(float(np.mean([s.confidence for s in stickers])), 3),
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
                            for idx, sticker in enumerate(stickers)
                        ],
                    }
                )
            if key in (13, 10) and len(captures) == 6:
                return captures, last_frame
    finally:
        cap.release()


def run_app() -> None:
    configure_opencv_logging()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1400, 900)
    report = ScanReport()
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
        captures, last_frame = capture_faces(camera_index, report, captures)
        review = build_review_state(captures, report, ground_truth)

        while True:
            review_view = draw_review_ui(last_frame, review)
            cv2.imshow(WINDOW_NAME, review_view)
            key = cv2.waitKeyEx(0)
            if window_was_closed():
                latest_report_path, archive_report_path = build_report_paths(report)
                report.save(latest_report_path)
                report.save(archive_report_path)
                cv2.destroyAllWindows()
                return
            if key in (13, 10):
                review.faces, review.cube_state, review.solution, review.error_message = evaluate_faces(review.faces, report, ground_truth)
                latest_report_path, archive_report_path = build_report_paths(report)
                report.save(latest_report_path)
                report.save(archive_report_path)
                continue
            action = handle_review_key(review, key, report, ground_truth)
            if action == "quit":
                latest_report_path, archive_report_path = build_report_paths(report)
                report.save(latest_report_path)
                report.save(archive_report_path)
                cv2.destroyAllWindows()
                return
            if action == "scan":
                break

    latest_report_path, archive_report_path = build_report_paths(report)
    report.save(latest_report_path)
    report.save(archive_report_path)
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
