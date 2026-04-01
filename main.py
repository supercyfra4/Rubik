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
FACE_ORDER = ["U", "R", "F", "D", "L", "B"]
COLOR_ORDER = ["W", "R", "G", "Y", "O", "B"]
COLOR_TO_FACE = {"W": "U", "R": "R", "G": "F", "Y": "D", "O": "L", "B": "B"}
FACE_TO_COLOR = {value: key for key, value in COLOR_TO_FACE.items()}
COLOR_NAMES = {"W": "WHITE", "R": "RED", "G": "GREEN", "Y": "YELLOW", "O": "ORANGE", "B": "BLUE"}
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
    captures: list[dict] = field(default_factory=list)
    classification: list[dict] = field(default_factory=list)
    solver: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def save(self, path: Path) -> None:
        payload = {
            "started_at": self.started_at,
            "captures": self.captures,
            "classification": self.classification,
            "solver": self.solver,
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


def list_available_cameras(max_index: int = 6) -> list[int]:
    available: list[int] = []
    for camera_index in range(max_index):
        cap = cv2.VideoCapture(camera_index)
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
        canvas = np.full((420, 760, 3), 28, dtype=np.uint8)
        lines = [
            "Wybierz kamere",
            "Strzalki gora/dol zmieniaja wybor, ENTER zatwierdza, Q konczy.",
            "",
        ]
        y = 60
        for line in lines:
            cv2.putText(canvas, line, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8 if y == 60 else 0.55, (240, 240, 240), 1, cv2.LINE_AA)
            y += 34

        for idx, camera_index in enumerate(available):
            color = (0, 220, 255) if idx == selected else (180, 180, 180)
            prefix = ">" if idx == selected else " "
            cv2.putText(
                canvas,
                f"{prefix} Kamera {camera_index}",
                (60, y + idx * 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2 if idx == selected else 1,
                cv2.LINE_AA,
            )

        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            raise KeyboardInterrupt
        if key in (13, 10):
            return available[selected]
        if key in (81, ord("a")):
            selected = (selected - 1) % len(available)
        if key in (83, ord("d")):
            selected = (selected + 1) % len(available)
        if key in (82, ord("w")):
            selected = (selected - 1) % len(available)
        if key in (84, ord("s")):
            selected = (selected + 1) % len(available)


def normalize_frame(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_channel)
    normalized_lab = cv2.merge((l_equalized, a_channel, b_channel))
    normalized_bgr = cv2.cvtColor(normalized_lab, cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2HSV)
    return normalized_bgr, hsv, normalized_lab


def classify_color(hsv: np.ndarray, lab: np.ndarray) -> tuple[str, float]:
    h = float(hsv[0])
    s = float(hsv[1])
    v = float(hsv[2])
    a = float(lab[1])
    b = float(lab[2])

    if s < 55 and v > 120:
        return "W", min(1.0, 0.55 + ((255.0 - s) / 255.0) * 0.25 + (v / 255.0) * 0.2)
    if 20 <= h <= 40 and s > 70 and v > 80:
        return "Y", min(1.0, 0.6 + (s / 255.0) * 0.2 + (v / 255.0) * 0.2)
    if 8 <= h < 20 and s > 80 and v > 60:
        return "O", min(1.0, 0.55 + (s / 255.0) * 0.3 + (v / 255.0) * 0.15)
    if (h < 8 or h >= 170) and s > 90 and v > 60:
        return "R", min(1.0, 0.55 + (s / 255.0) * 0.3 + (v / 255.0) * 0.15)
    if 40 <= h <= 90 and s > 60 and v > 50:
        return "G", min(1.0, 0.5 + (s / 255.0) * 0.25 + (v / 255.0) * 0.25)
    if 90 < h <= 140 and s > 60 and v > 45:
        return "B", min(1.0, 0.5 + (s / 255.0) * 0.25 + (v / 255.0) * 0.25)

    distances = {
        "W": abs(s - 20) * 1.8 + abs(v - 220) * 0.9 + abs(a - 128) * 0.7 + abs(b - 128) * 0.7,
        "Y": abs(h - 30) * 3.0 + abs(s - 180) * 0.7 + abs(v - 220) * 0.5,
        "O": abs(h - 15) * 3.2 + abs(s - 200) * 0.7 + abs(v - 180) * 0.6,
        "R": min(abs(h - 0), abs(h - 179)) * 3.5 + abs(s - 210) * 0.7 + abs(v - 170) * 0.6,
        "G": abs(h - 60) * 2.5 + abs(s - 180) * 0.7 + abs(v - 150) * 0.6,
        "B": abs(h - 110) * 2.5 + abs(s - 180) * 0.7 + abs(v - 150) * 0.6,
    }
    label = min(distances, key=distances.get)
    return label, max(0.05, 1.0 - min(distances[label] / 250.0, 0.95))


def order_points(points: np.ndarray) -> np.ndarray:
    pts = points.astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(diff)]
    ordered[3] = pts[np.argmax(diff)]
    return ordered


def detect_face_quad(frame: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 160)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_quad = None
    best_area = 0.0
    frame_area = frame.shape[0] * frame.shape[1]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < frame_area * 0.02:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        pts = order_points(approx.reshape(4, 2))
        widths = [np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[3])]
        heights = [np.linalg.norm(pts[3] - pts[0]), np.linalg.norm(pts[2] - pts[1])]
        width = max(widths)
        height = max(heights)
        ratio = max(width, height) / max(min(width, height), 1.0)
        if ratio > 1.45:
            continue
        if area > best_area:
            best_area = area
            best_quad = pts

    return best_quad


def warp_face(frame: np.ndarray, quad: np.ndarray, size: int = 300) -> tuple[np.ndarray, np.ndarray]:
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(frame, matrix, (size, size))
    inverse = cv2.getPerspectiveTransform(dst, quad)
    return warped, inverse


def build_warped_grid(size: int = 300) -> list[tuple[int, int, int, int]]:
    cell = size // 3
    rects = []
    for row in range(3):
        for col in range(3):
            rects.append((col * cell, row * cell, cell, cell))
    return rects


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
        color_code, confidence = classify_color(hsv_mean, lab_mean)
        stickers.append(StickerReading(bgr_mean.tolist(), hsv_mean.tolist(), lab_mean.tolist(), color_code, confidence))
    return stickers


def perspective_points(points: np.ndarray, inverse_matrix: np.ndarray) -> np.ndarray:
    transformed = cv2.perspectiveTransform(points.reshape(-1, 1, 2).astype(np.float32), inverse_matrix)
    return transformed.reshape(-1, 2)


def extract_detected_face(frame: np.ndarray) -> tuple[list[StickerReading], list[np.ndarray], bool]:
    quad = detect_face_quad(frame)
    if quad is None:
        rects = build_center_grid(frame.shape)
        stickers = extract_stickers_from_rects(frame, rects)
        polygons = []
        for x, y, w, h in rects:
            polygons.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int32))
        return stickers, polygons, False

    warped, inverse = warp_face(frame, quad)
    rects = build_warped_grid(warped.shape[0])
    stickers = extract_stickers_from_rects(warped, rects)
    polygons = []
    for x, y, w, h in rects:
        cell = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)
        polygons.append(perspective_points(cell, inverse).astype(np.int32))
    return stickers, polygons, True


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

    cv2.putText(frame, "Siatka kostki", (origin_x, origin_y - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (250, 250, 250), 1, cv2.LINE_AA)
    for face_id in FACE_ORDER:
        grid_x, grid_y = positions[face_id]
        start_x = origin_x + grid_x * (face_span + 18)
        start_y = origin_y + grid_y * (face_span + 18)
        labels = faces.get(face_id, [FACE_TO_COLOR[face_id]] * 9)
        preview = [FACE_TO_COLOR.get(label, "?") for label in labels]
        draw_face_preview(frame, start_x, start_y, preview, selected_idx if selected_face == face_id else None)
        cv2.putText(frame, face_id, (start_x + 22, start_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 1, cv2.LINE_AA)


def draw_scan_ui(frame: np.ndarray, polygons: list[np.ndarray], stickers: list[StickerReading], captures: dict[str, FaceCapture], detected: bool) -> np.ndarray:
    canvas = frame.copy()
    draw_polygon_overlay(canvas, polygons, stickers)
    if detected:
        quad = np.array([polygons[0][0], polygons[2][1], polygons[8][2], polygons[6][3]], dtype=np.int32)
        cv2.polylines(canvas, [quad], True, (0, 255, 255), 3, cv2.LINE_AA)

    live_faces = {COLOR_TO_FACE[color]: [COLOR_TO_FACE[s.color_code] for s in captures[color].stickers] for color in captures}
    draw_cube_net(canvas, live_faces)

    center_color = stickers[4].color_code
    mode_text = "AUTO DETECT" if detected else "FALLBACK GRID"
    lines = [
        f"Srodek: {center_color} / {COLOR_NAMES[center_color]} | tryb: {mode_text}",
        "SPACJA = zapisz sciane, R = reset, ENTER = review po 6 scianach, Q = wyjdz",
        "Nie musisz trzymac kostki w centrum. Program szuka calej sciany automatycznie.",
        f"Zapisane: {' '.join(color for color in COLOR_ORDER if color in captures) or 'brak'}",
    ]
    y = 30
    for line in lines:
        cv2.putText(canvas, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.putText(canvas, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)
        y += 28
    return canvas


def rotate_face_labels(labels: list[str], turns: int) -> list[str]:
    matrix = np.array(labels).reshape((3, 3))
    return np.rot90(matrix, -turns).reshape(9).tolist()


def build_face_results(captures: dict[str, FaceCapture], report: ScanReport) -> dict[str, list[str]]:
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
    validate_color_balance(results)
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


def validate_color_balance(results: dict[str, list[str]]) -> None:
    counts = {face: 0 for face in FACE_ORDER}
    for labels in results.values():
        for label in labels:
            counts[label] += 1
    invalid = {face: count for face, count in counts.items() if count != 9}
    if invalid:
        details = ", ".join(f"{face}={count}" for face, count in invalid.items())
        raise ValueError(f"Niepoprawny rozklad kolorow: {details}")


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


def evaluate_faces(faces: dict[str, list[str]], report: ScanReport) -> tuple[str | None, str | None, str | None]:
    try:
        sync_report_faces(report, faces)
        validate_color_balance(faces)
        cube_state = build_cube_state(faces)
        solution = kociemba.solve(cube_state)
        report.solver = {
            "cube_state": cube_state,
            "solution": solution,
            "move_count": len(solution.split()),
            "mapping_assumption": "U=W, R=R, F=G, D=Y, L=O, B=B",
        }
        return cube_state, solution, None
    except Exception as exc:
        return None, None, str(exc)


def build_review_state(captures: dict[str, FaceCapture], report: ScanReport) -> ReviewState:
    results = build_face_results(captures, report)
    oriented, cube_state, solution = orient_results(results, report)
    report.solver = {
        "cube_state": cube_state,
        "solution": solution,
        "move_count": len(solution.split()),
        "mapping_assumption": "U=W, R=R, F=G, D=Y, L=O, B=B",
    }
    return ReviewState(oriented, solution, cube_state, None)


def handle_review_key(state: ReviewState, key: int, report: ScanReport) -> bool:
    if key in (ord("q"), 27):
        return True
    if key == 81:
        state.selected_sticker_idx = state.selected_sticker_idx - 1 if state.selected_sticker_idx % 3 else state.selected_sticker_idx + 2
    if key == 83:
        state.selected_sticker_idx = state.selected_sticker_idx + 1 if state.selected_sticker_idx % 3 != 2 else state.selected_sticker_idx - 2
    if key == 82:
        state.selected_sticker_idx = (state.selected_sticker_idx - 3) % 9
    if key == 84:
        state.selected_sticker_idx = (state.selected_sticker_idx + 3) % 9
    if key == ord("["):
        state.selected_face_idx = (state.selected_face_idx - 1) % len(FACE_ORDER)
    if key == ord("]"):
        state.selected_face_idx = (state.selected_face_idx + 1) % len(FACE_ORDER)

    if key in KEY_TO_COLOR and state.selected_sticker_idx != 4:
        face_id = FACE_ORDER[state.selected_face_idx]
        state.faces[face_id][state.selected_sticker_idx] = COLOR_TO_FACE[KEY_TO_COLOR[key]]
        state.cube_state, state.solution, state.error_message = evaluate_faces(state.faces, report)
    return False


def draw_review_ui(base_frame: np.ndarray, state: ReviewState) -> np.ndarray:
    canvas = base_frame.copy()
    overlay = np.full((base_frame.shape[0], 430, 3), 22, dtype=np.uint8)
    canvas[:, :430] = overlay

    cv2.putText(canvas, "Review / reczna korekta", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 1, cv2.LINE_AA)
    info = [
        "[] zmieniaja sciane, strzalki poruszaja zaznaczenie",
        "W/R/G/Y/O/B ustawia kolor, srodek jest zablokowany",
        "ENTER zapisuje raport, Q konczy program",
    ]
    y = 65
    for line in info:
        cv2.putText(canvas, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1, cv2.LINE_AA)
        y += 22

    face_id = FACE_ORDER[state.selected_face_idx]
    cv2.putText(canvas, f"Wybrana sciana: {face_id}", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Pole: {state.selected_sticker_idx}", (20, 173), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 1, cv2.LINE_AA)

    draw_cube_net(canvas, state.faces, face_id, state.selected_sticker_idx)

    if state.solution:
        cv2.putText(canvas, "Rozwiazanie:", (20, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 1, cv2.LINE_AA)
        wrapped = state.solution.split()
        line = []
        row = 265
        for move in wrapped:
            if len(" ".join(line + [move])) > 30:
                cv2.putText(canvas, " ".join(line), (20, row), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 120), 1, cv2.LINE_AA)
                line = [move]
                row += 28
            else:
                line.append(move)
        if line:
            cv2.putText(canvas, " ".join(line), (20, row), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 120), 1, cv2.LINE_AA)
    if state.error_message:
        cv2.putText(canvas, "Blad stanu kostki:", (20, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 80, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, state.error_message[:52], (20, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 80, 255), 1, cv2.LINE_AA)
    return canvas


def capture_faces(camera_index: int, report: ScanReport) -> tuple[dict[str, FaceCapture], np.ndarray]:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Nie udalo sie otworzyc kamery.")

    captures: dict[str, FaceCapture] = {}
    last_frame = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Nie udalo sie odczytac klatki z kamery.")
            last_frame = frame.copy()
            stickers, polygons, detected = extract_detected_face(frame)
            scan_view = draw_scan_ui(frame, polygons, stickers, captures, detected)
            cv2.imshow(WINDOW_NAME, scan_view)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                raise KeyboardInterrupt
            if key == ord("r"):
                captures.clear()
                report.notes.append("Reset skanu wykonany przez uzytkownika.")
                continue
            if key == 32:
                center_color = stickers[4].color_code
                capture = FaceCapture(
                    center_color=center_color,
                    stickers=stickers,
                    captured_at=time.time(),
                    brightness_mean=float(np.mean([s.hsv[2] for s in stickers])),
                    saturation_mean=float(np.mean([s.hsv[1] for s in stickers])),
                )
                captures[center_color] = capture
                report.captures.append(
                    {
                        "center_color": center_color,
                        "captured_at": capture.captured_at,
                        "brightness_mean": round(capture.brightness_mean, 2),
                        "saturation_mean": round(capture.saturation_mean, 2),
                        "mean_confidence": round(float(np.mean([s.confidence for s in stickers])), 3),
                        "detected_by_contour": detected,
                    }
                )
            if key in (13, 10) and len(captures) == 6:
                return captures, last_frame
    finally:
        cap.release()


def run_app() -> None:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1400, 900)
    report = ScanReport()
    camera_index = choose_camera_index_ui()
    report.notes.append(f"Wybrana kamera: {camera_index}")

    captures, last_frame = capture_faces(camera_index, report)
    review = build_review_state(captures, report)

    while True:
        review_view = draw_review_ui(last_frame, review)
        cv2.imshow(WINDOW_NAME, review_view)
        key = cv2.waitKey(0) & 0xFF
        if key in (13, 10):
            review.cube_state, review.solution, review.error_message = evaluate_faces(review.faces, report)
            report.save(REPORT_PATH)
            continue
        if handle_review_key(review, key, report):
            break

    report.save(REPORT_PATH)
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
