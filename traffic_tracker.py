import argparse
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


# COCO vehicle class IDs used by Ultralytics YOLO
VEHICLE_CLASS_IDS = {0, 1, 2, 3, 5, 6, 7}  # person, bicycle, car, motorcycle, bus, train, truck
VEHICLE_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorbike",
    5: "bus",
    6: "train",
    7: "truck",
}


@dataclass
class Detection:
    box: Tuple[int, int, int, int]
    label: str
    confidence: float


@dataclass
class Track:
    track_id: int
    box: Tuple[int, int, int, int]
    lifetime: int = 0

    def update(self, box: Tuple[int, int, int, int]) -> None:
        self.box = box
        self.lifetime = 0


def resolve_source_kind(source: str) -> str:
    if re.fullmatch(r"\d+", source):
        return "webcam"

    if source.startswith(("http://", "https://")):
        return "url"

    return "file"


class TrafficTracker:
    def __init__(self, source: str, confidence: float = 0.4, model_name: str = "yolo11n.pt"):
        self.source = source
        self.source_kind = resolve_source_kind(source)
        self.confidence = confidence
        self.cap = None
        self.frame_count = 0
        self.tracks: List[Track] = []
        self.next_track_id = 1

        print(f"Loading YOLO model: {model_name} ...")
        self.model = YOLO(model_name)
        print("YOLO model loaded.")

    def _prepare_source(self) -> str:
        if self.source_kind == "url":
            temp_dir = tempfile.mkdtemp(prefix="traffic-", dir=os.getcwd())
            output_path = os.path.join(temp_dir, "traffic_video.mp4")
            subprocess.run([
                sys.executable,
                "-m",
                "yt_dlp",
                "-o",
                output_path,
                "--format",
                "best[ext=mp4]/best",
                self.source,
            ], check=False)
            for _ in range(20):
                if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
                    break
                import time
                time.sleep(0.5)
            return output_path
        return self.source

    def _open_capture(self) -> None:
        source_path = self._prepare_source() if self.source_kind == "url" else self.source
        if self.source_kind == "webcam":
            camera_indices = [int(source_path)] if source_path.isdigit() else [0, 1, 2]
            self.cap = None
            for index in camera_indices:
                for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
                    cap = cv2.VideoCapture(index, backend)
                    if cap.isOpened():
                        self.cap = cap
                        break
                if self.cap is not None:
                    break
            if self.cap is None:
                raise RuntimeError(f"Unable to open webcam source: {self.source}")
        else:
            self.cap = cv2.VideoCapture(source_path)
            if not self.cap.isOpened():
                raise RuntimeError(f"Unable to open source: {self.source}")

    def _detect_objects(self, frame):
        """Run YOLOv11 inference on a frame and return detections."""
        detections: List[Detection] = []

        # Run YOLO inference (handles internal resizing via imgsz=640)
        results = self.model(frame, verbose=False, imgsz=640)[0]

        if results.boxes is not None and len(results.boxes) > 0:
            height, width = frame.shape[:2]
            for box_data in results.boxes:
                conf = float(box_data.conf[0])
                if conf < self.confidence:
                    continue

                cls_id = int(box_data.cls[0])
                if cls_id not in VEHICLE_CLASS_IDS:
                    continue

                # xyxy format: [x1, y1, x2, y2] in original frame coordinates
                x1, y1, x2, y2 = map(int, box_data.xyxy[0].tolist())
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(width, x2)
                y2 = min(height, y2)

                label = VEHICLE_NAMES.get(cls_id, f"class_{cls_id}")
                detections.append(Detection((x1, y1, x2, y2), label, conf))

        return detections

    def _centroid_distance(self, box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
        x1a, y1a, x2a, y2a = box_a
        x1b, y1b, x2b, y2b = box_b
        center_a = ((x1a + x2a) / 2.0, (y1a + y2a) / 2.0)
        center_b = ((x1b + x2b) / 2.0, (y1b + y2b) / 2.0)
        return float(np.linalg.norm(np.array(center_a) - np.array(center_b)))

    def run(self) -> None:
        try:
            self._open_capture()
        except Exception as exc:
            print(f"Camera unavailable: {exc}")
            print("Starting demo mode with a synthetic traffic scene.")
            self.cap = None

        fullscreen = False
        frame_index = 0
        window_name = "Traffic Tracker"

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while True:
            if self.cap is not None:
                success, frame = self.cap.read()
                if not success:
                    break
                self.frame_count += 1
                if frame is None:
                    continue
            else:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame, "Demo Mode - Camera unavailable", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.rectangle(frame, (80, 180), (220, 320), (0, 255, 255), 2)
                cv2.rectangle(frame, (320, 180), (460, 320), (0, 255, 255), 2)
                cv2.rectangle(frame, (540, 180), (620, 320), (0, 255, 255), 2)
                frame_index += 1
                if frame_index > 200:
                    frame_index = 0

            detections = self._detect_objects(frame)
            tracked_detections = []
            matched = [False] * len(detections)
            active_tracks: List[Track] = []

            for track in self.tracks:
                best_index = None
                best_distance = None
                for idx, detection in enumerate(detections):
                    if matched[idx]:
                        continue
                    distance = self._centroid_distance(track.box, detection.box)
                    if best_index is None or (best_distance is not None and distance < best_distance):
                        best_index = idx
                        best_distance = distance

                if best_index is not None and best_distance is not None and best_distance < 120:
                    matched[best_index] = True
                    track.update(detections[best_index].box)
                    active_tracks.append(track)
                    tracked_detections.append((track.track_id, detections[best_index]))
                else:
                    track.lifetime += 1
                    if track.lifetime < 8:
                        active_tracks.append(track)

            for idx, detection in enumerate(detections):
                if not matched[idx]:
                    new_track = Track(self.next_track_id, detection.box)
                    self.next_track_id += 1
                    active_tracks.append(new_track)
                    tracked_detections.append((new_track.track_id, detection))

            self.tracks = active_tracks

            for track_id, detection in tracked_detections:
                x1, y1, x2, y2 = detection.box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{detection.label} {detection.confidence:.2f} ID:{track_id}"
                cv2.putText(frame, label, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Show frame count and model info on the display
            info_text = f"YOLOv11 | Frame: {self.frame_count} | Tracks: {len(self.tracks)}"
            cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                if fullscreen:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                else:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Traffic object detection and tracking with YOLOv11")
    parser.add_argument("source", nargs="?", default="demo_video.mp4", help="Video source: webcam index, path to video file, or URL")
    parser.add_argument("--confidence", type=float, default=0.4, help="Detection confidence threshold")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLOv11 model name (n, s, m, l, x)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tracker = TrafficTracker(source=args.source, confidence=args.confidence, model_name=args.model)
    tracker.run()


if __name__ == "__main__":
    main()
