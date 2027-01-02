
import cv2
import numpy as np
import time
import argparse
from pathlib import Path

from src.tracking.hand_tracker import HandTracker


SEQUENCE_LENGTH = 30
CLASSES = ["A", "B", "C", "D", "E"]
DEFAULT_SAMPLES_PER_CLASS = 30


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--label",
        type=str,
        required=True,
        choices=CLASSES
    )

    args = parser.parse_args()
    label = args.label

    root = Path(__file__).resolve().parents[2]
    save_dir = root / "data" / "landmarks" / label
    save_dir.mkdir(parents=True, exist_ok=True)

    tracker = HandTracker(max_hands=1)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        tracker.close()
        raise RuntimeError("Webcam inaccessible")

    existing = len(list(save_dir.glob("*.npy")))
    sample_number = existing + 1

    recording = False
    sequence = []

    start_time = time.monotonic()

    print(f"Classe : {label}")
    print("SPACE : commencer un exemple")
    print("Q : quitter")

    try:

        while sample_number <= samples_per_class:

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.flip(frame, 1)

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            annotated_frame, landmarks = tracker.process(
                frame,
                timestamp_ms
            )

            if recording and landmarks:

                # Une seule main : 21 landmarks x 3 coordonnées
                sequence.append(landmarks[0])

                if len(sequence) == SEQUENCE_LENGTH:

                    data = np.array(
                        sequence,
                        dtype=np.float32
                    )

                    filename = (
                        save_dir / f"{label}_{sample_number:03d}.npy"
                    )

                    np.save(filename, data)

                    print(f"Enregistré : {filename.name}")

                    sample_number += 1
                    sequence = []
                    recording = False

            status = (
                f"Class: {label} | "
                f"Sample: {sample_number}/{samples_per_class}"
            )

            cv2.putText(
                annotated_frame,
                status,
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            if recording:

                cv2.putText(
                    annotated_frame,
                    f"Recording: {len(sequence)}/{SEQUENCE_LENGTH}",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            else:

                cv2.putText(
                    annotated_frame,
                    "Press SPACE to record",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

            cv2.imshow("Dataset Collection", annotated_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == 32 and not recording:
                sequence = []
                recording = True
                print("Enregistrement en cours...")

    finally:

        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    print(f"Collecte terminée pour {label}.")


if __name__ == "__main__":
    main()
