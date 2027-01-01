
import cv2
import time

from hand_tracker import HandTracker


def main():

    tracker = HandTracker(max_hands=2)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        tracker.close()
        raise RuntimeError("Impossible d'ouvrir la webcam.")

    print("Tracking actif. Appuie sur Q pour quitter.")

    start_time = time.monotonic()

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                print("Impossible de lire l'image.")
                break

            frame = cv2.flip(frame, 1)

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            annotated_frame, landmarks = tracker.process(
                frame,
                timestamp_ms
            )

            cv2.putText(
                annotated_frame,
                f"Hands detected: {len(landmarks)}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "Sign Language - Hand Tracking",
                annotated_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
