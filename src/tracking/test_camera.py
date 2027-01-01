
import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la webcam.")
    exit()

print("Webcam active. Appuie sur Q pour quitter.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Impossible de lire l'image.")
        break

    cv2.imshow("Test Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
