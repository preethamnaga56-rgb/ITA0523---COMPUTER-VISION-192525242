
import cv2

img = cv2.imread("input.jpg")

if img is None:
    print("Error: Image not found")
else:
    r90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    r180 = cv2.rotate(img, cv2.ROTATE_180)
    r270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    cv2.imshow("Original Image", img)
    cv2.imshow("Rotated 90 Degrees", r90)
    cv2.imshow("Rotated 180 Degrees", r180)
    cv2.imshow("Rotated 270 Degrees", r270)

    cv2.imwrite("rotated90.jpg", r90)
    cv2.imwrite("rotated180.jpg", r180)
    cv2.imwrite("rotated270.jpg", r270)

    print("90, 180 and 270 degree rotations completed.")
    print("Output images saved successfully.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
