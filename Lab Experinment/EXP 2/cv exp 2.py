
import cv2

img = cv2.imread("input.jpg")

if img is None:
    print("Error: Image not found")
else:
    h, w = img.shape[:2]

    # Select a rectangular region
    x1, y1 = w // 4, h // 4
    x2, y2 = w // 2, h // 2

    roi = img[y1:y2, x1:x2].copy()

    # Paste the ROI at another location
    ph, pw = roi.shape[:2]
    dx, dy = w - pw, h - ph

    img[dy:h, dx:w] = roi

    cv2.imshow("ROI Copied and Pasted", img)
    cv2.imwrite("roi_pasted.jpg", img)

    print("ROI copied and pasted successfully.")
    print("Output saved as roi_pasted.jpg")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
