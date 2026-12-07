from pathlib import Path
import cv2


def load_test_images(folder: str = "data/test_images") -> list[Path]:
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    folder_path = Path(folder)
    if not folder_path.exists():
        return []
    return [
        p for p in sorted(folder_path.iterdir())
        if p.is_file() and p.suffix.lower() in image_extensions
    ]


def find_plate_candidates(img) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(filtered, 30, 200)

    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

    img_h, img_w = gray.shape
    candidates = []

    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        x, y, w, h = cv2.boundingRect(approx)

        if h == 0:
            continue

        aspect_ratio = w / float(h)
        area_ratio = (w * h) / float(img_w * img_h)

        # Typical rectangular plate proportions and reasonable size inside image
        if 2.0 <= aspect_ratio <= 6.0 and 0.005 <= area_ratio <= 0.25:
            candidates.append((x, y, w, h))

    return candidates


def process_image(image_path: Path) -> None:
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Failed to read image: {image_path}")
        return

    print(f"Loaded {image_path.name} with size: {img.shape[1]}x{img_h if (img_h := img.shape[0]) else 0}")

    candidates = find_plate_candidates(img)
    print(f"Found {len(candidates)} plate candidate(s)")

    preview = img.copy()
    for idx, (x, y, w, h) in enumerate(candidates, start=1):
        cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 255, 0), 2)
        roi = img[y:y + h, x:x + w]
        if roi.size > 0:
            cv2.imshow(f"ROI #{idx}", roi)

    cv2.imshow("Detected Candidates", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    images = load_test_images()
    if not images:
        print("No images found in data/test_images. Add a test image to preview it.")
    else:
        for img_path in images:
            process_image(img_path)