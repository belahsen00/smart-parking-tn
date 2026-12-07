import cv2
from src.detector import find_plate_candidates, load_test_images
from src.ocr_plate import PlateReader


def main() -> None:
    images = load_test_images()
    if not images:
        print("No images found in data/test_images.")
        return

    reader = PlateReader()

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Failed to read: {img_path}")
            continue

        candidates = find_plate_candidates(img)
        print(f"\n=== Image: {img_path.name} (Candidates: {len(candidates)}) ===")

        for idx, (x, y, w, h) in enumerate(candidates, start=1):
            roi = img[y:y + h, x:x + w]
            result = reader.read_plate(roi)
            print(f"Candidate #{idx} -> {result}")


if __name__ == "__main__":
    main()