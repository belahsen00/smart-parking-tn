import re
import cv2
import easyocr
import numpy as np


class PlateReader:
    def __init__(self):
        self.reader = easyocr.Reader(["ar", "en"], gpu=False)

    def preprocess_roi(self, roi):
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        enlarged = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        denoised = cv2.bilateralFilter(enlarged, 9, 75, 75)
        return denoised

    def read_plate(self, roi):
        if roi is None or roi.size == 0:
            return {"raw_text": "", "clean_text": "", "confidence": 0.0}

        processed = self.preprocess_roi(roi)
        results = self.reader.readtext(processed)

        texts = []
        confidences = []
        for _, text, conf in results:
            part = text.strip()
            if part:
                texts.append(part)
                confidences.append(float(conf))

        raw_text = " ".join(texts)
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        clean_text = re.sub(r"[^0-9A-Za-z\u0600-\u06FF\s]", "", raw_text)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()

        return {
            "raw_text": raw_text,
            "clean_text": clean_text,
            "confidence": round(avg_conf, 3),
        }


if __name__ == "__main__":
    img = cv2.imread("data/test_images/car1.jpg")
    if img is None:
        print("Could not load data/test_images/car1.jpg")
    else:
        reader = PlateReader()
        res = reader.read_plate(img)
        print("OCR Result:", res)
        