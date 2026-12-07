# smart-parking-tn

A modular Tunisian license plate recognition pipeline built with *OpenCV* and *EasyOCR* for smart parking workflows. It detects candidate license plate regions, extracts text using OCR with Tunisian plate logic (تونس / tuns), and supports running on both test images and live camera feeds.

## Project Structure

```text
smart-parking-tn/
├── data/
│   └── test_images/       # Test images (e.g., car1.jpg)
├── src/
│   ├── _init_.py
│   ├── detector.py        # Plate candidate detection and test image loading
│   ├── ocr_plate.py       # OCR reader and Tunisian license plate formatting/logic
│   ├── parking_log.py     # Parking event logging utilities
│   └── main.py            # Entry point for image batch & live camera execution
├── requirements.txt
└── README.md
