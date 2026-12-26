# ESP32-S3 Detection Model Performance Report

**Test date:** 2026-12-25  
**Hardware:** ESP32-S3-WROOM N16R8, 8 MiB PSRAM, GC2145 camera  
**Firmware:** PlatformIO with ESP-IDF 5.5; QVGA (320 x 240) RGB565 camera input

The measurements below are taken from the live dashboard screenshots shared
during testing. They represent individual runtime snapshots, not averages.
Free heap and free PSRAM are the available memory reported at that moment;
they are not peak model memory use. Memory varies with model allocation,
camera buffers, JPEG preview, and other runtime activity.

## Measured comparison

| Model | Model input size | Inference time | Inference FPS | Capture FPS | Free internal heap | Free PSRAM |
|---|---:|---:|---:|---:|---:|---:|
| Face (ESPDet-Pico) | 224 x 224 x 3 | 218.2 ms | 4.25 | 3.74 | ~98,335 B | 6,836,680 B |
| YOLO11n COCO (320) | 320 x 320 x 3 | 2,556.7 ms | 0.38 | 0.38 | 123,511 B | 6,558,720 B |
| Pedestrian (Pico) | 224 x 224 x 3 | 211.1 ms | 4.38 | 3.96 | 120,807 B | Not visible in the screenshot |

The face screenshot's memory text was partially clipped; its visible heap value
is approximately 98,335 B. The pedestrian screenshot does not show the PSRAM
value. For a complete repeatable record, open `/api/results` after selecting
each mode and record `free_heap` and `free_psram` together with the other
fields. The API reports the latest snapshot as JSON.

## Detection observations

- **Face:** The dashboard showed two face detections with confidence scores
  0.67 and 0.71.
- **YOLO11n:** It detected a phone as `cell_phone` with confidence 0.44. In
  another test it classified a charger wire as `tennis_racket` with confidence
  0.56.
- **Pedestrian:** The supplied screenshot showed one person at confidence
  0.88. In a separate test, two people were detected and displayed as Person 1
  and Person 2.

These are the observations from the tested scenes. YOLO's default score
threshold remains unchanged at 0.25. Raising a confidence cutoff could remove
weak false detections, but may also discard correct low-confidence detections;
it would not necessarily fix a high-confidence class confusion.

## Interpretation and limitations

- YOLO11n is substantially slower on this board in the provided measurement:
  about 2.56 seconds per inference, versus about 0.21-0.22 seconds for the
  Face and Pedestrian modes.
- Inference FPS is the model result rate; capture FPS is the camera frame
  capture rate. YOLO's long inference time reduces the rate at which new
  detections are produced.
- Model input size is the ESP-DL model's preprocessed input, not the GC2145
  capture resolution. The camera captures at QVGA and the model preprocessing
  resizes/letterboxes it as needed.
- Free-memory values are instantaneous available capacities. They should not
  be interpreted as total or peak model memory consumption.
- YOLO is trained for COCO object classes. Ambiguous shapes, partial people,
  low detail, distance, and lighting can lead to incorrect classes or missed
  detections. The charger-wire example is a false classification.
- Face mode detects face boxes; it does not identify people. Pedestrian mode
  is person-focused and is not a general object detector.
- Results vary by scene. These readings document the observed tests and are
  not a controlled accuracy or precision/recall benchmark.

## How to reproduce and extend the measurements

1. Connect the ESP32-S3 and GC2145, flash the firmware, and open the dashboard
   on the same Wi-Fi network.
2. Select Face, YOLO objects, or Pedestrians and allow several inferences for
   the model to settle.
3. Open `http://<device-ip>/api/results` and record `mode`, `inference_ms`,
   `inference_fps`, `capture_fps`, `free_heap`, and `free_psram`.
4. Repeat in the same scene, lighting, and target distance for all three
   modes. Record whether each target was correctly detected, missed, or
   falsely classified.
5. To report a representative performance result, collect multiple readings
   per model and calculate the average and range. Keep the scene and run time
   with those measurements.
