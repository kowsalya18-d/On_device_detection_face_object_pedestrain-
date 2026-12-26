# ESP32-S3 On-Device Face, Object, and Pedestrian Detection

This project runs face detection, COCO object detection (YOLO11n), or
pedestrian detection directly on an ESP32-S3 with PSRAM and a camera. It has no
LCD dependency. A one-entry FreeRTOS queue carries camera frames to the
inference task. Results are printed to UART and exposed as JSON over HTTP; the
web dashboard also shows a low-rate camera preview with detection overlays.

The three models are selected one at a time to keep their working memory from
competing on the ESP32-S3. The web page has buttons for switching between
`face`, `yolo`, and `pedestrian` modes.

## Hardware and software

- ESP32-S3-WROOM N16R8 (16 MiB flash, 8 MiB octal PSRAM).
- GC2145 camera connected with the pin map in `src/main.cpp`.
- ESP-IDF 5.5 through PlatformIO (`framework = espidf`).
- ESP-DL model components: `human_face_detect`, `coco_detect`, and
  `pedestrian_detect`.
- Camera capture is QVGA (320 x 240), RGB565. The models resize and
  preprocess frames to their own input sizes.

No display, LCD, cloud service, external inference host, or face-recognition
database is used. Face mode detects face boxes; it does not identify people.

## Configure and build

1. Install the PlatformIO IDE extension and open this `pedestrian` folder as
   the PlatformIO project.
2. Set Wi-Fi using **PlatformIO: Run Menuconfig**. Configure
   **On-device detection camera > Wi-Fi SSID** and **Wi-Fi password**. These
   credentials are local and should not be committed. Memory/model settings are
   already in the checked-in defaults; do not enable a different PSRAM mode in
   menuconfig for the N16R8.
3. Build and flash from the PlatformIO terminal:

   ```powershell
   pio run -e esp32-s3-wroom-n16r8
   pio run -e esp32-s3-wroom-n16r8 -t upload
   pio device monitor -b 115200
   ```

The project pins PlatformIO Espressif32 6.12.0 (ESP-IDF 5.5), enables octal
PSRAM, selects the 320 x 320 YOLO11n model to reduce its workload, and provides
a 12 MiB single-app partition for the embedded models. The build downloads
Espressif's managed components and model components on first configure.

After Wi-Fi connects, the serial monitor prints the device IP. Open
`http://<device-ip>/` on the same network. The page shows a low-rate JPEG
preview with the current detections overlaid; use the buttons to switch models.
The JSON endpoint is `http://<device-ip>/api/results` and the latest preview
image is at `http://<device-ip>/snapshot.jpg`. Change the model with
`/api/mode?name=face`, `/api/mode?name=yolo`, or
`/api/mode?name=pedestrian`.

The camera pin map is specific to the GC2145 wiring used by the companion
ESP32-S3 N16R8 project. If your board is wired differently, update the camera
pins in `camera_init()` before flashing.

## Output format

Each detection is written to the serial port as one comma-separated line:

```text
timestamp_ms,class,confidence,x,y,w,h
```

Illustrative row (format example, not a measured detection):

```text
123456,person,0.9132,82,24,76,191
```

`timestamp_ms` is the ESP32 monotonic time since boot. Coordinates are pixels
in the captured QVGA frame. YOLO class names use COCO labels with spaces
replaced by underscores.

The HTTP JSON includes the same detection fields, selected model, inference
latency and rate, camera capture rate, and free heap/PSRAM. Example response
(illustrative values). The dashboard refreshes its JPEG preview about once per
second and overlays the latest detection boxes, class names, and confidence
scores. This is a low-rate snapshot preview rather than continuous video:

```json
{
  "mode": "yolo",
  "detections": [
    {
      "timestamp_ms": 123456,
      "class": "person",
      "confidence": 0.9132,
      "x": 82,
      "y": 24,
      "w": 76,
      "h": 191
    }
  ],
  "inference_ms": 1020.4,
  "inference_fps": 0.98,
  "capture_fps": 4.0,
  "free_heap": 100000,
  "free_psram": 2000000
}
```

## Model comparison

The user-board measurements from the shared dashboard screenshots are recorded
in [MODEL_PERFORMANCE.md](MODEL_PERFORMANCE.md).

The figures below are Espressif's published ESP32-S3 model benchmarks, not
measurements from this specific camera or scene. FPS is the reciprocal of the
sum of the published preprocess, model, and postprocess times. Camera
conversion, Wi-Fi, task scheduling, and thermal conditions can reduce actual
throughput. The firmware reports its own inference time/FPS and free memory at
runtime; record those values for the target board before making a comparison.

| Model / mode | Model input | Published ESP32-S3 inference | Derived model-only FPS | Memory reference | Own-scene accuracy |
|---|---:|---:|---:|---|---|
| ESPDet-Pico face | 224 x 224 x 3 | 137.4 ms | 7.28 | Not specified in model table | Not measured |
| YOLO11n COCO objects | 320 x 320 x 3 | 991.8 ms | 1.01 | ESP-DL lists 8 MiB PSRAM / 8 MiB flash for the S3 model configuration | Not measured |
| ESP-DL Pico pedestrian | 224 x 224 x 3 | 125.0 ms | 8.00 | Not specified in model table | Not measured |

ESP-DL also supports a 640 x 640 YOLO11n COCO model on ESP32-S3, but this
project uses the 320 variant because of its substantially lower latency.
Published model metrics are not a substitute for an accuracy test with the
actual camera, lighting, and target distances. To measure your scenes, count
correct detections, missed targets, and false detections for each mode and
record the runtime measurements shown by `/api/results`.

## Frame and result lifetime

The camera has two PSRAM frame buffers and the inference queue has capacity
one. The capture task transfers ownership of a camera frame to that queue. If
the queue is full, it replaces the waiting stale frame with the newest capture
and immediately returns the displaced camera buffer. The inference task
converts and processes its queued frame, copies at most ten results into a
small fixed-size snapshot, and encodes a JPEG preview at most once per second.
After inference and JPEG encoding, it frees the temporary RGB888 image and
returns the camera frame buffer before publishing results or serving HTTP.
The JPEG is an independent latest-image buffer; it does not retain the camera
frame. If a browser is still receiving the previous JPEG, the inference task
skips replacing the preview rather than waiting on the network. Thus browser
requests never hold a camera frame, and slow preview downloads do not block
inference. The camera converter allocates up to 128 KiB for the current JPEG
and temporarily another such buffer while replacing it; PSRAM is used when
internal heap cannot satisfy the allocation.

## Step-by-step model test

1. Connect the GC2145 to the pins configured in `camera_init()` and connect the
   board over USB.
2. In the PlatformIO terminal, configure Wi-Fi once with
   `pio run -e esp32-s3-wroom-n16r8 -t menuconfig`. Enter the SSID and password
   under **On-device detection camera**. The project already enables N16R8
   octal PSRAM and 16 MiB flash.
3. Build and flash:

   ```powershell
   pio run -e esp32-s3-wroom-n16r8
   pio run -e esp32-s3-wroom-n16r8 -t upload
   pio device monitor -b 115200
   ```

4. Wait for the serial log to print the board IP address. Open
   `http://<device-ip>/` on a phone or computer on the same Wi-Fi network. The
   page refreshes its JPEG camera snapshot about once per second and draws the
   latest detection boxes over it; it does not stream continuous video.
5. Test face mode first: click **Face** or visit
   `http://<device-ip>/api/mode?name=face`. Put a face in view and check that
   `/api/results` reports `"mode":"face"` and face boxes. UART prints detection
   rows or a `none` row for an inference with no detections.
6. Test YOLO: click **YOLO objects** or visit
   `http://<device-ip>/api/mode?name=yolo`. Present a COCO object, such as a
   person, chair, bottle, or cup. Confirm the label, confidence, and box in
   the page/JSON and serial monitor. YOLO11n 320 is the slowest model; give it
   time to process each frame.
7. Test pedestrian mode: click **Pedestrians** or visit
   `http://<device-ip>/api/mode?name=pedestrian`. Show a person at a clear,
   reasonable distance and confirm `"class":"person"` when detected.
8. For each mode, note `inference_ms`, `inference_fps`, `capture_fps`,
   `free_heap`, and `free_psram` from `/api/results`. Repeat each test in the
   same lighting and distance. Count correct detections, missed targets, and
   false detections for your own scene; do not treat published model results
   as measured results from your camera.

The pedestrian detector follows ESP-DL's `PedestrianDetect` model interface
and live-image `run(img)` call, replacing the official example's one-shot
image input with queued GC2145 frames:
[official ESP-DL pedestrian detection example](https://github.com/espressif/esp-dl/tree/master/examples/pedestrian_detect).
The object and face modes use the corresponding ESP-DL `COCODetect` YOLO11n
and `HumanFaceDetect` components.

## Validation and demo

Build validation and runtime claims must be filled in after building and
testing with the actual board. No camera, Wi-Fi network, or physical board is
available to this source-only workspace, so live detections, measured memory,
accuracy, and a demo recording have not been fabricated.

For the requested one-minute demo, record: (1) the camera board booting and
joining Wi-Fi, (2) serial output in face mode, (3) switching to YOLO and
showing object boxes in `/api/results`, (4) switching to pedestrian mode, and
(5) the HTTP JSON and runtime measurements. Use a scene with consent and avoid
including identifiable bystanders.

## Notes

- The HTTP server is plain HTTP and has no authentication. Use a trusted local
  Wi-Fi network; do not expose the device publicly.
- Frames and inference run locally. The firmware does not upload images.
- If Wi-Fi is not configured, inference still runs and detection rows remain
  available over serial; the HTTP result stream requires Wi-Fi.
