#include <algorithm>
#include <cstdarg>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <list>

#include "coco_detect.hpp"
#include "esp_camera.h"
#include "esp_check.h"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "human_face_detect.hpp"
#include "img_converters.h"
#include "nvs_flash.h"
#include "pedestrian_detect.hpp"

namespace {

constexpr int kMaxDetections = 10;
constexpr int kCapturePeriodMs = 250;
constexpr int kMaxJsonBytes = 3072;
constexpr int64_t kPreviewPeriodUs = 1000000;
constexpr uint8_t kPreviewJpegQuality = 35;

const char *TAG = "on_device_ai";

enum class detector_mode_t : uint8_t {
    face = 0,
    yolo = 1,
    pedestrian = 2,
};

struct detection_t {
    char label[32];
    uint64_t timestamp_ms;
    float confidence;
    int x;
    int y;
    int w;
    int h;
};

struct result_snapshot_t {
    detection_t detections[kMaxDetections];
    int count;
    char mode[16];
    uint64_t timestamp_ms;
    float inference_ms;
    float fps;
};

QueueHandle_t s_ai_queue;
SemaphoreHandle_t s_state_mutex;
SemaphoreHandle_t s_preview_mutex;
httpd_handle_t s_http_server;
detector_mode_t s_requested_mode = detector_mode_t::face;
result_snapshot_t s_latest = {};
uint8_t *s_preview_jpeg;
size_t s_preview_jpeg_len;
float s_capture_fps;
uint64_t s_last_fps_us;

constexpr const char *kCocoLabels[] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic_light", "fire_hydrant", "stop_sign",
    "parking_meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports_ball", "kite", "baseball_bat", "baseball_glove", "skateboard",
    "surfboard", "tennis_racket", "bottle", "wine_glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot_dog", "pizza", "donut", "cake", "chair",
    "couch", "potted_plant", "bed", "dining_table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell_phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy_bear", "hair_drier", "toothbrush",
};

const char *mode_name(detector_mode_t mode)
{
    switch (mode) {
    case detector_mode_t::face:
        return "face";
    case detector_mode_t::yolo:
        return "yolo";
    case detector_mode_t::pedestrian:
        return "pedestrian";
    }
    return "face";
}

bool parse_mode(const char *text, detector_mode_t *mode)
{
    if (std::strcmp(text, "face") == 0) {
        *mode = detector_mode_t::face;
    } else if (std::strcmp(text, "yolo") == 0) {
        *mode = detector_mode_t::yolo;
    } else if (std::strcmp(text, "pedestrian") == 0) {
        *mode = detector_mode_t::pedestrian;
    } else {
        return false;
    }
    return true;
}

dl::detect::Detect *create_detector(detector_mode_t mode)
{
    switch (mode) {
    case detector_mode_t::face:
        return new HumanFaceDetect(
            HumanFaceDetect::ESPDET_PICO_224_224_FACE, true);
    case detector_mode_t::yolo:
        return new COCODetect(COCODetect::YOLO11N_320_S8_V1, true);
    case detector_mode_t::pedestrian:
        return new PedestrianDetect(PedestrianDetect::PICO_S8_V1, true);
    }
    return nullptr;
}

const char *coco_label(int category)
{
    if (category < 0 ||
        category >= static_cast<int>(sizeof(kCocoLabels) / sizeof(kCocoLabels[0]))) {
        return "unknown_object";
    }
    return kCocoLabels[category];
}

void save_detection(result_snapshot_t *snapshot,
                    const dl::detect::result_t &result,
                    detector_mode_t mode,
                    uint16_t image_width,
                    uint16_t image_height)
{
    if (snapshot->count >= kMaxDetections || result.box.size() < 4) {
        return;
    }

    int x1 = std::max(0, std::min(static_cast<int>(image_width), result.box[0]));
    int y1 = std::max(0, std::min(static_cast<int>(image_height), result.box[1]));
    int x2 = std::max(0, std::min(static_cast<int>(image_width), result.box[2]));
    int y2 = std::max(0, std::min(static_cast<int>(image_height), result.box[3]));
    if (x2 <= x1 || y2 <= y1) {
        return;
    }

    detection_t &detection = snapshot->detections[snapshot->count++];
    const char *label = mode == detector_mode_t::face
                            ? "face"
                            : (mode == detector_mode_t::pedestrian
                                   ? "person"
                                   : coco_label(result.category));
    std::snprintf(detection.label, sizeof(detection.label), "%s", label);
    detection.confidence = result.score;
    detection.x = x1;
    detection.y = y1;
    detection.w = x2 - x1;
    detection.h = y2 - y1;
}

bool append_json(char *buffer,
                 size_t capacity,
                 size_t *used,
                 const char *format,
                 ...)
{
    if (*used >= capacity) {
        return false;
    }
    va_list args;
    va_start(args, format);
    int written = std::vsnprintf(buffer + *used, capacity - *used, format, args);
    va_end(args);
    if (written < 0 || static_cast<size_t>(written) >= capacity - *used) {
        return false;
    }
    *used += static_cast<size_t>(written);
    return true;
}

esp_err_t wifi_init(void)
{
    ESP_RETURN_ON_ERROR(esp_netif_init(), TAG, "Network interface init failed");
    ESP_RETURN_ON_ERROR(esp_event_loop_create_default(), TAG,
                        "Default event loop init failed");
    if (CONFIG_WIFI_SSID[0] == '\0') {
        ESP_LOGE(TAG, "Configure Wi-Fi in menuconfig to enable HTTP results");
        return ESP_OK;
    }

    if (esp_netif_create_default_wifi_sta() == nullptr) {
        return ESP_FAIL;
    }

    wifi_init_config_t init_config = WIFI_INIT_CONFIG_DEFAULT();
    ESP_RETURN_ON_ERROR(esp_wifi_init(&init_config), TAG, "Wi-Fi init failed");
    ESP_RETURN_ON_ERROR(
        esp_event_handler_register(
            WIFI_EVENT, ESP_EVENT_ANY_ID,
            [](void *, esp_event_base_t, int32_t event_id, void *) {
                if (event_id == WIFI_EVENT_STA_START) {
                    esp_wifi_connect();
                } else if (event_id == WIFI_EVENT_STA_DISCONNECTED) {
                    ESP_LOGW(TAG, "Wi-Fi disconnected; retrying");
                    esp_wifi_connect();
                }
            },
            nullptr),
        TAG, "Wi-Fi event registration failed");
    ESP_RETURN_ON_ERROR(
        esp_event_handler_register(
            IP_EVENT, IP_EVENT_STA_GOT_IP,
            [](void *, esp_event_base_t, int32_t, void *event_data) {
                auto *event =
                    static_cast<ip_event_got_ip_t *>(event_data);
                ESP_LOGI(TAG, "HTTP results: http://" IPSTR "/api/results",
                         IP2STR(&event->ip_info.ip));
            },
            nullptr),
        TAG, "IP event registration failed");
    wifi_config_t config = {};
    strlcpy(reinterpret_cast<char *>(config.sta.ssid), CONFIG_WIFI_SSID,
            sizeof(config.sta.ssid));
    strlcpy(reinterpret_cast<char *>(config.sta.password), CONFIG_WIFI_PASSWORD,
            sizeof(config.sta.password));
    ESP_RETURN_ON_ERROR(esp_wifi_set_mode(WIFI_MODE_STA), TAG,
                        "Wi-Fi station mode failed");
    ESP_RETURN_ON_ERROR(esp_wifi_set_config(WIFI_IF_STA, &config), TAG,
                        "Wi-Fi configuration failed");
    return esp_wifi_start();
}

esp_err_t camera_init(void)
{
    camera_config_t config = {
        .pin_pwdn = -1,
        .pin_reset = -1,
        .pin_xclk = 15,
        .pin_sccb_sda = 4,
        .pin_sccb_scl = 5,
        .pin_d7 = 16,
        .pin_d6 = 17,
        .pin_d5 = 18,
        .pin_d4 = 12,
        .pin_d3 = 10,
        .pin_d2 = 8,
        .pin_d1 = 9,
        .pin_d0 = 11,
        .pin_vsync = 6,
        .pin_href = 7,
        .pin_pclk = 13,
        .xclk_freq_hz = 20000000,
        .ledc_timer = LEDC_TIMER_0,
        .ledc_channel = LEDC_CHANNEL_0,
        .pixel_format = PIXFORMAT_RGB565,
        .frame_size = FRAMESIZE_QVGA,
        .jpeg_quality = 12,
        .fb_count = 2,
        .fb_location = CAMERA_FB_IN_PSRAM,
        .grab_mode = CAMERA_GRAB_WHEN_EMPTY,
        .sccb_i2c_port = 0,
        .jpeg_buffer_size = 0,
    };
    return esp_camera_init(&config);
}

esp_err_t root_handler(httpd_req_t *request)
{
    static const char page[] =
        "<!doctype html><meta name='viewport' "
        "content='width=device-width,initial-scale=1'><title>ESP32-S3 AI</title>"
        "<style>body{font:16px sans-serif;background:#101820;color:#eef;"
        "max-width:760px;margin:2em auto;padding:0 1em}button{padding:.7em;"
        "margin:.3em}pre{white-space:pre-wrap;background:#202b35;padding:1em}"
        "#preview{position:relative;width:100%;max-width:640px;margin:1em 0}"
        "#camera{display:block;width:100%;height:auto;background:#000}"
        "#boxes{position:absolute;inset:0;width:100%;height:100%;"
        "pointer-events:none}"
        "</style><h2>On-device detection results</h2>"
        "<button onclick=\"setMode('face')\">Face</button>"
        "<button onclick=\"setMode('yolo')\">YOLO objects</button>"
        "<button onclick=\"setMode('pedestrian')\">Pedestrians</button>"
        "<h3>Camera preview (about 1 snapshot/sec)</h3><div id='preview'>"
        "<img id='camera' alt='Waiting for camera preview'>"
        "<canvas id='boxes'></canvas></div>"
        "<p id='info'>Waiting for results...</p><pre id='data'></pre>"
        "<script>let latest=null;const camera=document.querySelector('#camera');"
        "function draw(d){if(!camera.naturalWidth)return;"
        "const c=document.querySelector('#boxes');"
        "if(c.width!==camera.naturalWidth||c.height!==camera.naturalHeight){"
        "c.width=camera.naturalWidth;c.height=camera.naturalHeight}"
        "const x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);"
        "x.lineWidth=3;x.font='14px sans-serif';"
        "for(const q of d.detections){x.strokeStyle='#00ff88';"
        "x.strokeRect(q.x,q.y,q.w,q.h);x.fillStyle='#00ff88';"
        "x.fillText(q.class+' '+q.confidence.toFixed(2),q.x,"
        "Math.max(14,q.y-4))}}camera.onload=()=>{if(latest)draw(latest)};"
        "async function setMode(m){await fetch('/api/mode?name='+m)}"
        "async function refresh(){try{let r=await fetch('/api/results');"
        "if(!r.ok)throw Error('HTTP '+r.status);let d=await r.json();"
        "latest=d;draw(d);camera.src='/snapshot.jpg?t='+Date.now();"
        "document.querySelector('#info').textContent='Mode: '+d.mode+"
        "' | detections: '+d.detections.length+' | '+d.inference_ms.toFixed(1)+"
        "' ms | '+d.inference_fps.toFixed(2)+' inference FPS | capture '+"
        "d.capture_fps.toFixed(2)+' FPS | heap '+d.free_heap+' B | PSRAM '+"
        "d.free_psram+' B';document.querySelector('#data').textContent="
        "JSON.stringify(d,null,2)}catch(e){document.querySelector('#info')."
        "textContent='Status unavailable: '+e}setTimeout(refresh,1000)}refresh();"
        "</script>";
    httpd_resp_set_type(request, "text/html");
    httpd_resp_set_hdr(request, "Cache-Control", "no-store");
    return httpd_resp_send(request, page, HTTPD_RESP_USE_STRLEN);
}

esp_err_t preview_unavailable(httpd_req_t *request, const char *message)
{
    httpd_resp_set_status(request, "503 Service Unavailable");
    httpd_resp_set_type(request, "text/plain");
    return httpd_resp_send(request, message, HTTPD_RESP_USE_STRLEN);
}

esp_err_t preview_handler(httpd_req_t *request)
{
    if (xSemaphoreTake(s_preview_mutex, pdMS_TO_TICKS(1000)) != pdTRUE) {
        return preview_unavailable(request, "Camera preview is busy");
    }
    if (s_preview_jpeg == nullptr || s_preview_jpeg_len == 0) {
        xSemaphoreGive(s_preview_mutex);
        return preview_unavailable(request, "Camera preview is not ready");
    }

    httpd_resp_set_type(request, "image/jpeg");
    httpd_resp_set_hdr(request, "Cache-Control", "no-store");
    esp_err_t result = httpd_resp_send(
        request, reinterpret_cast<const char *>(s_preview_jpeg),
        s_preview_jpeg_len);
    xSemaphoreGive(s_preview_mutex);
    return result;
}

esp_err_t results_handler(httpd_req_t *request)
{
    result_snapshot_t snapshot;
    float capture_fps;
    xSemaphoreTake(s_state_mutex, portMAX_DELAY);
    snapshot = s_latest;
    capture_fps = s_capture_fps;
    xSemaphoreGive(s_state_mutex);

    static char body[kMaxJsonBytes];
    size_t used = 0;
    if (!append_json(body, sizeof(body), &used,
                     "{\"timestamp_ms\":%llu,\"mode\":\"%s\","
                     "\"detections\":[",
                     static_cast<unsigned long long>(snapshot.timestamp_ms),
                     snapshot.mode[0] ? snapshot.mode : "face")) {
        return httpd_resp_send_err(request, HTTPD_500_INTERNAL_SERVER_ERROR,
                                   "JSON buffer overflow");
    }
    for (int i = 0; i < snapshot.count; ++i) {
        const detection_t &d = snapshot.detections[i];
        unsigned confidence_10000 =
            static_cast<unsigned>(d.confidence * 10000.0f + 0.5f);
        if (!append_json(body, sizeof(body), &used,
                         "%s{\"timestamp_ms\":%llu,\"class\":\"%s\","
                         "\"confidence\":%u.%04u,"
                         "\"x\":%d,\"y\":%d,\"w\":%d,\"h\":%d}",
                         i ? "," : "",
                         static_cast<unsigned long long>(d.timestamp_ms),
                         d.label, confidence_10000 / 10000,
                         confidence_10000 % 10000, d.x, d.y, d.w, d.h)) {
            return httpd_resp_send_err(request,
                                       HTTPD_500_INTERNAL_SERVER_ERROR,
                                       "JSON buffer overflow");
        }
    }

    unsigned inference_ms_100 =
        static_cast<unsigned>(snapshot.inference_ms * 100.0f + 0.5f);
    unsigned inference_fps_100 =
        static_cast<unsigned>(snapshot.fps * 100.0f + 0.5f);
    unsigned capture_fps_100 =
        static_cast<unsigned>(capture_fps * 100.0f + 0.5f);
    if (!append_json(
            body, sizeof(body), &used,
            "],\"inference_ms\":%u.%02u,\"inference_fps\":%u.%02u,"
            "\"capture_fps\":%u.%02u,\"free_heap\":%u,\"free_psram\":%u}",
            inference_ms_100 / 100, inference_ms_100 % 100,
            inference_fps_100 / 100, inference_fps_100 % 100,
            capture_fps_100 / 100, capture_fps_100 % 100,
            static_cast<unsigned>(heap_caps_get_free_size(
                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)),
            static_cast<unsigned>(
                heap_caps_get_free_size(MALLOC_CAP_SPIRAM |
                                        MALLOC_CAP_8BIT)))) {
        return httpd_resp_send_err(request, HTTPD_500_INTERNAL_SERVER_ERROR,
                                   "JSON buffer overflow");
    }

    httpd_resp_set_type(request, "application/json");
    httpd_resp_set_hdr(request, "Cache-Control", "no-store");
    return httpd_resp_send(request, body, used);
}

esp_err_t mode_handler(httpd_req_t *request)
{
    char query[48];
    char value[20];
    detector_mode_t requested;
    if (httpd_req_get_url_query_str(request, query, sizeof(query)) != ESP_OK ||
        httpd_query_key_value(query, "name", value, sizeof(value)) != ESP_OK ||
        !parse_mode(value, &requested)) {
        return httpd_resp_send_err(request, HTTPD_400_BAD_REQUEST,
                                   "Use name=face, yolo, or pedestrian");
    }

    xSemaphoreTake(s_state_mutex, portMAX_DELAY);
    s_requested_mode = requested;
    xSemaphoreGive(s_state_mutex);
    httpd_resp_set_type(request, "application/json");
    char response[48];
    int length =
        std::snprintf(response, sizeof(response), "{\"requested\":\"%s\"}",
                      mode_name(requested));
    return httpd_resp_send(request, response, length);
}

esp_err_t web_server_start(void)
{
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.stack_size = 8192;
    ESP_RETURN_ON_ERROR(httpd_start(&s_http_server, &config), TAG,
                        "HTTP server start failed");

    const httpd_uri_t routes[] = {
        {.uri = "/", .method = HTTP_GET, .handler = root_handler,
         .user_ctx = nullptr},
        {.uri = "/snapshot.jpg", .method = HTTP_GET,
         .handler = preview_handler, .user_ctx = nullptr},
        {.uri = "/api/results", .method = HTTP_GET,
         .handler = results_handler, .user_ctx = nullptr},
        {.uri = "/api/mode", .method = HTTP_GET, .handler = mode_handler,
         .user_ctx = nullptr},
    };
    for (const httpd_uri_t &route : routes) {
        ESP_RETURN_ON_ERROR(httpd_register_uri_handler(s_http_server, &route),
                            TAG, "HTTP route registration failed");
    }
    return ESP_OK;
}

void capture_task(void *)
{
    int64_t window_start_us = esp_timer_get_time();
    unsigned frames_in_window = 0;

    while (true) {
        TickType_t start_tick = xTaskGetTickCount();
        camera_fb_t *frame = esp_camera_fb_get();
        if (frame == nullptr) {
            ESP_LOGW(TAG, "Camera capture failed");
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        camera_fb_t *queued_frame = frame;
        bool frame_queued =
            xQueueSend(s_ai_queue, &queued_frame, 0) == pdTRUE;
        if (!frame_queued) {
            camera_fb_t *stale_frame = nullptr;
            if (xQueueReceive(s_ai_queue, &stale_frame, 0) == pdTRUE) {
                esp_camera_fb_return(stale_frame);
                frame_queued =
                    xQueueSend(s_ai_queue, &queued_frame, 0) == pdTRUE;
            }
        }
        if (!frame_queued) {
            esp_camera_fb_return(frame);
        }

        ++frames_in_window;
        int64_t now_us = esp_timer_get_time();
        if (now_us - window_start_us >= 1000000) {
            xSemaphoreTake(s_state_mutex, portMAX_DELAY);
            s_capture_fps =
                frames_in_window * 1000000.0f / (now_us - window_start_us);
            xSemaphoreGive(s_state_mutex);
            frames_in_window = 0;
            window_start_us = now_us;
        }

        TickType_t elapsed = xTaskGetTickCount() - start_tick;
        const TickType_t period = pdMS_TO_TICKS(kCapturePeriodMs);
        if (elapsed < period) {
            vTaskDelay(period - elapsed);
        }
    }
}

void inference_task(void *)
{
    camera_fb_t *frame = nullptr;
    detector_mode_t active_mode = detector_mode_t::face;
    dl::detect::Detect *detector = create_detector(active_mode);
    result_snapshot_t snapshot = {};
    std::snprintf(snapshot.mode, sizeof(snapshot.mode), "%s",
                  mode_name(active_mode));
    int64_t last_preview_us = 0;
    puts("timestamp_ms,class,confidence,x,y,w,h");

    while (true) {
        if (xQueueReceive(s_ai_queue, &frame, portMAX_DELAY) != pdTRUE ||
            frame == nullptr) {
            continue;
        }

        detector_mode_t requested_mode;
        xSemaphoreTake(s_state_mutex, portMAX_DELAY);
        requested_mode = s_requested_mode;
        xSemaphoreGive(s_state_mutex);

        if (requested_mode != active_mode) {
            delete detector;
            detector = create_detector(requested_mode);
            active_mode = requested_mode;
            s_last_fps_us = 0;
            ESP_LOGI(TAG, "Switched detector mode to %s",
                     mode_name(active_mode));
        }

        snapshot = {};
        std::snprintf(snapshot.mode, sizeof(snapshot.mode), "%s",
                      mode_name(active_mode));
        const uint16_t width = static_cast<uint16_t>(frame->width);
        const uint16_t height = static_cast<uint16_t>(frame->height);
        const size_t rgb_size =
            static_cast<size_t>(width) * height * 3;
        uint8_t *rgb = static_cast<uint8_t *>(heap_caps_malloc(
            rgb_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        if (rgb == nullptr ||
            !fmt2rgb888(frame->buf, frame->len, frame->format, rgb)) {
            heap_caps_free(rgb);
            ESP_LOGW(TAG, "Could not allocate/convert queued camera frame");
            esp_camera_fb_return(frame);
            continue;
        }

        dl::image::img_t image = {
            .data = rgb,
            .width = width,
            .height = height,
            .pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB888,
        };
        const int64_t start_us = esp_timer_get_time();
        std::list<dl::detect::result_t> &results = detector->run(image);
        for (const dl::detect::result_t &result : results) {
            save_detection(&snapshot, result, active_mode, width, height);
        }
        const int64_t finish_us = esp_timer_get_time();
        snapshot.timestamp_ms = static_cast<uint64_t>(finish_us / 1000);
        snapshot.inference_ms = (finish_us - start_us) / 1000.0f;
        if (s_last_fps_us != 0 && finish_us > s_last_fps_us) {
            snapshot.fps = 1000000.0f / (finish_us - s_last_fps_us);
        }
        s_last_fps_us = finish_us;

        uint8_t *preview_jpeg = nullptr;
        size_t preview_jpeg_len = 0;
        if (finish_us - last_preview_us >= kPreviewPeriodUs) {
            last_preview_us = esp_timer_get_time();
            bool encoded = fmt2jpg(frame->buf, frame->len, width, height,
                                   frame->format, kPreviewJpegQuality,
                                   &preview_jpeg, &preview_jpeg_len);
            if (!encoded || preview_jpeg == nullptr ||
                preview_jpeg_len == 0) {
                ESP_LOGW(TAG, "Could not encode camera preview JPEG");
                std::free(preview_jpeg);
                preview_jpeg = nullptr;
            }
        }

        heap_caps_free(rgb);
        esp_camera_fb_return(frame);
        frame = nullptr;

        if (preview_jpeg != nullptr) {
            uint8_t *old_preview = nullptr;
            if (xSemaphoreTake(s_preview_mutex, pdMS_TO_TICKS(20)) == pdTRUE) {
                old_preview = s_preview_jpeg;
                s_preview_jpeg = preview_jpeg;
                s_preview_jpeg_len = preview_jpeg_len;
                xSemaphoreGive(s_preview_mutex);
            } else {
                std::free(preview_jpeg);
            }
            std::free(old_preview);
        }

        for (int i = 0; i < snapshot.count; ++i) {
            snapshot.detections[i].timestamp_ms =
                static_cast<uint64_t>(finish_us / 1000);
        }
        float capture_fps;
        xSemaphoreTake(s_state_mutex, portMAX_DELAY);
        capture_fps = s_capture_fps;
        xSemaphoreGive(s_state_mutex);
        ESP_LOGI(TAG,
                 "mode=%s detections=%d inference_ms=%.2f inference_fps=%.2f "
                 "capture_fps=%.2f free_heap=%u free_psram=%u",
                 snapshot.mode, snapshot.count, snapshot.inference_ms,
                 snapshot.fps, capture_fps,
                 static_cast<unsigned>(heap_caps_get_free_size(
                     MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)),
                 static_cast<unsigned>(heap_caps_get_free_size(
                     MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)));
        if (snapshot.count == 0) {
            std::printf("%llu,none,0.0000,0,0,0,0\n",
                        static_cast<unsigned long long>(snapshot.timestamp_ms));
        }
        for (int i = 0; i < snapshot.count; ++i) {
            const detection_t &d = snapshot.detections[i];
            std::printf("%llu,%s,%.4f,%d,%d,%d,%d\n",
                        static_cast<unsigned long long>(d.timestamp_ms),
                        d.label, d.confidence, d.x, d.y, d.w, d.h);
        }
        std::fflush(stdout);

        xSemaphoreTake(s_state_mutex, portMAX_DELAY);
        s_latest = snapshot;
        xSemaphoreGive(s_state_mutex);
    }
}

} // namespace

extern "C" void app_main(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES ||
        err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    s_ai_queue = xQueueCreate(1, sizeof(camera_fb_t *));
    s_state_mutex = xSemaphoreCreateMutex();
    s_preview_mutex = xSemaphoreCreateMutex();
    if (s_ai_queue == nullptr || s_state_mutex == nullptr ||
        s_preview_mutex == nullptr) {
        ESP_LOGE(TAG, "Could not create pipeline queue/mutex");
        return;
    }

    esp_err_t wifi_err = wifi_init();
    if (wifi_err != ESP_OK) {
        ESP_LOGE(TAG, "Wi-Fi unavailable (%s); continuing with serial output",
                 esp_err_to_name(wifi_err));
    }
    ESP_ERROR_CHECK(camera_init());
    ESP_ERROR_CHECK(web_server_start());

    if (xTaskCreatePinnedToCore(capture_task, "frame_capture", 6144, nullptr, 5,
                                nullptr, 1) != pdPASS ||
        xTaskCreatePinnedToCore(inference_task, "model_inference", 24576,
                                nullptr, 5, nullptr, 1) != pdPASS) {
        ESP_LOGE(TAG, "Could not start capture/inference tasks");
        return;
    }

    ESP_LOGI(TAG,
             "Camera-only pipeline ready; select face, yolo, or pedestrian at "
             "/api/mode");
    vTaskDelete(nullptr);
}
