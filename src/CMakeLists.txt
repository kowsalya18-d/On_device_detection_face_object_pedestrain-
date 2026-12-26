idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "."
    REQUIRES
        espressif__esp32-camera
        esp_event
        esp_http_server
        esp_netif
        esp_timer
        esp_wifi
        freertos
        espressif__human_face_detect
        nvs_flash
        espressif__pedestrian_detect
        espressif__coco_detect
)
