Import("env")

import json
import os
import subprocess
import sys


def _selected_models(config, component_path, model_options):
    models = []
    for config_key, names in model_options:
        if config.get(config_key):
            models.extend(
                os.path.join(component_path, "models", "s3", name)
                for name in names
            )
    if not models:
        raise RuntimeError("No ESP-DL model selected in sdkconfig")
    return models


def _generate_model_sources(target, source, env):
    project_dir = os.path.abspath(env.subst("$PROJECT_DIR"))
    build_dir = os.path.abspath(env.subst("$BUILD_DIR"))
    config_path = os.path.join(build_dir, "config", "sdkconfig.json")
    with open(config_path, encoding="utf-8") as config_file:
        config = json.load(config_file)

    managed_components = os.path.join(project_dir, "managed_components")
    espdl_dir = os.path.join(managed_components, "espressif__esp-dl")
    embed_script = os.path.join(
        espdl_dir, "fbs_loader", "cmake", "data_file_embed_asm_aligned.cmake"
    )
    pack_script = os.path.join(espdl_dir, "fbs_loader", "pack_espdl_models.py")
    cmake = os.path.join(
        env.PioPlatform().get_package_dir("tool-cmake"),
        "bin",
        "cmake.exe",
    )
    model_dir = os.path.join(build_dir, "espdl_models")
    os.makedirs(model_dir, exist_ok=True)

    components = (
        (
            "HUMAN_FACE_DETECT_MODEL_IN_FLASH_RODATA",
            "espressif__human_face_detect",
            "human_face_detect",
            (
                (
                    "FLASH_HUMAN_FACE_DETECT_MSRMNP_S8_V1",
                    (
                        "human_face_detect_msr_s8_v1.espdl",
                        "human_face_detect_mnp_s8_v1.espdl",
                    ),
                ),
                (
                    "FLASH_ESPDET_PICO_224_224_FACE",
                    ("espdet_pico_224_224_face.espdl",),
                ),
                (
                    "FLASH_ESPDET_PICO_416_416_FACE",
                    ("espdet_pico_416_416_face.espdl",),
                ),
            ),
        ),
        (
            "COCO_DETECT_MODEL_IN_FLASH_RODATA",
            "espressif__coco_detect",
            "coco_detect",
            (
                (
                    "FLASH_COCO_DETECT_YOLO11N_S8_V1",
                    ("coco_detect_yolo11n_s8_v1.espdl",),
                ),
                (
                    "FLASH_COCO_DETECT_YOLO11N_320_S8_V1",
                    ("coco_detect_yolo11n_320_s8_v1.espdl",),
                ),
            ),
        ),
        (
            "PEDESTRIAN_DETECT_MODEL_IN_FLASH_RODATA",
            "espressif__pedestrian_detect",
            "pedestrian_detect",
            (
                (
                    "FLASH_PEDESTRIAN_DETECT_PICO_S8_V1",
                    ("pedestrian_detect_pico_s8_v1.espdl",),
                ),
            ),
        ),
    )

    for location_key, component_name, model_stem, model_options in components:
        if not config.get(location_key):
            continue
        component_path = os.path.join(managed_components, component_name)
        models = _selected_models(config, component_path, model_options)
        packed_model = os.path.join(model_dir, model_stem + ".espdl")
        assembly_source = os.path.join(build_dir, model_stem + ".espdl.S")
        subprocess.check_call(
            [
                sys.executable,
                pack_script,
                "--model_path",
                *models,
                "--out_file",
                packed_model,
            ],
            cwd=project_dir,
        )
        subprocess.check_call(
            [
                cmake,
                "-D",
                "DATA_FILE=" + packed_model,
                "-D",
                "SOURCE_FILE=" + assembly_source,
                "-D",
                "FILE_TYPE=BINARY",
                "-P",
                embed_script,
            ],
            cwd=project_dir,
        )


build_dir = os.path.abspath(env.subst("$BUILD_DIR"))
config_path = os.path.join(build_dir, "config", "sdkconfig.json")
if os.path.isfile(config_path):
    with open(config_path, encoding="utf-8") as config_file:
        sdkconfig = json.load(config_file)
    model_sources = [
        os.path.join(build_dir, model_stem + ".espdl.S")
        for config_key, model_stem in (
            ("HUMAN_FACE_DETECT_MODEL_IN_FLASH_RODATA", "human_face_detect"),
            ("COCO_DETECT_MODEL_IN_FLASH_RODATA", "coco_detect"),
            ("PEDESTRIAN_DETECT_MODEL_IN_FLASH_RODATA", "pedestrian_detect"),
        )
        if sdkconfig.get(config_key)
    ]
    if model_sources:
        env.Command(model_sources, [], _generate_model_sources)
