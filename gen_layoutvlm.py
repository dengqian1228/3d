from layoutvlm.LayoutVLM import LayoutVLM
import multiprocessing
from tqdm import tqdm
import json
import os
import sys
from utils import *
import math
import random
from concurrent.futures import ThreadPoolExecutor
import shutil

roomtype = "livingroom"
NUM_GEN = 100
NUM_PROCESS = 10


def trans(scene_graph, room_length, room_width, idx):
    """Transform scene graph to final JSON format."""
    default_data = {
        "origin": "default",
        "id": "default",
        "bbox": {
            "min": [0, 0, 0],
            "max": [room_length, WALL_H, room_width],
        },
        "up": [0, 1, 0],
        "front": [0, 0, 1],
        "rooms": [
            {
                "roomId": 0,
                "roomShape": [
                    [0, 0],
                    [room_length, 0],
                    [room_length, room_width],
                    [0, room_width],
                ],
                "roomNorm": [[0, 1], [-1, 0], [0, -1], [1, 0]],
                "objList": [],
                "blockList": [],
                "modelId": "noUse",
                "bbox": {"min": [], "max": []},
                "roomShapeBBox": {"min": [], "max": []},
            }
        ],
    }

    default_list = ["south_wall", "north_wall", "east_wall", "west_wall", "middle of the room", "ceiling", "dimensions"]

    for obj in scene_graph:
        if "position" not in obj:
            continue
        if obj["new_object_id"] in default_list:
            continue

        new_obj = {}

        size_in_meters = obj["size_in_meters"]
        length, height, width = size_in_meters["length"], size_in_meters["height"], size_in_meters["width"]
        name = obj["new_object_id"].lower().split('_')[0] + "_" + obj["new_object_id"].lower().split('_')[1] if len(obj["new_object_id"].split('_')) > 1 else obj["new_object_id"].lower()
        
        # Clean name for model matching
        clean_name = obj["category"].lower() if "category" in obj else name
        modelid = match_model(clean_name, [length, height, width])
        if modelid is None:
            print(f"Model ID not found for {clean_name}, skipping...")
            continue

        new_obj["name"] = clean_name
        new_obj["modelId"] = modelid

        rot = obj["rotation"]["z_angle"] * (math.pi / 180)
        new_obj["orient"] = rot
        new_obj["rotate"] = [0, rot, 0]
        new_obj["roomId"] = 0
        new_obj["format"] = "glb"
        new_obj["isSceneObj"] = True
        new_obj["inDatabase"] = True
        new_obj["ready"] = True
        new_obj["startState"] = obj["new_object_id"] + "_" + str(idx)

        # Calculate bounding box
        obj_info = front_obj_info[modelid]
        bbox = obj_info["bbox"]
        bbox_length = bbox[1][0] - bbox[0][0]
        bbox_height = bbox[1][1] - bbox[0][1]
        bbox_width = bbox[1][2] - bbox[0][2]

        # Calculate scale
        scale_length = length / bbox_length
        scale_height = height / bbox_height
        scale_width = width / bbox_width

        new_obj["scale"] = [scale_length, scale_height, scale_width]

        bbox_center = [
            (bbox[1][0] + bbox[0][0]) / 2,
            (bbox[1][1] + bbox[0][1]) / 2,
            (bbox[1][2] + bbox[0][2]) / 2,
        ]
        bbox_center = [
            bbox_center[0] * scale_length,
            bbox_center[1] * scale_height,
            bbox_center[2] * scale_width,
        ]
        bbox_center = [
            bbox_center[0] * math.cos(rot) + bbox_center[2] * math.sin(rot),
            bbox_center[1],
            bbox_center[2] * math.cos(rot) - bbox_center[0] * math.sin(rot),
        ]
        new_obj["translate"] = [
            (obj["position"]["x"] - bbox_center[0]),
            (obj["position"]["z"] - bbox_center[1]),
            (obj["position"]["y"] - bbox_center[2]),
        ]

        new_obj["position"] = [obj["position"]["x"], obj["position"]["y"], obj["position"]["z"]]

        default_data["rooms"][0]["objList"].append(new_obj)

    default_data["PerspectiveCamera"] = autoPerspectiveCamera(default_data)

    with open(f"results/output_layoutvlm/{roomtype}_{idx}.json", "w") as f:
        json.dump(default_data, f, indent=4)


def gen_single(idx, user_input, room_length, room_width):
    """Generate single layout using LayoutVLM."""
    # Initialize LayoutVLM
    layout_vlm = LayoutVLM(
        user_input=user_input, 
        room_dimensions=[room_length, room_width, 3.0],
        roomtype=roomtype
    )
    
    # Generate scene graph
    scene_graph = layout_vlm.generate_scene_graph()
    
    # Transform to final format
    trans(scene_graph, room_length, room_width, idx)


def gen_single_redirected(idx, user_input, room_length, room_width, log_file_path):
    """Generate single layout with output redirection."""
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with open(log_file_path, 'a', encoding='utf-8') as log_f:
        try:
            sys.stdout = log_f
            sys.stderr = log_f
            print(f"--- Starting LayoutVLM generation for index {idx} ---")
            gen_single(idx, user_input, room_length, room_width)
            print(f"--- Finished LayoutVLM generation for index {idx} ---")
        except Exception as e:
            print(f"!!! Error during LayoutVLM generation for index {idx}: {e}")
            import traceback
            traceback.print_exc(file=log_f)
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            raise e


def gen_single_wrapper(args):
    """Wrapper function for multiprocessing."""
    idx, user_input, room_length, room_width = args
    log_file_path = f"logs_layoutvlm/{roomtype}_{idx}.log"
    
    max_retries = 3
    for retry in range(max_retries):
        process = multiprocessing.Process(
            target=gen_single_redirected, 
            args=(idx, user_input, room_length, room_width, log_file_path)
        )
        process.start()
        process.join(60)  # Wait up to 60 seconds
        
        if process.is_alive():
            process.kill()
            print(f"Process for index {idx} terminated (attempt {retry + 1}/{max_retries}). Retrying...")
        elif process.exitcode == 0:
            break
        else:
            print(f"Process for index {idx} failed (attempt {retry + 1}/{max_retries}). Retrying...")
            if retry == max_retries - 1:
                print(f"Failed to generate layout for index {idx} after {max_retries} attempts.")


if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("results/output_layoutvlm", exist_ok=True)
    os.makedirs("logs_layoutvlm", exist_ok=True)
    
    # Prepare tasks
    tasks = []
    for i in range(NUM_GEN):
        with open(f"results/inputs_{roomtype}/{i}.json", "r") as f:
            input_data = json.load(f)
        room_length = input_data["length"]
        room_width = input_data["width"]
        user_input = input_data["user_input"]
        tasks.append((i, user_input, room_length, room_width))
    
    # Generate layouts using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=NUM_PROCESS) as executor:
        futures = [executor.submit(gen_single_wrapper, task) for task in tasks]
        for future in tqdm(futures, desc="Generating LayoutVLM designs"):
            try:
                future.result()
            except Exception as e:
                print(f"Error in task: {e}")
    
    print(f"LayoutVLM generation completed! Results saved to results/output_layoutvlm/")
    print(f"Logs saved to logs_layoutvlm/")
