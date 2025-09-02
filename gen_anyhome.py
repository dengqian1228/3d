from anyhome.layout_generator import LayoutGenerator
import multiprocessing  # Added for Process
from tqdm import tqdm
import json
import os
import sys  # Added for stdout/stderr redirection
from utils import *
import math
import random
from concurrent.futures import ThreadPoolExecutor
import shutil

roomtype = "cafe"
NUM_GEN = 20
NUM_PROCESS = 10
PIXEL_SCALE = 1 / 12
PIXEL_BIAS = 48


def gen_single(idx, user_input, room_length, room_width):
    pixel_length, pixel_width = int(room_length / PIXEL_SCALE), int(room_width / PIXEL_SCALE)
    border_map = np.zeros((pixel_length + PIXEL_BIAS * 2, pixel_width + PIXEL_BIAS * 2), dtype=np.int8)  # buffer
    border_map[PIXEL_BIAS : pixel_length + PIXEL_BIAS, PIXEL_BIAS : pixel_width + PIXEL_BIAS] = 1
    box = [(PIXEL_BIAS, PIXEL_BIAS, pixel_length + PIXEL_BIAS, pixel_width + PIXEL_BIAS)]
    center = [(pixel_length // 2 + PIXEL_BIAS, pixel_width // 2 + PIXEL_BIAS)]
    layoutGenerator = LayoutGenerator(user_input, border_map, box, center, roomtype)
    while True:
        try:
            furniture_graph, poss, sizs, angs = layoutGenerator.generate_room_objects()
            with open("data/single_room.json", "r") as f:
                scene = json.load(f)
            roomshape = [
                [0, 0],
                [room_length, 0],
                [room_length, room_width],
                [0, room_width],
            ]
            room = scene["rooms"][0]
            room["roomShape"] = roomshape
            room["roomNorm"] = []
            room["modelId"] = "noUse"
            xmin, zmin, xmax, zmax = 1e9, 1e9, -1e9, -1e9
            for i in range(len(roomshape)):
                p1, p2 = roomshape[i], roomshape[(i + 1) % len(roomshape)]
                dx, dz = p2[0] - p1[0], p2[1] - p1[1]
                norm = [-dz / math.sqrt(dx**2 + dz**2), dx / math.sqrt(dx**2 + dz**2)]
                room["roomNorm"].append(norm)
                xmin = min(xmin, p1[0])
                xmax = max(xmax, p1[0])
                zmin = min(zmin, p1[1])
                zmax = max(zmax, p1[1])

            room["objList"] = []
            for name in furniture_graph["furniture_list"]:
                if name not in poss:
                    continue
                name_lower= name.lower()
                # print(name_lower)
                length, width, height = furniture_graph["furniture_sizes"][name]
                modelid = match_model(name_lower, [length, height, width])
                if modelid is None:
                    print(f"Model not found for {name}")
                    continue
                model_info = front_obj_info[modelid]
                pmin, pmax = model_info["bbox"]
                xlen, ylen, zlen = pmax[0] - pmin[0], pmax[1] - pmin[1], pmax[2] - pmin[2]
                pos, siz, ang = poss[name], sizs[name], angs[name]
                real_height = furniture_graph["furniture_sizes"][name][2]
                real_x, real_y, real_z = (
                    (pos[0] + siz[0] / 2 - PIXEL_BIAS) * PIXEL_SCALE,
                    real_height / 2,
                    (pos[1] + siz[1] / 2 - PIXEL_BIAS) * PIXEL_SCALE,
                )
                if ang == "N":
                    real_ang = math.pi
                    real_length, real_width = siz[0] * PIXEL_SCALE, siz[1] * PIXEL_SCALE
                elif ang == "E":
                    real_ang = math.pi / 2
                    real_length, real_width = siz[1] * PIXEL_SCALE, siz[0] * PIXEL_SCALE
                elif ang == "S":
                    real_ang = 0
                    real_length, real_width = siz[0] * PIXEL_SCALE, siz[1] * PIXEL_SCALE
                else:
                    real_ang = -math.pi / 2
                    real_length, real_width = siz[1] * PIXEL_SCALE, siz[0] * PIXEL_SCALE
                # print(name, (real_x, real_y, real_z), (real_length, real_height, real_width), real_ang)
                scale = [real_length / xlen, real_height / ylen, real_width / zlen]
                # compute the bias of position
                # 计算原始模型的中心点
                center_x = (pmin[0] + pmax[0]) / 2
                center_y = (pmin[1] + pmax[1]) / 2
                center_z = (pmin[2] + pmax[2]) / 2

                scaled_center_x = center_x * scale[0]
                scaled_center_y = center_y * scale[1]
                scaled_center_z = center_z * scale[2]

                rotated_center_x = scaled_center_x * math.cos(real_ang) + scaled_center_z * math.sin(real_ang)
                rotated_center_z = -scaled_center_x * math.sin(real_ang) + scaled_center_z * math.cos(real_ang)

                # 计算最终的translate位置：目标位置减去缩放旋转后的中心点偏移
                translate_x = real_x - rotated_center_x
                translate_y = real_y - scaled_center_y
                translate_z = real_z - rotated_center_z

                obj = {}
                obj["name"] = name
                obj["modelId"] = modelid
                obj["translate"] = [translate_x, translate_y, translate_z]
                obj["scale"] = scale
                obj["roomId"] = 0
                obj["orient"] = real_ang
                obj["rotate"] = [0, obj["orient"], 0]
                obj["format"] = "glb"
                obj["startState"] = obj["modelId"]
                room["objList"].append(obj)

            room["bbox"] = {"min": [xmin, 0, zmin], "max": [xmax, WALL_H, zmax]}
            scene["bbox"] = room["bbox"]
            scene["PerspectiveCamera"] = autoPerspectiveCamera(scene)

            with open(f"results/output_anyhome/{roomtype}_{idx}.json", "w") as f:
                json.dump(scene, f, indent=4)
            return
        except Exception as e:
            import traceback

            traceback.print_exc()
            print(f"Error in generation for index {idx}, retrying...")


def gen_single_redirected(args):
    idx, user_input, room_length, room_width = args
    log_file_path = f"logs_anyhome/{roomtype}_{idx}.log"
    with open(log_file_path, "a", encoding="utf-8") as log_f:
        sys.stdout = sys.stderr = log_f
        print(f"--- Starting generation for index {idx} ---")  # Add a start marker in the log
        gen_single(idx, user_input, room_length, room_width)
        print(f"--- Finished generation for index {idx} ---")  # Add an end marker in the log


if __name__ == "__main__":
    os.makedirs("results/output_anyhome", exist_ok=True)
    os.makedirs("logs_anyhome", exist_ok=True)  # Create logs directory
    tasks = []
    for i in range(NUM_GEN):
        with open(f"results/inputs_{roomtype}/{i}.json", "r") as f:
            input_data = json.load(f)
        room_length = input_data["length"]
        room_width = input_data["width"]
        user_input = input_data["user_input"]
        tasks.append((i, user_input, room_length, room_width))
        # gen_single_redirected((i, user_input, room_length, room_width))
    with multiprocessing.Pool(processes=NUM_PROCESS) as pool:
        _ = list(tqdm(pool.imap(gen_single_redirected, tasks), total=len(tasks), desc="Generating designs"))
    # with ThreadPoolExecutor(max_workers=NUM_PROCESS) as executor:
    #     futures = [executor.submit(gen_single_redirected, task) for task in tasks]
    #     for future in tqdm(futures, desc="Generating designs"):
    #         future.result()
