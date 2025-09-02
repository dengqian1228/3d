###
# IMPORTANT: May need to remove the .cache dir to avoid constant failures
###

import warnings
warnings.filterwarnings('ignore')

# 设置环境变量解决OpenMP冲突
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'

from idesign.IDesign import IDesign
import multiprocessing  # Added for Process
from tqdm import tqdm
import json
import sys # Added for stdout/stderr redirection
from utils import *
import math
import random
from concurrent.futures import ThreadPoolExecutor
import shutil


roomtype = "office"
NUM_GEN = 5
NUM_PROCESS = 1  # 减少并发数避免资源竞争

def trans(scene_graph, room_length, room_width, idx):
    # 为每个场景创建独立的文件夹
    scene_folder = f"results/output_idesign/{roomtype}_{idx}"
    os.makedirs(scene_folder, exist_ok=True)
    os.makedirs(f"{scene_folder}/models", exist_ok=True)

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

    print(f"处理场景 {idx}，共有 {len(scene_graph)} 个对象")
    
    for obj_idx, obj in enumerate(scene_graph):
        if "position" not in obj:
            continue
        if obj["new_object_id"] in default_list:
            continue

        print(f"处理对象 {obj_idx + 1}/{len(scene_graph)}: {obj['new_object_id']}")
        new_obj = {}

        size_in_meters = obj["size_in_meters"]
        length, height, width = size_in_meters["length"], size_in_meters["height"], size_in_meters["width"]
        name = obj["new_object_id"].lower()[:-2]
        
        try:
            # 使用新的 match_model 函数，传入场景文件夹路径
            match_result = match_model(name, [length, height, width], scene_folder)
            if match_result is None:
                print(f"未找到匹配的模型: {name}，跳过...")
                continue

            new_obj["name"] = name
            new_obj["modelId"] = match_result['model_uid']
            new_obj["model_path"] = match_result['model_path']
            new_obj["similarity"] = match_result['similarity']

            # 计算 orient 时同时考虑 rotation 和 facing 字段，facing 优先（若存在）
            # facing->角度映射（度）
            facing_angle_map = {
                "south_wall": 0.0,
                "north_wall": 180.0,
                "east_wall": 270.0,
                "west_wall": 90.0
            }
            # 基础旋转角（度） = facing 对应角度 + 对象自身 z_angle 偏移（若存在）
            facing = obj.get("facing")
            base_deg = facing_angle_map.get(facing, 0.0)
            own_rot = obj.get("rotation", {}).get("z_angle", 0.0) if obj.get("rotation") else 0.0
            # 在 facing 的基础上累加 z_angle，并规范到 [0,360)
            rot_deg = (base_deg + own_rot) % 360.0
            
            rot = rot_deg * (math.pi / 180)
            new_obj["orient"] = rot
            new_obj["rotate"] = [0, rot, 0]
            new_obj["roomId"] = 0
            new_obj["format"] = "glb"
            new_obj["isSceneObj"] = True
            new_obj["inDatabase"] = True
            new_obj["ready"] = True
            new_obj["startState"] = obj["new_object_id"] + "_" + str(idx)

            # 使用计算出的缩放比例
            new_obj["scale"] = match_result['scale']

            # 计算最终的位置
            target_pos = [obj["position"]["x"], obj["position"]["z"], obj["position"]["y"]]
            
            # 应用位置补正
            if match_result['translate_correction']:
                # 重新计算位置补正，考虑实际的旋转角度
                center, bottom_y = get_bbox_center_and_bottom(match_result['absolute_model_path'])
                if center and bottom_y is not None:
                    scale, translate_correction = calculate_transform(
                        center, bottom_y, 
                        [length, height, width], 
                        get_bbox_size_from_file(match_result['absolute_model_path']),
                        orient=rot
                    )
                    if translate_correction:
                        final_translate = [
                            target_pos[0] + translate_correction[0],
                            target_pos[1] + translate_correction[1], 
                            target_pos[2] + translate_correction[2]
                        ]
                        new_obj["translate"] = final_translate
                    else:
                        new_obj["translate"] = target_pos
                else:
                    new_obj["translate"] = target_pos
            else:
                new_obj["translate"] = target_pos

            new_obj["position"] = [obj["position"]["x"], obj["position"]["y"], obj["position"]["z"]]
            default_data["rooms"][0]["objList"].append(new_obj)
            
        except Exception as e:
            print(f"处理对象 {name} 时出错: {e}")
            continue

    default_data["PerspectiveCamera"] = autoPerspectiveCamera(default_data)

    # 保存到场景文件夹中的scene.json
    with open(f"{scene_folder}/scene.json", "w") as f:
        json.dump(default_data, f, indent=4)
    
    # 同时保存一份原始的scene_graph用于调试
    with open(f"{scene_folder}/scene_graph.json", "w") as f:
        json.dump(scene_graph, f, indent=4)

    print(f"场景 {idx} 处理完成，保存了 {len(default_data['rooms'][0]['objList'])} 个对象")

def gen_single(idx, user_input, room_length, room_width):
    """生成单个场景"""
    try:
        print(f"开始生成场景 {idx}")
        object_num = random.randint(6, 8)
        
        i_design = IDesign(no_of_objects=object_num, user_input=user_input, room_dimensions=[room_length, room_width, 3.0])

        print(f"场景 {idx}: 创建初始设计...")
        i_design.create_initial_design()
        
        print(f"场景 {idx}: 纠正设计...")
        i_design.correct_design()
        
        print(f"场景 {idx}: 细化设计...")
        i_design.refine_design(verbose=False)
        
        print(f"场景 {idx}: 创建对象聚类...")
        i_design.create_object_clusters(verbose=False)
        
        print(f"场景 {idx}: 回溯优化...")
        i_design.backtrack(verbose=False)
        
        scene_graph = i_design.scene_graph
        print(f"场景 {idx}: 开始模型匹配和转换...")
        trans(scene_graph, room_length, room_width, idx)
        
        print(f"场景 {idx} 生成完成！")
        
    except Exception as e:
        print(f"生成场景 {idx} 时出错: {e}")
        import traceback
        traceback.print_exc()
        raise e

# 简化的单进程版本，避免多进程问题
def gen_single_simple(args):
    """简化的单场景生成函数"""
    idx, user_input, room_length, room_width = args
    
    log_file_path = f"logs_idesign/{roomtype}_{idx}.log"
    os.makedirs("logs_idesign", exist_ok=True)
    
    # 重定向输出到日志文件
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    
    log_f = None
    try:
        log_f = open(log_file_path, 'w', encoding='utf-8')
        
        # 同时输出到控制台和日志文件
        class TeeOutput:
            def __init__(self, *files):
                self.files = files
            def write(self, txt):
                for f in self.files:
                    if not f.closed:  # 检查文件是否已关闭
                        f.write(txt)
                        f.flush()
            def flush(self):
                for f in self.files:
                    if not f.closed:
                        f.flush()
        
        sys.stdout = TeeOutput(original_stdout, log_f)
        sys.stderr = TeeOutput(original_stderr, log_f)
        
        print(f"--- 开始生成场景 {idx} ---")
        gen_single(idx, user_input, room_length, room_width)
        print(f"--- 场景 {idx} 生成完成 ---")
        
    except Exception as e:
        # 恢复标准输出以正确处理错误
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        
        error_msg = f"!!! 场景 {idx} 生成出错: {e}"
        print(error_msg)
        
        # 将错误信息写入日志文件
        if log_f and not log_f.closed:
            log_f.write(error_msg + "\n")
            import traceback
            traceback.print_exc(file=log_f)
        
        import traceback
        traceback.print_exc()
        
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        if log_f and not log_f.closed:
            log_f.close()

if __name__ == "__main__":
    print("开始批量生成iDesign场景...")
    print(f"房间类型: {roomtype}")
    print(f"生成数量: {NUM_GEN}")
    print(f"并发进程: {NUM_PROCESS}")
    
    os.makedirs("results/output_idesign", exist_ok=True)
    os.makedirs("logs_idesign", exist_ok=True)
    
    # 预加载OpenShape模型（在主进程中）
    print("预加载OpenShape模型...")
    try:
        load_openshape_models()
        print("OpenShape模型加载完成")
    except Exception as e:
        print(f"OpenShape模型加载失败: {e}")
        print("将在运行时动态加载")
    
    tasks = []
    for i in range(NUM_GEN):
        try:
            with open(f"results/inputs_{roomtype}/{i}.json", "r") as f:
                input_data = json.load(f)
            room_length = input_data["length"]
            room_width = input_data["width"]
            user_input = input_data["user_input"]
            tasks.append((i, user_input, room_length, room_width))
        except Exception as e:
            print(f"读取输入文件 {i}.json 时出错: {e}")
            continue
    
    print(f"成功读取 {len(tasks)} 个输入文件")
    
    # 使用单进程顺序处理，避免多进程问题
    if NUM_PROCESS == 1:
        print("使用单进程模式...")
        for i, task in enumerate(tasks):
            print(f"\n处理任务 {i+1}/{len(tasks)}")
            gen_single_simple(task)
    else:
        print("使用多进程模式...")
        with ThreadPoolExecutor(max_workers=NUM_PROCESS) as executor:
            futures = [executor.submit(gen_single_simple, task) for task in tasks]
            for i, future in enumerate(futures):
                try:
                    print(f"\n等待任务 {i+1}/{len(tasks)} 完成...")
                    future.result()
                    print(f"任务 {i+1} 完成")
                except Exception as e:
                    print(f"任务 {i+1} 失败: {e}")
    
    print("\n所有场景生成完成！")
