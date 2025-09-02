import numpy as np
import json
import nltk
import re
import torch
import transformers
import trimesh
import math
import os
import sys
import threading
from huggingface_hub import hf_hub_download
from torch.nn import functional as F
import objaverse
import multiprocessing

WALL_H = 3
DEFAULT_FOV = 75

platform_path = "E:/3DScenePlatformDev"
valid_category_list = [
    # 原有家居类别
    "Multi-seat Sofa",
    "Round End Table", 
    "Dining Table",
    "armchair",
    "Wardrobe",
    "Lounge Chair", 
    "TV Stand",
    "Single bed",
    "Nightstand",
    "Coffee Table",
    "King-size Bed",
    "Dressing Table",
    "Dining Chair",
    "Loveseat Sofa",
    "Wine Cabinet",
    "Bookcase",
    "Kids Bed",
    "Footstool",
    "Sideboard",
    "Bunk Bed",
    "Shelf",
    "Barstool",
    "Lazy Sofa",
    
    # 咖啡店类别
    "Coffee Shop Counter",
    "Espresso Machine",
    "Display Case",
    "Cafe Chair",
    "Cafe Table",
    "Menu Board",
    "Coffee Grinder",
    "High Stool",
    "Outdoor Umbrella",
    "Bistro Table",
    "Pastry Display",
    
    # 餐厅类别
    "Restaurant Table",
    "Restaurant Chair",
    "Bar Counter",
    "Bar Stool",
    "Booth Seating",
    "Hostess Stand",
    "Server Station",
    "Wine Rack",
    "Food Display",
    "Kitchen Counter",
    "Refrigerator",
    "Commercial Oven",
    "Prep Table",
    
    # 办公室类别
    "Office Desk",
    "Office Chair",
    "Reception Desk",
    "Conference Table",
    "Executive Chair",
    "Filing Cabinet",
    "Office Bookshelf",
    "Printer Stand",
    "Computer Desk",
    "Meeting Chair",
    "Whiteboard",
    "Office Partition",
    "Water Cooler",
    "Office Storage",
    "Ergonomic Chair",
    
    # 公共场所类别
    "Waiting Chair",
    "Reception Chair",
    "Public Bench",
    "Information Desk",
    "Standing Desk",
    "Lectern",
    "Display Stand",
    "Trash Bin",
    "Plant Stand",
    "Magazine Rack",
    "Coat Rack",
    "Umbrella Stand",
    
    # 商店类别
    "Shop Counter",
    "Checkout Counter",
    "Product Display",
    "Shopping Cart",
    "Cash Register Stand",
    "Storage Shelf",
    "Retail Display",
    "Fitting Room Chair",
]
categories_lower = [cat.lower() for cat in valid_category_list]

# 全局变量，用于缓存 OpenShape 模型
_clip_model = None
_clip_prep = None
_meta = None
_feats = None
_us = None

def load_openshape_models():
    """加载 OpenShape 模型和数据"""
    global _clip_model, _clip_prep, _meta, _feats, _us
    
    if _clip_model is not None:
        print("OpenShape模型已加载，跳过重复加载")
        return
        
    print("正在加载 OpenShape 模型...")
    
    try:
        # 加载 CLIP 模型
        print("加载 CLIP 模型...")
        sys.clip_move_lock = threading.Lock()
        
        _clip_model, _clip_prep = transformers.CLIPModel.from_pretrained(
            "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k",
            torch_dtype=torch.float32,  # 使用float32避免兼容性问题
        ), transformers.CLIPProcessor.from_pretrained("laion/CLIP-ViT-bigG-14-laion2B-39B-b160k")
        
        if torch.cuda.is_available():
            print("移动模型到GPU...")
            with sys.clip_move_lock:
                _clip_model.cuda()
        else:
            print("使用CPU运行模型")
        
        # 加载预计算的嵌入
        print("加载预计算嵌入...")
        try:
            meta_path = hf_hub_download(
                "OpenShape/openshape-objaverse-embeddings", 
                "objaverse_meta.json", 
                token=True, 
                repo_type='dataset', 
                local_dir="OpenShape-Embeddings"
            )
            _meta = json.load(open(meta_path))
            _meta = {x['u']: x for x in _meta['entries']}
            print(f"加载了 {len(_meta)} 个元数据条目")
        except Exception as e:
            print(f"加载元数据失败: {e}")
            raise
        
        try:
            embeddings_path = hf_hub_download(
                "OpenShape/openshape-objaverse-embeddings", 
                "objaverse.pt", 
                token=True, 
                repo_type='dataset', 
                local_dir="OpenShape-Embeddings"
            )
            deser = torch.load(embeddings_path, map_location='cpu')
            _us = deser['us']
            _feats = deser['feats']
            print(f"加载了 {len(_us)} 个嵌入向量")
        except Exception as e:
            print(f"加载嵌入向量失败: {e}")
            raise
        
        print("OpenShape 模型加载成功")
        
    except Exception as e:
        print(f"OpenShape 模型加载失败: {e}")
        # 清理部分加载的资源
        _clip_model = None
        _clip_prep = None
        _meta = None
        _feats = None
        _us = None
        raise

def retrieve_models(embedding, top=3, sim_th=0.1):
    """检索最匹配的模型"""
    sims = []
    embedding = F.normalize(embedding.detach().cpu(), dim=-1).squeeze()
    for chunk in torch.split(_feats, 10240):
        sims.append(embedding @ F.normalize(chunk.float(), dim=-1).T)
    sims = torch.cat(sims)
    sims, idx = torch.sort(sims, descending=True)
    sim_mask = sims > sim_th
    sims = sims[sim_mask]
    idx = idx[sim_mask]
    
    results = []
    for i, sim in zip(idx, sims):
        if _us[i] in _meta:
            results.append(dict(_meta[_us[i]], sim=sim))
            if len(results) >= top:
                break
    return results

def get_bbox_size_from_file(file_path):
    """从 GLB 文件中直接读取尺寸信息"""
    try:
        mesh = trimesh.load(file_path)
        if hasattr(mesh, 'bounds'):
            bounds = mesh.bounds
            min_bound, max_bound = bounds[0], bounds[1]
            length = max_bound[0] - min_bound[0]
            height = max_bound[1] - min_bound[1]
            width = max_bound[2] - min_bound[2]
            print(f"从GLB文件提取的尺寸: {length:.4f} x {height:.4f} x {width:.4f}")
            return length, height, width
        else:
            print("Mesh对象没有bounds属性")
            return None
    except Exception as e:
        print(f"从{file_path}加载mesh时出错: {e}")
        return None

def get_bbox_center_and_bottom(file_path):
    """从GLB文件获取包围盒的中心点和底部Y坐标"""
    try:
        mesh = trimesh.load(file_path)
        if hasattr(mesh, 'bounds'):
            bounds = mesh.bounds
            min_bound, max_bound = bounds[0], bounds[1]
            center = [(min_bound[0] + max_bound[0]) / 2,
                     (min_bound[1] + max_bound[1]) / 2,
                     (min_bound[2] + max_bound[2]) / 2]
            bottom_y = min_bound[1]
            return center, bottom_y
        else:
            return None, None
    except Exception as e:
        print(f"获取mesh信息时出错 {file_path}: {e}")
        return None, None

def calculate_transform(center, bottom_y, target_size, actual_size, orient=0):
    """计算缩放比例和位置调整"""
    if not center or bottom_y is None or not target_size or not actual_size:
        return None, None
    
    target_length, target_height, target_width = target_size
    actual_length, actual_height, actual_width = actual_size
    
    # 计算缩放比例
    scale = [
        target_length / actual_length if actual_length > 1e-6 else 1.0,
        target_height / actual_height if actual_height > 1e-6 else 1.0,
        target_width / actual_width if actual_width > 1e-6 else 1.0
    ]
    
    # 应用缩放到中心点和底部Y坐标
    scaled_center = [
        center[0] * scale[0],
        center[1] * scale[1],
        center[2] * scale[2]
    ]
    scaled_bottom_y = bottom_y * scale[1]
    
    # 计算旋转后的偏移量（绕Y轴旋转）
    cos_angle = math.cos(orient)
    sin_angle = math.sin(orient)
    
    rotated_center_x = scaled_center[0] * cos_angle - scaled_center[2] * sin_angle
    rotated_center_z = -scaled_center[0] * sin_angle + scaled_center[2] * cos_angle
    
    # 计算位置补正量
    translate_correction = [
        -rotated_center_x,  # 将中心X移到原点
        -scaled_bottom_y,   # 将底部Y移到地面
        # -scaled_center[1],
        -rotated_center_z   # 将中心Z移到原点
    ]
    
    return scale, translate_correction

def preprocess_name(input_string):
    """预处理对象名称"""
    wo_numericals = re.sub(r'\d', '', input_string)
    output = wo_numericals.replace("_", " ")
    return output

def download_and_process_model(model_uid, scene_folder, cache_dir="model_cache"):
    """下载模型并返回文件路径，保存到场景文件夹中"""
    model_folder = f"{scene_folder}/models/{model_uid}"
    model_file_path = f"{model_folder}/{model_uid}.glb"
    
    # 如果文件已存在，直接返回路径
    if os.path.exists(model_file_path):
        print(f"模型 {model_uid} 已存在，跳过下载")
        return model_file_path
    
    print(f"开始下载模型: {model_uid}")
    
    try:
        # 减少并发数避免资源竞争
        processes = min(multiprocessing.cpu_count(), 2)
        objaverse_objects = objaverse.load_objects(
            uids=[model_uid],
            download_processes=processes
        )
        
        if model_uid in objaverse_objects:
            source_path = objaverse_objects[model_uid]
            if os.path.exists(source_path):
                # 创建模型文件夹
                os.makedirs(model_folder, exist_ok=True)
                
                # 复制文件到场景文件夹
                import shutil
                shutil.copy2(source_path, model_file_path)
                print(f"模型 {model_uid} 已复制到: {model_file_path}")
                return model_file_path
            else:
                print(f"源文件不存在: {source_path}")
                return None
        else:
            print(f"未找到模型 {model_uid}")
            return None
    except Exception as e:
        print(f"下载模型 {model_uid} 时出错: {e}")
        return None

def match_model(name, size, scene_folder=None):
    """使用 OpenShape 匹配模型"""
    try:
        # 确保 OpenShape 模型已加载
        load_openshape_models()
        
        if _clip_model is None:
            print("OpenShape模型未加载成功")
            return None
        
        # 构建搜索文本
        clean_name = preprocess_name(name)
        text = f"A high-poly {clean_name}, high quality 3D model"
        
        print(f"正在搜索: {clean_name}")
        
        # 获取文本嵌入
        device = _clip_model.device
        tn = _clip_prep(
            text=[text], return_tensors='pt', truncation=True, max_length=76
        ).to(device)
        
        with torch.no_grad():  # 节省内存
            enc = _clip_model.get_text_features(**tn).float().cpu()
        
        # 检索最匹配的模型
        retrieved_models = retrieve_models(enc, top=3, sim_th=0.1)
        
        if not retrieved_models:
            print(f"未找到匹配的模型: {name}")
            return None
        
        # 尝试下载和处理最佳匹配的模型
        for i, model in enumerate(retrieved_models):
            model_uid = model['u']
            similarity = model['sim']
            
            print(f"尝试模型 {i+1}/3: {model_uid} (相似度: {similarity:.3f})")
            
            try:
                # 下载模型到场景文件夹
                if scene_folder:
                    model_path = download_and_process_model(model_uid, scene_folder)
                    if model_path and os.path.exists(model_path):
                        absolute_model_path = model_path
                        relative_model_path = f"models/{model_uid}/{model_uid}.glb"
                    else:
                        continue
                else:
                    print("未提供场景文件夹路径")
                    continue
                
                # 从GLB文件获取实际尺寸
                actual_size = get_bbox_size_from_file(absolute_model_path)
                if not actual_size:
                    print(f"无法获取模型 {model_uid} 的尺寸信息，尝试下一个")
                    continue
                
                # 获取中心点和底部信息
                center, bottom_y = get_bbox_center_and_bottom(absolute_model_path)
                if center is None or bottom_y is None:
                    print(f"无法获取模型 {model_uid} 的几何信息，尝试下一个")
                    continue
                
                # 计算变换
                scale, translate_correction = calculate_transform(
                    center, bottom_y, size, actual_size, orient=0
                )
                
                if scale is None or translate_correction is None:
                    print(f"无法计算模型 {model_uid} 的变换信息，尝试下一个")
                    continue
                
                print(f"成功匹配模型: {model_uid}")
                print(f"  目标尺寸: {size}")
                print(f"  实际尺寸: {actual_size}")
                print(f"  缩放比例: {scale}")
                
                return {
                    'model_uid': model_uid,
                    'model_path': relative_model_path,
                    'absolute_model_path': absolute_model_path,
                    'scale': scale,
                    'translate_correction': translate_correction,
                    'similarity': float(similarity)
                }
                
            except Exception as e:
                print(f"处理模型 {model_uid} 时出错: {e}")
                continue
        
        print(f"所有候选模型都无法处理: {name}")
        return None
        
    except Exception as e:
        print(f"匹配模型 {name} 时出错: {e}")
        import traceback
        traceback.print_exc()
        return None

def json_str_filter(json_str):
    pattern = r'```json\s*([^`]+)\s*```' # Match the json object
    match_groups = re.search(pattern, json_str, re.DOTALL)
    if match_groups:
        json_str = match_groups.group(1)
    json_str = json_str.replace("`", "")
    json_str = json_str.replace("json", "")
    json_str = json_str.replace("\'", "\"")
    json_str = json_str.replace("True", "true")
    return json_str


def autoPerspectiveCamera(scenejson):
    PerspectiveCamera = {}
    roomShape = []
    roomShape = np.array(scenejson['rooms'][0]['roomShape'])
    for i in range(1, len(scenejson['rooms'])):
        room = scenejson['rooms'][i]
        roomShape = np.vstack((roomShape, room['roomShape']))
    wh = WALL_H
    lx = (np.max(roomShape[:, 0]) + np.min(roomShape[:, 0])) / 2
    lz = (np.max(roomShape[:, 1]) + np.min(roomShape[:, 1])) / 2
    camfovratio = np.tan((DEFAULT_FOV/2) * np.pi / 180) 
    lx_length = (np.max(roomShape[:, 0]) - np.min(roomShape[:, 0]))
    lz_length = (np.max(roomShape[:, 1]) - np.min(roomShape[:, 1]))
    if lz_length > lx_length:
        PerspectiveCamera['up'] = [1,0,0]
        camHeight = wh + (np.max(roomShape[:, 0])/2 - np.min(roomShape[:, 0])/2) / camfovratio
        imgwidthratio = lz_length / lx_length
    else:
        PerspectiveCamera['up'] = [0,0,1]
        camHeight = wh + (np.max(roomShape[:, 1])/2 - np.min(roomShape[:, 1])/2) / camfovratio
        imgwidthratio = lx_length / lz_length
    PerspectiveCamera['origin'] = [lx, camHeight, lz]
    PerspectiveCamera['target'] = [lx, 0, lz]
    PerspectiveCamera['rotate'] = [0,0,0]
    PerspectiveCamera['fov'] = DEFAULT_FOV
    PerspectiveCamera['focalLength'] = 35
    scenejson['PerspectiveCamera'] = PerspectiveCamera
    scenejson['canvas'] = {
        'height': 1080,
        'width': int(1080 * imgwidthratio)
    }
    return PerspectiveCamera

def get_no_overlap_reason(obj, positions, cluster_constraint=None, errors={}, max_pair_checks=2000):
	"""
	增强版诊断：
	- 去重候选位置以防重复造成大量冗余检查
	- 明确处理 calculate_overlap 的返回值语义：
	  True -> 有重叠， False -> 无重叠, None -> 无法判定/出错
	- 限制成对检查数量，超过上限返回明确原因，防止外层无限回溯重试
	"""
	candidate_positions = list(positions) if positions is not None else []
	if cluster_constraint is not None:
		candidate_positions = candidate_positions + [cluster_constraint]

	# 去重（保留顺序）
	seen = set()
	uniq_positions = []
	for p in candidate_positions:
		try:
			key = tuple(p) if isinstance(p, (list, tuple)) else (p,)
		except Exception:
			key = (str(p),)
		if key not in seen:
			seen.add(key)
			uniq_positions.append(p)
	candidate_positions = uniq_positions

	scene_graph_edges = []
	try:
		scene_graph_edges = obj["placement"].get("room_layout_elements", []) + obj["placement"].get("objects_in_room", [])
	except Exception:
		# 保护：如果 obj 格式异常，不要进入无限循环
		key = ("no_overlap_invalid_obj", obj.get("new_object_id") if isinstance(obj, dict) else None)
		errors[key] = 1 + errors.get(key, 0)
		print("[get_no_overlap_reason] Invalid obj placement structure")
		return errors

	# 少于2个候选位置无法比较
	if len(candidate_positions) < 2:
		key = ("no_overlap_insufficient_candidates", obj.get("new_object_id"))
		errors[key] = 1 + errors.get(key, 0)
		print(f"[get_no_overlap_reason] Insufficient candidates for {obj.get('new_object_id')}")
		return errors

	# 辅助：把 box 尝试解析为 (xmin,xmax,ymin,ymax,zmin,zmax)
	def _as_6(box):
		try:
			if isinstance(box, (list, tuple)) and len(box) == 6:
				return tuple(float(x) for x in box)
			# 兼容中心+半尺寸等格式（常见日志格式）
			if isinstance(box, (list, tuple)) and len(box) >= 4:
				# 试做容错解析：若格式为 (cx, cy, cz, hx, hy, hz...)，取前6或后6
				if len(box) >= 6:
					# 尝试识别为 (cx, cy, cz, yaw?, hx, hy) 之类 -> 转换为 min/max
					# 这里仅做保守处理：若认为是 (xmin,xmax,ymin,ymax,zmin,zmax) 以外的格式，返回 None
					return None
			return None
		except Exception:
			return None

	def axis_separation(a, b):
		# a,b 为 6 元素元组
		ax_min, ax_max, ay_min, ay_max, az_min, az_max = a
		bx_min, bx_max, by_min, by_max, bz_min, bz_max = b
		seps = []
		if ax_max <= bx_min or bx_max <= ax_min:
			seps.append("x")
		if ay_max <= by_min or by_max <= ay_min:
			seps.append("y")
		if az_max <= bz_min or bz_max <= az_min:
			seps.append("z")
		return seps

	pair_checks = 0
	parse_errors = []
	for i, p1 in enumerate(candidate_positions):
		for j, p2 in enumerate(candidate_positions[i + 1 :], start=i + 1):
			# 限制成对检查次数，避免 O(N^2) 爆炸
			pair_checks += 1
			if pair_checks > max_pair_checks:
				key = ("no_overlap_too_many_pairs", obj.get("new_object_id"))
				errors[key] = 1 + errors.get(key, 0)
				print(f"[get_no_overlap_reason] Aborting: too many pairs ({pair_checks}) for {obj.get('new_object_id')}")
				return errors

			# 规范比较 calculate_overlap 返回值的处理
			try:
				ov = calculate_overlap(p1, p2)
			except Exception as e:
				ov = None
				parse_errors.append(("calc_overlap_exc", i, j, str(e)))

			# 明确语义：True = 有重叠 -> 忽略； False = 无重叠 -> 记录； None = 无法判定 -> 记录并继续
			if ov is True:
				continue  # 有重叠，正常
			if ov is False:
				# 详细诊断（仅在可解析为6元素box时）
				debug_reason = []
				a6 = _as_6(p1)
				b6 = _as_6(p2)
				if a6 is not None and b6 is not None:
					seps = axis_separation(a6, b6)
					if seps:
						debug_reason.append("separated_axes:" + ",".join(seps))
					else:
						# 估算中心距离
						ca = ((a6[0] + a6[1]) / 2.0, (a6[2] + a6[3]) / 2.0, (a6[4] + a6[5]) / 2.0)
						cb = ((b6[0] + b6[1]) / 2.0, (b6[2] + b6[3]) / 2.0, (b6[4] + b6[5]) / 2.0)
						center_dist = ((ca[0] - cb[0])**2 + (ca[1] - cb[1])**2)**0.5
						debug_reason.append(f"center_dist:{center_dist:.3f}")
				else:
					debug_reason.append("unknown_box_format")

				print(f"No Overlap between: {i} {j} for object {obj.get('new_object_id')}. Reasons: {debug_reason}")
				# 安全地取 scene_graph_edges 对应项（若越界，则用占位）
				def edge_key_and_prep_safe(idx):
					if idx < len(scene_graph_edges):
						edge = scene_graph_edges[idx]
						if edge == "cluster":
							return ("cluster", "cluster")
						if isinstance(edge, dict):
							if "layout_element_id" in edge:
								return (edge["layout_element_id"], edge.get("preposition", ""))
							return (edge.get("object_id", ""), edge.get("preposition", ""))
					return ("", "")

				id_i, prep_i = edge_key_and_prep_safe(i)
				id_j, prep_j = edge_key_and_prep_safe(j)
				reason_tag = debug_reason[0] if debug_reason else "no_overlap"

				key = ("no_overlap", obj.get("new_object_id"), id_i, prep_i, id_j, prep_j, reason_tag)
				errors[key] = 1 + errors.get(key, 0)
				# 继续枚举其它对（不要立刻触发外层回溯死循环）
				continue

			# ov is None (无法判定)，记录并继续
			parse_errors.append(("undetermined_overlap", i, j))

	# 如果有解析/判定异常，记录一个摘要 key 以便外层策略调整
	if parse_errors:
		key = ("no_overlap_parse_errors", obj.get("new_object_id"))
		errors[key] = 1 + errors.get(key, 0)
		print(f"[get_no_overlap_reason] parse/overlap issues count={len(parse_errors)} for {obj.get('new_object_id')}")

	return errors

