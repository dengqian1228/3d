import json
import math
import random
from typing import List, Dict, Tuple

def validate_layout(furniture_data: Dict, room_dimensions: List[float]) -> bool:
    """
    Validate if furniture layout is feasible within room constraints.
    
    Args:
        furniture_data: Dictionary containing furniture positions and sizes
        room_dimensions: [length, width, height] of the room
        
    Returns:
        True if layout is valid, False otherwise
    """
    room_length, room_width, room_height = room_dimensions
    
    for furniture_name, furniture_info in furniture_data.items():
        pos = furniture_info["position"]
        size = furniture_info["size"]
        
        # Check if furniture is within room boundaries
        if (pos[0] - size[0]/2 < 0 or pos[0] + size[0]/2 > room_length or
            pos[2] - size[2]/2 < 0 or pos[2] + size[2]/2 > room_width):
            return False
    
    return True

def optimize_layout(furniture_data: Dict, room_dimensions: List[float]) -> Dict:
    """
    Optimize furniture layout to reduce overlaps and improve spacing.
    
    Args:
        furniture_data: Dictionary containing furniture positions and sizes
        room_dimensions: [length, width, height] of the room
        
    Returns:
        Optimized furniture data
    """
    # This is a simplified optimization - in practice, this could use
    # more sophisticated algorithms like genetic algorithms or simulated annealing
    
    max_iterations = 100
    for iteration in range(max_iterations):
        improved = False
        
        furniture_list = list(furniture_data.keys())
        for i, furniture_name in enumerate(furniture_list):
            current_pos = furniture_data[furniture_name]["position"]
            current_size = furniture_data[furniture_name]["size"]
            
            # Try small random adjustments
            for attempt in range(10):
                new_x = current_pos[0] + random.uniform(-0.2, 0.2)
                new_z = current_pos[2] + random.uniform(-0.2, 0.2)
                
                # Ensure within room boundaries
                new_x = max(current_size[0]/2, min(room_dimensions[0] - current_size[0]/2, new_x))
                new_z = max(current_size[2]/2, min(room_dimensions[1] - current_size[2]/2, new_z))
                
                new_pos = [new_x, current_pos[1], new_z]
                
                # Check if this reduces overlaps
                if _calculate_layout_score(furniture_data, furniture_name, new_pos) > _calculate_layout_score(furniture_data, furniture_name, current_pos):
                    furniture_data[furniture_name]["position"] = new_pos
                    improved = True
                    break
        
        if not improved:
            break
    
    return furniture_data

def _calculate_layout_score(furniture_data: Dict, target_furniture: str, target_pos: List[float]) -> float:
    """Calculate layout quality score (higher is better)."""
    score = 0
    target_size = furniture_data[target_furniture]["size"]
    
    for furniture_name, furniture_info in furniture_data.items():
        if furniture_name == target_furniture:
            continue
            
        other_pos = furniture_info["position"]
        other_size = furniture_info["size"]
        
        # Calculate distance
        distance = math.sqrt((target_pos[0] - other_pos[0])**2 + (target_pos[2] - other_pos[2])**2)
        min_distance = (max(target_size[0], target_size[2]) + max(other_size[0], other_size[2])) / 2 + 0.3
        
        if distance > min_distance:
            score += distance - min_distance  # Reward proper spacing
        else:
            score -= (min_distance - distance) * 10  # Heavily penalize overlaps
    
    return score

def post_process_layout(layout: Dict) -> Dict:
    """
    Post-process layout to ensure furniture relationships make sense.
    
    Args:
        layout: Layout dictionary from LayoutVLM
        
    Returns:
        Post-processed layout
    """
    # Apply basic furniture relationship rules
    furniture_data = layout["furniture_data"]
    
    # Example rule: Place side tables near sofas
    sofas = [name for name in furniture_data.keys() if "sofa" in name.lower()]
    tables = [name for name in furniture_data.keys() if "table" in name.lower()]
    
    for table in tables:
        if "side" in table or "end" in table:
            # Find nearest sofa and adjust table position
            nearest_sofa = None
            min_distance = float('inf')
            
            for sofa in sofas:
                distance = math.sqrt(
                    (furniture_data[table]["position"][0] - furniture_data[sofa]["position"][0])**2 +
                    (furniture_data[table]["position"][2] - furniture_data[sofa]["position"][2])**2
                )
                if distance < min_distance:
                    min_distance = distance
                    nearest_sofa = sofa
            
            if nearest_sofa:
                # Position table near sofa
                sofa_pos = furniture_data[nearest_sofa]["position"]
                sofa_size = furniture_data[nearest_sofa]["size"]
                table_size = furniture_data[table]["size"]
                
                # Place table to the side of sofa
                offset_x = (sofa_size[0] + table_size[0]) / 2 + 0.2
                new_x = sofa_pos[0] + offset_x
                
                # Ensure within room boundaries
                if new_x + table_size[0]/2 <= layout["room_dimensions"][0]:
                    furniture_data[table]["position"][0] = new_x
                else:
                    furniture_data[table]["position"][0] = sofa_pos[0] - offset_x
    
    return layout
