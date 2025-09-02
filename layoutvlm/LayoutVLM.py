import json
import math
import random
import numpy as np
from typing import List, Dict, Tuple, Optional
import os
import sys

class LayoutVLM:
    """
    LayoutVLM class for generating room layouts using vision-language models.
    This is a placeholder implementation that simulates the LayoutVLM approach.
    """
    
    def __init__(self, user_input: str, room_dimensions: List[float], roomtype: str = "livingroom"):
        """
        Initialize LayoutVLM generator.
        
        Args:
            user_input: User's description of desired room layout
            room_dimensions: [length, width, height] in meters
            roomtype: Type of room (e.g., "livingroom", "bedroom")
        """
        self.user_input = user_input
        self.room_dimensions = room_dimensions
        self.roomtype = roomtype
        self.room_length = room_dimensions[0]
        self.room_width = room_dimensions[1] 
        self.room_height = room_dimensions[2]
        
        # Furniture categories for different room types
        self.furniture_categories = self._get_furniture_categories()
        
    def _get_furniture_categories(self) -> Dict[str, List[str]]:
        """Get furniture categories based on room type."""
        categories = {
            "livingroom": [
                "sofa", "multi-seat_sofa", "loveseat_sofa", "lazy_sofa",
                "coffee_table", "side_table", "end_table", "round_end_table",
                "tv_stand", "entertainment_center",
                "lounge_chair", "armchair", "recliner",
                "bookcase", "shelf", "cabinet",
                "footstool", "ottoman"
            ],
            "bedroom": [
                "bed", "king_bed", "queen_bed", "single_bed",
                "nightstand", "bedside_table",
                "dresser", "wardrobe", "closet",
                "desk", "chair", "office_chair",
                "mirror", "lamp"
            ],
            "diningroom": [
                "dining_table", "chair", "dining_chair",
                "sideboard", "buffet", "china_cabinet",
                "bar_cart", "wine_rack"
            ]
        }
        return categories.get(self.roomtype, categories["livingroom"])
    
    def _parse_user_requirements(self) -> List[str]:
        """
        Parse user input to extract furniture requirements.
        This is a simplified implementation.
        """
        furniture_list = []
        user_lower = self.user_input.lower()
        
        # Extract furniture mentioned in user input
        for furniture in self.furniture_categories:
            if furniture.replace("_", " ") in user_lower or furniture in user_lower:
                furniture_list.append(furniture)
        
        # If no specific furniture mentioned, generate default layout
        if not furniture_list:
            if self.roomtype == "livingroom":
                furniture_list = ["multi-seat_sofa", "coffee_table", "tv_stand", 
                                "lounge_chair", "side_table", "bookcase"]
            elif self.roomtype == "bedroom":
                furniture_list = ["bed", "nightstand", "dresser", "chair"]
        
        return furniture_list
    
    def _generate_furniture_positions(self, furniture_list: List[str]) -> Dict:
        """
        Generate positions and orientations for furniture items.
        This simulates the LayoutVLM positioning logic.
        """
        furniture_data = {}
        
        # Define furniture sizes (length, height, width in meters)
        furniture_sizes = {
            "multi-seat_sofa": (2.0, 0.8, 0.9),
            "coffee_table": (1.2, 0.4, 0.6),
            "tv_stand": (1.5, 0.5, 0.4),
            "lounge_chair": (0.8, 0.9, 0.8),
            "side_table": (0.5, 0.6, 0.5),
            "bookcase": (0.8, 2.0, 0.3),
            "bed": (2.0, 0.6, 1.5),
            "nightstand": (0.5, 0.6, 0.4),
            "dresser": (1.2, 0.8, 0.5),
            "chair": (0.5, 0.9, 0.5)
        }
        
        used_positions = []
        
        for furniture in furniture_list:
            # Get furniture dimensions
            if furniture in furniture_sizes:
                length, height, width = furniture_sizes[furniture]
            else:
                # Default size for unknown furniture
                length, height, width = (1.0, 0.8, 0.6)
            
            # Generate position avoiding overlaps
            for attempt in range(50):  # Try up to 50 times to place furniture
                x = random.uniform(length/2, self.room_length - length/2)
                y = height / 2
                z = random.uniform(width/2, self.room_width - width/2)
                
                # Generate random orientation (0, 90, 180, 270 degrees)
                orientation = random.choice([0, 90, 180, 270])
                rotation_rad = math.radians(orientation)
                
                # Check for overlaps with existing furniture
                overlap = False
                for used_pos in used_positions:
                    distance = math.sqrt((x - used_pos[0])**2 + (z - used_pos[2])**2)
                    min_distance = (length + used_pos[3]) / 2 + 0.3  # 0.3m buffer
                    if distance < min_distance:
                        overlap = True
                        break
                
                if not overlap:
                    furniture_data[furniture] = {
                        "position": [x, y, z],
                        "size": [length, height, width],
                        "rotation": rotation_rad,
                        "orientation": orientation
                    }
                    used_positions.append([x, y, z, max(length, width)])
                    break
            else:
                # If couldn't place after 50 attempts, place randomly
                x = random.uniform(length/2, self.room_length - length/2)
                y = height / 2
                z = random.uniform(width/2, self.room_width - width/2)
                orientation = random.choice([0, 90, 180, 270])
                rotation_rad = math.radians(orientation)
                
                furniture_data[furniture] = {
                    "position": [x, y, z],
                    "size": [length, height, width],
                    "rotation": rotation_rad,
                    "orientation": orientation
                }
        
        return furniture_data
    
    def generate_layout(self) -> Dict:
        """
        Generate complete room layout.
        
        Returns:
            Dictionary containing room layout information
        """
        # Parse user requirements
        furniture_list = self._parse_user_requirements()
        
        # Generate furniture positions
        furniture_data = self._generate_furniture_positions(furniture_list)
        
        # Create layout structure
        layout = {
            "room_dimensions": self.room_dimensions,
            "roomtype": self.roomtype,
            "user_input": self.user_input,
            "furniture_list": list(furniture_data.keys()),
            "furniture_data": furniture_data,
            "room_shape": [
                [0, 0],
                [self.room_length, 0],
                [self.room_length, self.room_width],
                [0, self.room_width]
            ]
        }
        
        return layout
    
    def generate_scene_graph(self) -> List[Dict]:
        """
        Generate scene graph format similar to IDesign output.
        
        Returns:
            List of objects in scene graph format
        """
        layout = self.generate_layout()
        scene_graph = []
        
        for i, (furniture_name, furniture_info) in enumerate(layout["furniture_data"].items()):
            obj = {
                "new_object_id": f"{furniture_name}_{i+1}",
                "category": furniture_name,
                "style": "modern",
                "material": "wood",
                "size_in_meters": {
                    "length": furniture_info["size"][0],
                    "height": furniture_info["size"][1], 
                    "width": furniture_info["size"][2]
                },
                "position": {
                    "x": furniture_info["position"][0],
                    "y": furniture_info["position"][2],  # Swap y and z for consistency
                    "z": furniture_info["position"][1]
                },
                "rotation": {
                    "z_angle": furniture_info["orientation"]
                },
                "is_on_the_floor": True,
                "facing": "front",
                "placement": {
                    "objects_in_room": []
                }
            }
            scene_graph.append(obj)
        
        # Add room dimensions
        scene_graph.append({
            "new_object_id": "dimensions",
            "position": self.room_dimensions
        })
        
        return scene_graph
