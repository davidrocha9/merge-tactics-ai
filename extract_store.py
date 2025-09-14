"""
Extract bottom 20% regions from screenshots for analysis
"""

import cv2
import numpy as np
from pathlib import Path

def extract_store(screenshot_path="screenshots/1.png"):
    """Extract and split store region into individual cards"""
    
    if not Path(screenshot_path).exists():
        print(f"Screenshot '{screenshot_path}' not found!")
        return []
    
    # Load image
    image = cv2.imread(str(screenshot_path))
    if image is None:
        print(f"  ✗ Could not load image")
        return []
    
    height, width = image.shape[:2]
    
    # Extract store region (middle third horizontally, last third vertically)
    bottom_start = int(height * 0.87)  # Last third vertically
    bottom_end = int(height * 0.975)     # Bottom of image
    left_start = int(width * 0.39)     # Middle third horizontally
    right_end = int(width * 0.5575)      # End of middle third
    
    store_region = image[bottom_start:bottom_end, left_start:right_end]
    store_width = right_end - left_start
    store_height = bottom_end - bottom_start
    
    # Split into 3 individual cards (assuming they're arranged horizontally)
    card_width = store_width // 3
    card_height = store_height
    
    card_images = []
    
    for i in range(3):
        # Calculate card position
        card_x = i * card_width
        card_y = 0
        
        # Extract individual card
        card_image = store_region[card_y:card_y + card_height, card_x:card_x + card_width]
        
        # Return card image directly (no file saving)
        card_images.append(card_image)
    
    return card_images

if __name__ == "__main__":
    extract_store()
