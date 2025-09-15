"""
Extract bottom 20% regions from screenshots for analysis
"""

import cv2
import numpy as np
import argparse
from pathlib import Path

def extract_store(screenshot_path="screenshots/1.png", debug_mode=False):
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
    print(f"  Image size: {width}x{height}")
    
    # Extract store region (middle third horizontally, last third vertically)
    bottom_start = int(height * 0.87)  # Last third vertically
    bottom_end = int(height * 0.975)     # Bottom of image
    left_start = int(width * 0.39)     # Middle third horizontally
    right_end = int(width * 0.5575)      # End of middle third
    
    print(f"  Store region: {left_start}-{right_end}, {bottom_start}-{bottom_end}")
    
    store_region = image[bottom_start:bottom_end, left_start:right_end]
    store_width = right_end - left_start
    store_height = bottom_end - bottom_start
    
    print(f"  Store region: {store_width}x{store_height}")
    
    # Save store region if debug mode
    if debug_mode:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        store_path = Path("debug_screenshots") / f"store_region_{timestamp}.png"
        store_path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(store_path), store_region)
        print(f"  🛒 Saved store region: {store_path}")
    
    # Split into 3 individual cards (assuming they're arranged horizontally)
    card_width = store_width // 3
    card_height = store_height
    
    print(f"  Card dimensions: {card_width}x{card_height}")
    
    card_images = []
    
    for i in range(3):
        # Calculate card position
        card_x = i * card_width
        card_y = 0
        
        # Extract individual card
        card_image = store_region[card_y:card_y + card_height, card_x:card_x + card_width]
        
        # Crop card to center region (Y: 10-90%, X: 20-80%)
        card_h, card_w = card_image.shape[:2]
        crop_y_start = int(card_h * 0.15)  # 10% from top
        crop_y_end = int(card_h * 0.7)    # 90% from top
        crop_x_start = int(card_w * 0.15)  # 20% from left
        crop_x_end = int(card_w * 0.9)    # 80% from left
        
        # Apply cropping
        cropped_card = card_image[crop_y_start:crop_y_end, crop_x_start:crop_x_end]
        
        print(f"  Card {i+1}: Original {card_w}x{card_h} -> Cropped {crop_x_end-crop_x_start}x{crop_y_end-crop_y_start}")
        
        # Save cropped card if debug mode
        if debug_mode:
            card_path = Path("debug_screenshots") / f"card_{i+1}.png"
            cv2.imwrite(str(card_path), cropped_card)
            print(f"  🃏 Saved cropped card {i+1}: {card_path}")
        
        # Return cropped card image
        card_images.append(cropped_card)
    
    return card_images

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Extract store region and individual cards from screenshot')
    parser.add_argument('--debug', action='store_true', 
                       help='Enable debug mode to save extracted regions and cards')
    parser.add_argument('--input', default='debug_screenshots/1.png', 
                       help='Input screenshot path (default: debug_screenshots/1.png)')
    args = parser.parse_args()
    
    print("=== Extract Store Region Debug Tool ===")
    print(f"Input: {args.input}")
    print(f"Debug mode: {'ON' if args.debug else 'OFF'}")
    print()
    
    # Extract store region and cards
    card_images = extract_store(args.input, args.debug)
    
    if card_images:
        print(f"\n✅ Successfully extracted {len(card_images)} cards")
        if args.debug:
            print("Debug images saved to 'debug_screenshots/' folder")
    else:
        print("\n❌ Failed to extract cards")
