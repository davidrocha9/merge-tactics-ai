"""
Merge Tactics AI Agent - Real-time Screen Card Detection
Reads screen in real-time and displays overlay of detected cards
"""

import cv2
import numpy as np
import os
import time
from pathlib import Path
import imagehash
from PIL import Image
import sys
from PyQt6.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton, 
                            QVBoxLayout, QHBoxLayout, QWidget, QFrame)
from PyQt6.QtCore import QTimer, QThread, pyqtSignal, Qt
from PyQt6.QtGui import QFont, QPalette, QColor, QPixmap, QScreen
from extract_store import extract_store

def load_card_templates(cards_dir="cards"):
    """Load all card templates from the cards directory"""
    templates = {}
    
    if not Path(cards_dir).exists():
        print(f"Cards directory '{cards_dir}' not found!")
        return templates
    
    print(f"Loading card templates from '{cards_dir}'...")
    
    # Get all image files
    card_files = list(Path(cards_dir).glob("*.png")) + list(Path(cards_dir).glob("*.jpg"))
    
    for card_file in card_files:
        try:
            # Load card image
            card_image = cv2.imread(str(card_file))
            if card_image is None:
                continue
            
            # Calculate hash for template matching
            pil_image = Image.fromarray(cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB))
            card_hash = str(imagehash.phash(pil_image))
            
            # Extract card name from filename
            card_name = card_file.stem.replace('-', ' ').replace('_', ' ').title()
            
            templates[card_hash] = {
                'name': card_name,
                'image': card_image,
                'file_path': str(card_file)
            }
            
        except Exception as e:
            print(f"  ✗ Error loading {card_file}: {e}")
    
    print(f"Loaded {len(templates)} card templates\n")
    return templates

def detect_cards_in_screenshot(image_path, templates):
    """Detect cards in a screenshot by comparing with templates"""
    print(f"Processing: {image_path}")
    
    # Load screenshot
    image = cv2.imread(image_path)
    if image is None:
        print(f"  ✗ Could not load image")
        return []
    
    height, width = image.shape[:2]
    print(f"  Image size: {width}x{height}")
    
    # Focus on bottom 20% where cards are typically displayed
    bottom_start = int(height * 0.87)
    left_start = int(width * 0.25)
    right_end = int(width * 0.75)
    
    card_region = image[bottom_start:height, left_start:right_end]
    
    print(f"  Analyzing card region: {right_end - left_start}x{height - bottom_start} (x: {left_start} to {right_end}, y: {bottom_start} to {height})")
    
    # Convert to grayscale and find contours
    gray = cv2.cvtColor(card_region, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  Found {len(contours)} total contours")
    
    detected_cards = []
    card_regions = []
    
    # Find potential card regions
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area > 100:  # Very relaxed area filter to see what we get
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h
            
            # Debug: print all significant contours
            if area > 500:
                print(f"    Contour {i}: {w}x{h} at ({x}, {y}) - area: {area:.0f}, aspect: {aspect_ratio:.2f}")
            
            # Check if this looks like a card
            if (500 < area < 25000 and 
                0.4 <= aspect_ratio <= 1.5 and 
                60 <= w <= 200 and 
                80 <= h <= 200):
                # Adjust y coordinate back to full image
                y += bottom_start
                card_regions.append((x, y, w, h))
                print(f"    ✓ Card region: {w}x{h} at ({x}, {y}) - area: {area:.0f}")
    
    print(f"  Found {len(card_regions)} potential card regions")
    
    # Match each region against templates
    for i, (x, y, w, h) in enumerate(card_regions):
        card_image = image[y:y+h, x:x+w]
        
        # Calculate hash for this card region
        pil_card = Image.fromarray(cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB))
        card_hash = str(imagehash.phash(pil_card))
        
        # Find best matching template
        best_match = None
        min_distance = float('inf')
        
        for template_hash, template_info in templates.items():
            distance = imagehash.hex_to_hash(card_hash) - imagehash.hex_to_hash(template_hash)
            
            if distance < min_distance and distance <= 5:  # Threshold for matching
                min_distance = distance
                best_match = template_info
        
        if best_match:
            confidence = max(0.0, 1.0 - (min_distance / 64.0))
            detected_cards.append({
                'name': best_match['name'],
                'position': (x, y, w, h),
                'confidence': confidence,
                'region_index': i
            })
            print(f"    Card {i+1}: {best_match['name']} (confidence: {confidence:.2f})")
        else:
            print(f"    Card {i+1}: Unknown card")
    
    return detected_cards

def compare_screenshot_with_templates(image_path, templates):
    """Compare screenshot with all templates and show probabilities"""
    print(f"Comparing {image_path} with all card templates...")
    
    # Load screenshot
    image = cv2.imread(image_path)
    if image is None:
        print(f"  ✗ Could not load image")
        return
    
    height, width = image.shape[:2]
    print(f"  Image size: {width}x{height}")
    
    # Focus on bottom 20% where cards are typically displayed
    bottom_start = int(height * 0.87)
    left_start = int(width * 0.25)
    right_end = int(width * 0.75)
    
    card_region = image[bottom_start:height, left_start:right_end]
    
    print(f"  Analyzing card region: {right_end - left_start}x{height - bottom_start} (x: {left_start} to {right_end}, y: {bottom_start} to {height})")
    
    # Convert to grayscale and find contours
    gray = cv2.cvtColor(card_region, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  Found {len(contours)} total contours")
    
    # Find potential card regions
    card_regions = []
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area > 100:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h
            
            # Debug: print all significant contours
            if area > 500:
                print(f"    Contour {i}: {w}x{h} at ({x}, {y}) - area: {area:.0f}, aspect: {aspect_ratio:.2f}")
            
            # Check if this looks like a card
            if (500 < area < 25000 and 
                0.4 <= aspect_ratio <= 1.5 and 
                60 <= w <= 200 and 
                80 <= h <= 200):
                # Adjust y coordinate back to full image
                y += bottom_start
                card_regions.append((x, y, w, h))
                print(f"    ✓ Card region: {w}x{h} at ({x}, {y}) - area: {area:.0f}")
    
    print(f"  Found {len(card_regions)} potential card regions")
    
    if not card_regions:
        print("  No card regions found. Let's try a different approach...")
        # Try using the entire card region as one big region
        card_regions = [(left_start, bottom_start, right_end - left_start, height - bottom_start)]
        print(f"  Using entire card region: {right_end - left_start}x{height - bottom_start}")
    
    # For each card region, compare with all templates
    for region_idx, (x, y, w, h) in enumerate(card_regions):
        print(f"\n--- Card Region {region_idx + 1} ({w}x{h}) ---")
        
        card_image = image[y:y+h, x:x+w]
        
        # Calculate hash for this card region
        pil_card = Image.fromarray(cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB))
        card_hash = str(imagehash.phash(pil_card))
        
        # Compare with all templates
        comparisons = []
        for template_hash, template_info in templates.items():
            distance = imagehash.hex_to_hash(card_hash) - imagehash.hex_to_hash(template_hash)
            confidence = max(0.0, 1.0 - (distance / 64.0))
            comparisons.append((template_info['name'], distance, confidence))
        
        # Sort by confidence (highest first)
        comparisons.sort(key=lambda x: x[2], reverse=True)
        
        print("Template comparison results:")
        for name, distance, confidence in comparisons:
            print(f"  {name}: distance={distance}, confidence={confidence:.3f}")

def compare_card_with_templates(card_image_path, templates, card_number):
    """Compare individual card with all card templates"""
    print(f"\n--- Card {card_number} Analysis ---")
    
    # Load the individual card
    card_image = cv2.imread(card_image_path)
    if card_image is None:
        print(f"  ✗ Could not load card image: {card_image_path}")
        return
    
    print(f"  Card size: {card_image.shape[1]}x{card_image.shape[0]}")
    
    # Calculate hash for the card
    pil_card = Image.fromarray(cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB))
    card_hash = str(imagehash.phash(pil_card))
    
    print(f"  Card hash: {card_hash}")
    
    # Compare with all templates
    comparisons = []
    for template_hash, template_info in templates.items():
        distance = imagehash.hex_to_hash(card_hash) - imagehash.hex_to_hash(template_hash)
        percentage = max(0.0, (1.0 - (distance / 64.0)) * 100)
        comparisons.append((template_info['name'], distance, percentage))
    
    # Sort by percentage (highest first)
    comparisons.sort(key=lambda x: x[2], reverse=True)
    
    print(f"\nTop 5 matches for Card {card_number}:")
    print("-" * 50)
    for i, (name, distance, percentage) in enumerate(comparisons[:5]):
        print(f"{i+1}. {name:20} | Distance: {distance:2d} | Match: {percentage:5.1f}%")
    
    return comparisons[0] if comparisons else None  # Return best match

class DetectionWorker(QThread):
    """Worker thread for card detection"""
    card_detected = pyqtSignal(list)
    
    def __init__(self, templates):
        super().__init__()
        self.templates = templates
        self.running = True
        
    def run(self):
        """Main detection loop"""
        frame_count = 0
        
        while self.running:
            try:
                # Capture screen using PyQt
                app = QApplication.instance()
                screen = app.primaryScreen()
                screenshot = screen.grabWindow(0)
                
                # Convert QPixmap to QImage, then to numpy array
                qimage = screenshot.toImage()
                width = qimage.width()
                height = qimage.height()
                
                # Convert QImage to numpy array
                ptr = qimage.bits()
                ptr.setsize(qimage.sizeInBytes())  # PyQt6 uses sizeInBytes() instead of byteCount()
                arr = np.array(ptr).reshape(height, width, 4)
                img = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
                
                frame_count += 1
                
                # Detect cards using extract_store
                detected_cards = self.detect_cards_from_screen(img, frame_count)
                
                # Only print when cards are detected
                if detected_cards:
                    print(f"Detected {len(detected_cards)} cards: {detected_cards}")
                
                self.card_detected.emit(detected_cards)
                
                self.msleep(500)  # Update every 500ms
                
            except Exception as e:
                print(f"Detection error: {e}")
                self.msleep(1000)
    
    def detect_cards_from_screen(self, screenshot, frame_count):
        """Detect cards from screen capture using extract_store"""
        # Save screenshot temporarily
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        temp_screenshot_path = f"temp_screenshot_{timestamp}.png"
        cv2.imwrite(temp_screenshot_path, screenshot)
        
        # Use extract_store to process the screenshot
        card_images = extract_store(temp_screenshot_path)
        
        detected_cards = []
        
        # Process each extracted card
        for i, card_image in enumerate(card_images):
            if card_image is not None:
                # Compare with templates
                best_match = self.compare_card_with_templates(card_image, i+1)
                if best_match:
                    detected_cards.append((i+1, best_match[0], best_match[2]))
                    print(f"Card {i+1} matched: {best_match[0]} ({best_match[2]:.1f}%)")
        
        # Clean up temporary screenshot
        if Path(temp_screenshot_path).exists():
            Path(temp_screenshot_path).unlink()
        
        return detected_cards
    
    def compare_card_with_templates(self, card_image, card_number):
        """Compare card with templates"""
        try:
            # Calculate hash for the card
            pil_card = Image.fromarray(cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB))
            card_hash = str(imagehash.phash(pil_card))
            
            # Compare with all templates
            best_match = None
            min_distance = float('inf')
            
            for template_hash, template_info in self.templates.items():
                distance = imagehash.hex_to_hash(card_hash) - imagehash.hex_to_hash(template_hash)
                if distance < min_distance and distance <= 10:  # Threshold for matching
                    min_distance = distance
                    best_match = template_info
            
            if best_match:
                percentage = max(0.0, (1.0 - (min_distance / 64.0)) * 100)
                return (best_match['name'], min_distance, percentage)
            
        except Exception as e:
            print(f"Card comparison error: {e}")
        
        return None
    
    def stop(self):
        """Stop the detection thread"""
        self.running = False
        self.quit()
        self.wait()

class CardOverlay(QMainWindow):
    """Real-time card detection overlay using PyQt"""
    
    def __init__(self, templates):
        super().__init__()
        self.templates = templates
        
        # Setup window
        self.setup_window()
        
        # Setup GUI
        self.setup_gui()
        
        # Start detection worker
        self.detection_worker = DetectionWorker(templates)
        self.detection_worker.card_detected.connect(self.update_display)
        self.detection_worker.start()
    
    def setup_window(self):
        """Setup the fullscreen transparent window"""
        # Set window flags for overlay
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool
        )
        
        # Set transparent background
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        
        # Get screen dimensions and set fullscreen
        screen = QApplication.primaryScreen()
        geometry = screen.availableGeometry()
        self.setGeometry(geometry)
        
        # Set window title
        self.setWindowTitle("Merge Tactics Card Detection")
    
    def setup_gui(self):
        """Setup the transparent fullscreen overlay GUI"""
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Create main layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # Create card display area (positioned in bottom area)
        card_widget = QWidget()
        card_widget.setStyleSheet("background-color: rgba(0, 0, 0, 150);")
        card_layout = QVBoxLayout(card_widget)
        
        # Position card widget in bottom area
        screen = QApplication.primaryScreen()
        geometry = screen.availableGeometry()
        card_widget.setFixedSize(400, 200)
        card_widget.move(int(geometry.width() * 0.2), int(geometry.height() * 0.85))
        
        # Card labels
        self.card_labels = []
        for i in range(3):
            card_label = QLabel(f"Card {i+1}: Unknown")
            card_label.setStyleSheet("""
                QLabel {
                    color: white;
                    font-size: 16px;
                    font-weight: bold;
                    background-color: transparent;
                    padding: 5px;
                }
            """)
            card_layout.addWidget(card_label)
            self.card_labels.append(card_label)
        
        # Quit button (positioned in top-right corner)
        self.quit_button = QPushButton("Quit Overlay")
        self.quit_button.setStyleSheet("""
            QPushButton {
                background-color: red;
                color: white;
                font-size: 12px;
                font-weight: bold;
                border: 2px solid darkred;
                border-radius: 5px;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: darkred;
            }
        """)
        self.quit_button.clicked.connect(self.quit_app)
        self.quit_button.setFixedSize(120, 40)
        self.quit_button.move(int(geometry.width() * 0.85), int(geometry.height() * 0.05))
        
        # Add widgets to main layout
        main_layout.addWidget(card_widget)
        main_layout.addWidget(self.quit_button)
    
    def quit_app(self):
        """Quit application"""
        print("Quitting overlay...")
        self.detection_worker.stop()
        self.close()
        QApplication.quit()
    
    def update_display(self, detected_cards):
        """Update the GUI display with detected cards"""
        # Clear previous results
        for label in self.card_labels:
            label.setText("Unknown")
            label.setStyleSheet("""
                QLabel {
                    color: white;
                    font-size: 16px;
                    font-weight: bold;
                    background-color: transparent;
                    padding: 5px;
                }
            """)
        
        # Update with new results
        for card_num, card_name, percentage in detected_cards:
            if card_num <= 3:
                color = "lime" if percentage > 60 else "yellow" if percentage > 40 else "red"
                text = f"Card {card_num}: {card_name} ({percentage:.1f}%)"
                self.card_labels[card_num-1].setText(text)
                self.card_labels[card_num-1].setStyleSheet(f"""
                    QLabel {{
                        color: {color};
                        font-size: 16px;
                        font-weight: bold;
                        background-color: transparent;
                        padding: 5px;
                    }}
                """)
    
    def keyPressEvent(self, event):
        """Handle keyboard events"""
        if event.key() == Qt.Key.Key_Escape:
            self.quit_app()
        else:
            super().keyPressEvent(event)
    
    def closeEvent(self, event):
        """Handle window close event"""
        print("Closing overlay...")
        self.detection_worker.stop()
        event.accept()

def main():
    """Main function"""
    print("=== Merge Tactics Real-time Card Detection ===\n")
    
    # Load card templates
    print("Loading card templates...")
    templates = load_card_templates()
    
    if not templates:
        print("No card templates loaded. Exiting.")
        return
    
    print(f"Loaded {len(templates)} card templates")
    print("\nStarting real-time overlay...")
    print("The overlay will start automatically. Use 'Quit Overlay' button or ESC to exit.")
    
    # Create PyQt application
    app = QApplication(sys.argv)
    
    # Create and show overlay
    overlay = CardOverlay(templates)
    overlay.show()
    
    try:
        # Run the application
        exit_code = app.exec()
        print("Application exited with code:", exit_code)
        return exit_code
    except KeyboardInterrupt:
        print("Application interrupted by user")
        overlay.quit_app()
        return 0
    except Exception as e:
        print(f"Application error: {e}")
        return 1

if __name__ == "__main__":
    main()
