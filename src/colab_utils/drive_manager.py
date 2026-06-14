"""
Google Drive Manager for Colab
Handles mounting, file operations, and project structure
"""

import os
import json
import shutil
from pathlib import Path
from google.colab import drive
import time


class DriveManager:
    """Manages Google Drive mounting and file operations"""
    
    def __init__(self, project_name="ETF_FORECASTER"):
        self.project_name = project_name
        self.drive_root = Path("/content/drive")
        self.project_root = self.drive_root / "MyDrive" / project_name
        self.mounted = False
    
    def mount_drive(self, max_retries=3):
        """Mount Drive with retry logic"""
        for attempt in range(max_retries):
            try:
                if not self.drive_root.exists():
                    drive.mount('/content/drive')
                self.mounted = True
                print(f"✓ Drive mounted: {self.project_root}")
                return True
            except Exception as e:
                print(f"Mount attempt {attempt+1} failed: {e}")
                time.sleep(5)
        return False
    
    def ensure_structure(self):
        """Create project directory structure"""
        dirs = [
            "code/src",
            "data/input",
            "data/output",
            "checkpoints",
            "cache/processed_tensors",
            "logs"
        ]
        for d in dirs:
            (self.project_root / d).mkdir(parents=True, exist_ok=True)
        print("✓ Drive structure ready")
    
    def get_path(self, relative_path):
        """Get absolute Drive path"""
        return self.project_root / relative_path
    
    def save_json(self, data, relative_path):
        """Save JSON to Drive"""
        path = self.get_path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_json(self, relative_path):
        """Load JSON from Drive"""
        path = self.get_path(relative_path)
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)
        return None
    
    def file_exists(self, relative_path):
        """Check if file exists on Drive"""
        return self.get_path(relative_path).exists()
