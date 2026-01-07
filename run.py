#!/usr/bin/env python3
"""
Quick run script for dataset building.

Usage:
    python run.py                    # Process both wiki and wikinews
    python run.py --wiki-only        # Process only Wikipedia
    python run.py --news-only        # Process only Wikinews
    python run.py --workers 4        # Use 4 workers
    python run.py --min-length 512   # Minimum 512 bytes per article
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_builder import main

if __name__ == '__main__':
    main()
