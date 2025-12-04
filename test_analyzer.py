#!/usr/bin/env python3
"""
Тестовая версия скрипта для проверки на небольшой выборке изображений
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import hashlib
import time
from collections import defaultdict
import matplotlib.pyplot as plt
from tqdm import tqdm

def test_small_sample():
    """Тестируем на небольшой выборке"""
    
    image_folder = Path(r"c:\Users\andre\homew1\512-full\512-full")
    
    # Берем первые 20 файлов для теста
    image_files = list(image_folder.glob("*.jpg"))[:20]
    
    print(f"Тестируем на {len(image_files)} изображениях:")
    for img in image_files:
        print(f"  - {img.name}")
    
    print("\nТест чтения изображений...")
    success_count = 0
    for img_path in image_files:
        try:
            img = cv2.imread(str(img_path))
            if img is not None:
                h, w, c = img.shape
                print(f"  ✓ {img_path.name}: {w}x{h}x{c}")
                success_count += 1
            else:
                print(f"  ✗ {img_path.name}: Не удалось загрузить")
        except Exception as e:
            print(f"  ✗ {img_path.name}: {e}")
    
    print(f"\nУспешно загружено: {success_count}/{len(image_files)} изображений")
    
    # Тест группировки по именам
    print("\nТест группировки по именам...")
    groups = defaultdict(list)
    
    for img_path in image_files:
        filename = img_path.stem
        
        # Убираем суффиксы типа _2, _3, _10 и т.д.
        import re
        base_name = re.sub(r'_\d+$', '', filename)
        groups[base_name].append(img_path)
    
    for base_name, paths in groups.items():
        print(f"  Группа '{base_name}': {len(paths)} файлов")
        for p in paths:
            print(f"    - {p.name}")
        print()
    
    print(f"Найдено {len(groups)} групп")
    return success_count > 0

if __name__ == "__main__":
    print("=== Тестирование анализатора ===")
    if test_small_sample():
        print("\n✓ Базовые функции работают. Можно запускать полный анализ.")
    else:
        print("\n✗ Есть проблемы с базовыми функциями!")
