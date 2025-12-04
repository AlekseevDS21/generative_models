#!/usr/bin/env python3
"""
Скрипт для группировки микрофотографий по сериям на основе анализа содержимого.
Микрофотографии с брекетингом фокуса одного объекта должны быть сгруппированы в одну серию.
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

class FocusBracketingAnalyzer:
    def __init__(self, image_folder):
        """
        Инициализация анализатора брекетинга фокуса
        
        Args:
            image_folder (str): Путь к папке с изображениями
        """
        self.image_folder = Path(image_folder)
        self.features_cache = {}
        self.image_hashes = {}
        
    def calculate_image_hash(self, image_path):
        """
        Вычисляет хеш изображения для быстрого сравнения
        """
        try:
            img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None
            
            # Уменьшаем изображение для ускорения
            img_small = cv2.resize(img, (64, 64))
            
            # Вычисляем хеш
            hash_val = hashlib.md5(img_small.tobytes()).hexdigest()
            return hash_val
        except Exception as e:
            print(f"Ошибка при вычислении хеша для {image_path}: {e}")
            return None
    
    def extract_features(self, image_path):
        """
        Извлекает признаки изображения для сравнения
        """
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                return None
            
            # Конвертируем в оттенки серого
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Уменьшаем размер для ускорения обработки
            h, w = gray.shape
            scale_factor = min(512/h, 512/w, 1.0)
            new_h, new_w = int(h * scale_factor), int(w * scale_factor)
            gray_resized = cv2.resize(gray, (new_w, new_h))
            
            features = []
            
            # 1. Гистограмма интенсивностей (основные цвета/яркость)
            hist = cv2.calcHist([gray_resized], [0], None, [64], [0, 256])
            hist = hist.flatten() / hist.sum()  # Нормализация
            features.extend(hist)
            
            # 2. Текстурные признаки через LBP (упрощенно)
            # Вычисляем градиенты
            grad_x = cv2.Sobel(gray_resized, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray_resized, cv2.CV_64F, 0, 1, ksize=3)
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            # Статистики градиентов
            features.extend([
                np.mean(magnitude),
                np.std(magnitude),
                np.median(magnitude),
                np.percentile(magnitude, 25),
                np.percentile(magnitude, 75)
            ])
            
            # 3. Моменты изображения (форма объектов)
            moments = cv2.moments(gray_resized)
            moment_features = [
                moments['m00'],  # Площадь
                moments['m10'] / (moments['m00'] + 1e-7),  # Центр масс x
                moments['m01'] / (moments['m00'] + 1e-7),  # Центр масс y
                moments['mu20'] / (moments['m00'] + 1e-7),  # Центральные моменты
                moments['mu02'] / (moments['m00'] + 1e-7),
                moments['mu11'] / (moments['m00'] + 1e-7),
            ]
            features.extend(moment_features)
            
            # 4. Контуры и их характеристики
            edges = cv2.Canny(gray_resized, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Площади контуров
                areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 10]
                if areas:
                    features.extend([
                        len(areas),  # Количество контуров
                        np.mean(areas),  # Средняя площадь
                        np.std(areas) if len(areas) > 1 else 0,  # Разброс площадей
                        max(areas),  # Максимальная площадь
                    ])
                else:
                    features.extend([0, 0, 0, 0])
            else:
                features.extend([0, 0, 0, 0])
            
            # 5. Качество фокуса (резкость)
            # Используем вариацию Лапласиана
            laplacian_var = cv2.Laplacian(gray_resized, cv2.CV_64F).var()
            features.append(laplacian_var)
            
            # 6. Частотные характеристики (FFT)
            f_transform = np.fft.fft2(gray_resized)
            f_shift = np.fft.fftshift(f_transform)
            magnitude_spectrum = np.abs(f_shift)
            
            # Статистики спектра
            spectrum_mean = np.mean(magnitude_spectrum)
            spectrum_std = np.std(magnitude_spectrum)
            features.extend([spectrum_mean, spectrum_std])
            
            return np.array(features, dtype=np.float32)
            
        except Exception as e:
            print(f"Ошибка при извлечении признаков из {image_path}: {e}")
            return None
    
    def group_by_base_name(self, image_files):
        """
        Группирует файлы по базовому имени (без суффиксов _2, _3 и т.д.)
        """
        groups = defaultdict(list)
        
        for img_path in image_files:
            filename = img_path.stem
            
            # Убираем суффиксы типа _2, _3, _10 и т.д.
            import re
            base_name = re.sub(r'_\d+$', '', filename)
            groups[base_name].append(img_path)
        
        return groups
    
    def analyze_series_content(self, image_paths):
        """
        Анализирует содержимое серии изображений
        """
        if not image_paths:
            return None
            
        # Извлекаем признаки для всех изображений в группе
        features_list = []
        valid_paths = []
        
        for img_path in image_paths:
            features = self.extract_features(img_path)
            if features is not None:
                features_list.append(features)
                valid_paths.append(img_path)
        
        if len(features_list) < 2:
            return {
                'coherent': True,
                'confidence': 1.0 if len(features_list) == 1 else 0.0,
                'reason': 'single_image' if len(features_list) == 1 else 'no_valid_images',
                'size': len(valid_paths)
            }
        
        # Нормализуем признаки
        features_array = np.array(features_list)
        scaler = StandardScaler()
        features_normalized = scaler.fit_transform(features_array)
        
        # Вычисляем парные расстояния
        from scipy.spatial.distance import pdist
        distances = pdist(features_normalized, metric='euclidean')
        
        # Анализируем согласованность
        mean_distance = np.mean(distances)
        std_distance = np.std(distances)
        max_distance = np.max(distances)
        
        # Критерии для определения согласованности серии
        # Если максимальное расстояние значительно больше среднего, возможно это разные объекты
        threshold = mean_distance + 2 * std_distance
        coherent = max_distance <= threshold
        confidence = 1.0 - (max_distance / (threshold + 1e-7))
        confidence = max(0.0, min(1.0, confidence))
        
        return {
            'coherent': coherent,
            'confidence': confidence,
            'mean_distance': mean_distance,
            'std_distance': std_distance,
            'max_distance': max_distance,
            'threshold': threshold,
            'size': len(valid_paths)
        }
    
    def split_incoherent_groups(self, image_paths, min_cluster_size=2):
        """
        Разделяет неоднородную группу на подгруппы с помощью кластеризации
        """
        if len(image_paths) < 2:
            return [image_paths]
        
        # Извлекаем признаки
        features_list = []
        valid_paths = []
        
        for img_path in image_paths:
            features = self.extract_features(img_path)
            if features is not None:
                features_list.append(features)
                valid_paths.append(img_path)
        
        if len(features_list) < 2:
            return [valid_paths] if valid_paths else []
        
        # Нормализуем признаки
        features_array = np.array(features_list)
        scaler = StandardScaler()
        features_normalized = scaler.fit_transform(features_array)
        
        # Кластеризация DBSCAN
        # Параметры подбираем экспериментально
        eps = 0.5  # Расстояние между точками
        min_samples = max(2, min(min_cluster_size, len(features_list) // 3))
        
        clustering = DBSCAN(eps=eps, min_samples=min_samples)
        cluster_labels = clustering.fit_predict(features_normalized)
        
        # Группируем по кластерам
        clusters = defaultdict(list)
        for i, label in enumerate(cluster_labels):
            clusters[label].append(valid_paths[i])
        
        # Фильтруем шумовые точки (label = -1) и слишком маленькие кластеры
        result_clusters = []
        noise_images = []
        
        for label, paths in clusters.items():
            if label == -1:  # Шумовые точки
                noise_images.extend(paths)
            elif len(paths) >= min_cluster_size:
                result_clusters.append(paths)
            else:
                noise_images.extend(paths)
        
        # Шумовые изображения добавляем как отдельные серии
        for img_path in noise_images:
            result_clusters.append([img_path])
        
        return result_clusters if result_clusters else [valid_paths]
    
    def process_images(self):
        """
        Основная функция обработки всех изображений
        """
        print("Поиск изображений...")
        image_files = list(self.image_folder.glob("*.jpg"))
        print(f"Найдено {len(image_files)} изображений")
        
        if not image_files:
            print("Изображения не найдены!")
            return []
        
        # Сначала группируем по именам файлов
        print("Группировка по именам файлов...")
        name_groups = self.group_by_base_name(image_files)
        print(f"Найдено {len(name_groups)} групп по именам")
        
        # Анализируем каждую группу
        final_series = []
        series_id = 1
        
        print("Анализ содержимого групп...")
        for base_name, paths in tqdm(name_groups.items(), desc="Обработка групп"):
            # Анализируем согласованность группы
            analysis = self.analyze_series_content(paths)
            
            if analysis and analysis['coherent'] and analysis['confidence'] > 0.7:
                # Группа согласованная, сохраняем как есть
                for path in paths:
                    final_series.append({
                        'filename': path.name,
                        'series_id': series_id,
                        'base_name': base_name,
                        'confidence': analysis['confidence'],
                        'series_size': len(paths),
                        'coherent': True
                    })
                series_id += 1
            else:
                # Группа неоднородная, пытаемся разделить
                if len(paths) > 1:
                    subclusters = self.split_incoherent_groups(paths)
                    
                    for subcluster in subclusters:
                        if subcluster:  # Проверяем, что подкластер не пустой
                            for path in subcluster:
                                final_series.append({
                                    'filename': path.name,
                                    'series_id': series_id,
                                    'base_name': f"{base_name}_split_{series_id}",
                                    'confidence': 0.8,  # Средняя уверенность для разделенных групп
                                    'series_size': len(subcluster),
                                    'coherent': False
                                })
                            series_id += 1
                else:
                    # Одиночное изображение
                    for path in paths:
                        final_series.append({
                            'filename': path.name,
                            'series_id': series_id,
                            'base_name': base_name,
                            'confidence': 1.0,
                            'series_size': 1,
                            'coherent': True
                        })
                    series_id += 1
        
        return final_series
    
    def save_results(self, results, output_file="focus_series_results.csv"):
        """
        Сохраняет результаты в CSV файл
        """
        if not results:
            print("Нет результатов для сохранения!")
            return
        
        df = pd.DataFrame(results)
        
        # Сортируем по series_id и filename
        df = df.sort_values(['series_id', 'filename'])
        
        # Сохраняем CSV
        output_path = self.image_folder.parent / output_file
        df.to_csv(output_path, index=False, encoding='utf-8')
        
        print(f"Результаты сохранены в: {output_path}")
        print(f"Всего серий: {df['series_id'].nunique()}")
        print(f"Всего изображений: {len(df)}")
        
        # Статистика по размерам серий
        series_sizes = df.groupby('series_id').size()
        print(f"Средний размер серии: {series_sizes.mean():.1f}")
        print(f"Максимальный размер серии: {series_sizes.max()}")
        print(f"Количество одиночных изображений: {(series_sizes == 1).sum()}")
        
        return output_path

def main():
    """
    Главная функция
    """
    print("=== Анализатор брекетинга фокуса микрофотографий ===")
    
    # Путь к папке с изображениями
    image_folder = r"c:\Users\andre\homew1\512-full\512-full"
    
    if not os.path.exists(image_folder):
        print(f"Папка {image_folder} не найдена!")
        return
    
    # Создаем анализатор
    analyzer = FocusBracketingAnalyzer(image_folder)
    
    # Обрабатываем изображения
    start_time = time.time()
    results = analyzer.process_images()
    end_time = time.time()
    
    print(f"Обработка завершена за {end_time - start_time:.1f} секунд")
    
    # Сохраняем результаты
    if results:
        output_path = analyzer.save_results(results)
        print(f"Результаты записаны в файл: {output_path}")
    else:
        print("Не удалось получить результаты!")

if __name__ == "__main__":
    main()
