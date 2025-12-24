import os
import cv2
import mediapipe as mp
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.utils import shuffle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import pickle
import re
from pathlib import Path


class FileNameProcessor:
    """Класс для обработки имен файлов"""

    @staticmethod
    def transliterate_filename(filename):
        """Транслитерация кириллицы в латиницу"""
        translit_dict = {
            'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'yo',
            'ж': 'zh', 'з': 'z', 'и': 'i', 'й': 'y', 'к': 'k', 'л': 'l', 'м': 'm',
            'н': 'n', 'о': 'o', 'п': 'p', 'р': 'r', 'с': 's', 'т': 't', 'у': 'u',
            'ф': 'f', 'х': 'h', 'ц': 'ts', 'ч': 'ch', 'ш': 'sh', 'щ': 'sch',
            'ъ': '', 'ы': 'y', 'ь': '', 'э': 'e', 'ю': 'yu', 'я': 'ya',
            'А': 'A', 'Б': 'B', 'В': 'V', 'Г': 'G', 'Д': 'D', 'Е': 'E', 'Ё': 'Yo',
            'Ж': 'Zh', 'З': 'Z', 'И': 'I', 'Й': 'Y', 'К': 'K', 'Л': 'L', 'М': 'M',
            'Н': 'N', 'О': 'O', 'П': 'P', 'Р': 'R', 'С': 'S', 'Т': 'T', 'У': 'U',
            'Ф': 'F', 'Х': 'H', 'Ц': 'Ts', 'Ч': 'Ch', 'Ш': 'Sh', 'Щ': 'Sch',
            'Ъ': '', 'Ы': 'Y', 'Ь': '', 'Э': 'E', 'Ю': 'Yu', 'Я': 'Ya'
        }

        # Транслитерация
        transliterated = ''
        for char in filename:
            if char in translit_dict:
                transliterated += translit_dict[char]
            else:
                transliterated += char

        return transliterated

    @staticmethod
    def clean_filename(filename):
        """Очистка имени файла от пробелов и специальных символов"""
        # Удаляем пробелы и заменяем на подчеркивания
        cleaned = filename.replace(' ', '_').replace('-', '_')

        # Удаляем все символы, кроме букв, цифр, подчеркиваний и точек
        cleaned = re.sub(r'[^\w\.]', '', cleaned)

        # Удаляем множественные подчеркивания
        cleaned = re.sub(r'_+', '_', cleaned)

        # Убеждаемся, что расширение в нижнем регистре
        name, ext = os.path.splitext(cleaned)
        cleaned = name + ext.lower()

        return cleaned

    @staticmethod
    def process_filename(filename):
        """Полная обработка имени файла: транслитерация + очистка"""
        # Сначала транслитерация
        transliterated = FileNameProcessor.transliterate_filename(filename)

        # Затем очистка
        cleaned = FileNameProcessor.clean_filename(transliterated)

        return cleaned

    @staticmethod
    def safe_rename_file(old_path, new_filename):
        """Безопасное переименование файла с обработкой конфликтов"""
        directory = os.path.dirname(old_path)
        new_path = os.path.join(directory, new_filename)

        # Если файл с таким именем уже существует, добавляем номер
        counter = 1
        base_name, ext = os.path.splitext(new_filename)
        while os.path.exists(new_path):
            new_filename = f"{base_name}_{counter}{ext}"
            new_path = os.path.join(directory, new_filename)
            counter += 1

        try:
            os.rename(old_path, new_path)
            return new_path, True
        except Exception as e:
            print(f"Ошибка при переименовании {old_path}: {e}")
            return old_path, False


class PersonalityClassifier:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        self.knn_classifier = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.file_processor = FileNameProcessor()
        self.feature_names = []

    def preprocess_dataset_filenames(self, extroverts_folder, introverts_folder):
        """Предварительная обработка имен файлов в датасете"""
        print("Начинаем предварительную обработку имен файлов...")

        def process_folder(folder_path, folder_type):
            folder = Path(folder_path)
            if not folder.exists():
                print(f"❌ Папка {folder_type} не существует: {folder_path}")
                return 0

            renamed_count = 0
            for file_path in folder.iterdir():
                if file_path.is_file() and file_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    old_name = file_path.name
                    new_name = self.file_processor.process_filename(old_name)

                    if old_name != new_name:
                        new_path, success = self.file_processor.safe_rename_file(str(file_path), new_name)
                        if success:
                            print(f"✓ Переименован {folder_type}: {old_name} -> {new_name}")
                            renamed_count += 1
                        else:
                            print(f"✗ Ошибка переименования: {old_name}")

            return renamed_count

        # Обрабатываем обе папки
        extroverts_renamed = process_folder(extroverts_folder, "экстраверты")
        introverts_renamed = process_folder(introverts_folder, "интроверты")

        print(f"\nИтоги переименования:")
        print(f"Экстраверты: {extroverts_renamed} файлов переименовано")
        print(f"Интроверты: {introverts_renamed} файлов переименовано")
        print(f"Всего: {extroverts_renamed + introverts_renamed} файлов обработано")

        return extroverts_renamed + introverts_renamed

    def extract_facial_features(self, image_path):
        """Извлечение физиогномических признаков с помощью MediaPipe"""

        # Проверяем существование файла
        if not os.path.exists(image_path):
            print(f"Файл не существует: {image_path}")
            return None

        # Пробуем разные кодировки для чтения файла
        image = cv2.imread(image_path)
        if image is None:
            # Пробуем прочитать как unicode
            try:
                image_path_encoded = image_path.encode('utf-8')
                image = cv2.imread(image_path_encoded)
            except:
                pass

        if image is None:
            print(f"Не удалось прочитать изображение: {image_path}")
            return None

        # Проверяем размер изображения
        if image.size == 0:
            print(f"Пустое изображение: {image_path}")
            return None

        image = cv2.imread(image_path)
        if image is None:
            return None

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark

        # Извлечение ключевых точек лица
        features = []
        feature_names = []

        # 1. Расстояния между ключевыми точками (пропорции лица)
        def calculate_distance(point1, point2):
            return np.sqrt((point1.x - point2.x) ** 2 + (point1.y - point2.y) ** 2 + (point1.z - point2.z) ** 2)

        # Основные пропорции лица
        # Ширина лица (между висками)
        face_width = calculate_distance(landmarks[454], landmarks[234])
        #features.append(face_width)

        # расстояние от середины переносицы до середины верхней губы
        distance_perenositsa_upper_lip = calculate_distance(landmarks[8], landmarks[0])
        # Высота лица (лоб-подбородок)
        face_height = calculate_distance(landmarks[10], landmarks[152])
        #features.append(face_height)
        # длина носа
        nose_height = calculate_distance(landmarks[8], landmarks[1])
        #относительная длина носа
        nose_height_ratio = distance_perenositsa_upper_lip / nose_height
        features.append(nose_height_ratio)

        # Ширина носа
        nose_width = calculate_distance(landmarks[48], landmarks[278])
        #features.append(nose_width)
        # ширина переносицы
        perenositsa_width = calculate_distance(landmarks[193], landmarks[417])
        #отношение ширины переносицы к ширине носа
        nose_width_ratio = nose_width / perenositsa_width
        features.append(nose_width_ratio)

        # Расстояние между глазами
        eye_distance = calculate_distance(landmarks[473], landmarks[468])
        #features.append(eye_distance)

        # Ширина рта
        mouth_width = calculate_distance(landmarks[61], landmarks[291])
        #features.append(mouth_width)

        # Ширина рта относительно расстояния между глазами
        mouth_width_ratio = eye_distance / mouth_width
        features.append(mouth_width_ratio)

        # Высота верхней губы
        upper_lip_height = calculate_distance(landmarks[0], landmarks[13])
        # Высота нижней губы
        lower_lip_height = calculate_distance(landmarks[14], landmarks[17])
        #Высота верхней относительно нижней
        upper_lip_height_ratio = eye_distance / upper_lip_height
        features.append(upper_lip_height_ratio)

        feature_names.extend([
            'nose_height_ratio', 'nose_width_ratio', 'mouth_width_ratio',
            'upper_lip_height_ratio'
        ])


        if not self.feature_names:
            self.feature_names = feature_names

        return np.array(features)

    def load_dataset(self, extroverts_folder, introverts_folder):
        """Загрузка и обработка датасета"""
        features = []
        labels = []

        # Обработка фотографий экстравертов
        print("Обработка фотографий экстравертов...")
        for filename in os.listdir(extroverts_folder):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                filepath = os.path.join(extroverts_folder, filename)
                feature_vector = self.extract_facial_features(filepath)

                if feature_vector is not None:
                    features.append(feature_vector)
                    labels.append(1)  # 1 для экстравертов

        # Обработка фотографий интровертов
        print("Обработка фотографий интровертов...")
        for filename in os.listdir(introverts_folder):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                filepath = os.path.join(introverts_folder, filename)
                feature_vector = self.extract_facial_features(filepath)

                if feature_vector is not None:
                    features.append(feature_vector)
                    labels.append(0)  # 0 для интровертов

        return np.array(features), np.array(labels)

    def train(self, extroverts_folder, introverts_folder, n_neighbors=5, preprocess_filenames=True):
        """Обучение KNN классификатора"""

        # Предварительная обработка имен файлов
        if preprocess_filenames:
            print("=== ПРЕДВАРИТЕЛЬНАЯ ОБРАБОТКА ИМЕН ФАЙЛОВ ===")
            renamed_count = self.preprocess_dataset_filenames(extroverts_folder, introverts_folder)
            if renamed_count > 0:
                print("Переименование завершено. Перезапустите обучение.")
                return None
            print("Все имена файлов уже в правильном формате.")
        print("Загрузка и обработка данных...")

        X, y = self.load_dataset(extroverts_folder, introverts_folder)

        X, y = shuffle(X, y, random_state=42)

        if len(X) == 0:
            raise ValueError("Не удалось извлечь признаки ни из одного изображения")

        print(f"Успешно обработано {len(X)} изображений")
        print(f"Экстраверты: {np.sum(y == 1)}, Интроверты: {np.sum(y == 0)}")

        # Разделение на обучающую и тестовую выборки
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Масштабирование признаков
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Обучение KNN классификатора
        print("Обучение KNN классификатора...")
        self.knn_classifier = KNeighborsClassifier(n_neighbors=n_neighbors)
        self.knn_classifier.fit(X_train_scaled, y_train)

        # Оценка качества
        y_pred = self.knn_classifier.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"Точность модели: {accuracy:.4f}")
        print("\nОтчет классификации:")
        print(classification_report(y_test, y_pred, target_names=['Интроверт', 'Экстраверт']))

        self.is_trained = True

        # Возвращаем ВСЕ необходимые данные для визуализации
        return {
            'accuracy': accuracy,
            'X_train': X_train, 'X_test': X_test,
            'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled,  # Добавлено!
            'y_train': y_train, 'y_test': y_test,
            'y_pred': y_pred
        }

    def visualize_classification(self, results, method='pca'):
        """
        Визуализация разбиения на классы
        method: 'detailed', 'pca', 'tsne', 'feature_importance', 'all'
        """
        if not self.is_trained:
            raise ValueError("Модель не обучена.")

        X_combined = np.vstack([results['X_train_scaled'], results['X_test_scaled']])
        y_combined = np.hstack([results['y_train'], results['y_test']])
        set_type = np.array(['train'] * len(results['y_train']) + ['test'] * len(results['y_test']))

        # Создаем фигуру для визуализации
        if method in ['detailed', 'all']:
            self.create_detailed_visualization(results)
        if method in ['pca', 'all']:
            self._plot_pca(X_combined, y_combined, set_type)

        if method in ['tsne', 'all']:
            self._plot_tsne(X_combined, y_combined, set_type)

        if method in ['feature_importance', 'all']:
            self._plot_feature_importance(results)

        if method in ['confusion_matrix', 'all']:
            self._plot_confusion_matrix(results)

    def _plot_pca(self, X, y, set_type):
        """Визуализация с помощью PCA"""
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # По классам
        for label, color, name in [(0, 'blue', 'Интроверт'), (1, 'red', 'Экстраверт')]:
            mask = y == label
            ax1.scatter(X_pca[mask, 0], X_pca[mask, 1],
                        c=color, label=name, alpha=0.7, s=50)

        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        ax1.set_title('PCA - Разделение по классам')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # По train/test
        for stype, color, marker in [('train', 'green', 'o'), ('test', 'orange', 's')]:
            mask = set_type == stype
            ax2.scatter(X_pca[mask, 0], X_pca[mask, 1],
                        c=color, label=stype, alpha=0.7, s=50, marker=marker)

        ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        ax2.set_title('PCA - Train/Test разделение')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        print(f"Объясненная дисперсия PCA: {pca.explained_variance_ratio_.sum():.2%}")

    def _plot_tsne(self, X, y, set_type):
        """Визуализация с помощью t-SNE"""
        # Используем подвыборку для t-SNE если данных много
        if len(X) > 1000:
            indices = np.random.choice(len(X), 1000, replace=False)
            X_tsne = X[indices]
            y_tsne = y[indices]
            set_type_tsne = set_type[indices]
        else:
            X_tsne = X
            y_tsne = y
            set_type_tsne = set_type

        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X_tsne) - 1))
        X_tsne_emb = tsne.fit_transform(X_tsne)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # По классам
        for label, color, name in [(0, 'blue', 'Интроверт'), (1, 'red', 'Экстраверт')]:
            mask = y_tsne == label
            ax1.scatter(X_tsne_emb[mask, 0], X_tsne_emb[mask, 1],
                        c=color, label=name, alpha=0.7, s=50)

        ax1.set_xlabel('t-SNE 1')
        ax1.set_ylabel('t-SNE 2')
        ax1.set_title('t-SNE - Разделение по классам')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # По train/test
        for stype, color, marker in [('train', 'green', 'o'), ('test', 'orange', 's')]:
            mask = set_type_tsne == stype
            ax2.scatter(X_tsne_emb[mask, 0], X_tsne_emb[mask, 1],
                        c=color, label=stype, alpha=0.7, s=50, marker=marker)

        ax2.set_xlabel('t-SNE 1')
        ax2.set_ylabel('t-SNE 2')
        ax2.set_title('t-SNE - Train/Test разделение')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def _plot_feature_importance(self, results):
        """Визуализация важности признаков"""
        # Используем абсолютные значения весов из KNN (расстояния)
        if hasattr(self.knn_classifier, '_fit_X'):
            # Анализ распределения признаков по классам
            feature_importance = np.zeros(len(self.feature_names))

            for i, feature_idx in enumerate(range(len(self.feature_names))):
                # Простая мера важности: разность средних между классами
                extrovert_mean = np.mean(results['X_train_scaled'][results['y_train'] == 1, feature_idx])
                introvert_mean = np.mean(results['X_train_scaled'][results['y_train'] == 0, feature_idx])
                feature_importance[i] = abs(extrovert_mean - introvert_mean)

            # Нормализуем важность
            feature_importance = feature_importance / np.max(feature_importance)

            # Сортируем по важности
            indices = np.argsort(feature_importance)[-4:]  # Топ признаков
            sorted_names = [self.feature_names[i] for i in indices]
            sorted_importance = feature_importance[indices]

            plt.figure(figsize=(10, 8))
            bars = plt.barh(range(len(sorted_names)), sorted_importance)
            plt.yticks(range(len(sorted_names)), sorted_names)
            plt.xlabel('Важность признака (нормализованная)')
            plt.title('Важность признаков')
            plt.grid(True, alpha=0.3, axis='x')

            # Добавляем значения на бары
            for bar, value in zip(bars, sorted_importance):
                plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                         f'{value:.3f}', ha='left', va='center')

            plt.tight_layout()
            plt.show()

    def _plot_confusion_matrix(self, results):
        """Матрица ошибок"""
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(results['y_test'], results['y_pred'])

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Интроверт', 'Экстраверт'],
                    yticklabels=['Интроверт', 'Экстраверт'])
        plt.title('Матрица ошибок')
        plt.ylabel('Истинные значения')
        plt.xlabel('Предсказанные значения')
        plt.show()

    def create_interactive_plot(self, results):
        """Интерактивная визуализация с Plotly"""
        pca = PCA(n_components=2)
        X_combined = np.vstack([results['X_train_scaled'], results['X_test_scaled']])
        y_combined = np.hstack([results['y_train'], results['y_test']])
        set_type = np.array(['train'] * len(results['y_train']) + ['test'] * len(results['y_test']))

        X_pca = pca.fit_transform(X_combined)

        # Создаем DataFrame для Plotly
        df = pd.DataFrame({
            'PC1': X_pca[:, 0],
            'PC2': X_pca[:, 1],
            'Класс': ['Экстраверт' if y == 1 else 'Интроверт' for y in y_combined],
            'Тип_выборки': set_type,
        })

        fig = px.scatter(df, x='PC1', y='PC2', color='Класс',
                         symbol='Тип_выборки',
                         title='Интерактивная визуализация PCA',
                         color_discrete_map={'Интроверт': 'blue', 'Экстраверт': 'red'})

        fig.show()

    def create_detailed_visualization(self, results):
        """Детальная визуализация со всеми типами точек в легенде"""
        try:
            X_test = results.get('X_test_scaled', results.get('X_test'))
            y_test = results.get('y_test')
            y_pred = results.get('y_pred')

            if X_test is None or y_test is None:
                print("Недостаточно данных для визуализации")
                return

            # PCA преобразование
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_test)

            # Создаем фигуру с двумя субплогами
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

            # 1. Визуализация по типам классификации
            # Подготовка данных для первого графика
            categories = {
                'correct_introvert': {'x': [], 'y': [], 'color': 'blue', 'marker': 'o', 'label': 'Интроверт ✓'},
                'correct_extrovert': {'x': [], 'y': [], 'color': 'green', 'marker': 'o', 'label': 'Экстраверт ✓'},
                'false_positive': {'x': [], 'y': [], 'color': 'orange', 'marker': '^',
                                   'label': 'Интроверт → Экстраверт ✗'},
                'false_negative': {'x': [], 'y': [], 'color': 'purple', 'marker': 'v',
                                   'label': 'Экстраверт → Интроверт ✗'}
            }

            # Заполняем категории
            for i in range(len(y_test)):
                x, y = X_pca[i, 0], X_pca[i, 1]

                if y_test[i] == y_pred[i]:  # Правильно
                    if y_test[i] == 0:  # Интроверт
                        categories['correct_introvert']['x'].append(x)
                        categories['correct_introvert']['y'].append(y)
                    else:  # Экстраверт
                        categories['correct_extrovert']['x'].append(x)
                        categories['correct_extrovert']['y'].append(y)
                else:  # Неправильно
                    if y_test[i] == 0:  # False Positive
                        categories['false_positive']['x'].append(x)
                        categories['false_positive']['y'].append(y)
                    else:  # False Negative
                        categories['false_negative']['x'].append(x)
                        categories['false_negative']['y'].append(y)

            # Рисуем все категории на первом графике
            for cat_name, cat_data in categories.items():
                if cat_data['x']:  # Если есть точки в категории
                    ax1.scatter(cat_data['x'], cat_data['y'],
                                c=cat_data['color'],
                                marker=cat_data['marker'],
                                label=cat_data['label'],
                                alpha=0.7,
                                s=70,
                                edgecolors='black' if 'correct' in cat_name else None,
                                linewidth=0.5 if 'correct' in cat_name else None)

            ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
            ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
            ax1.set_title('Результаты классификации с детализацией ошибок')
            ax1.legend(loc='best')
            ax1.grid(True, alpha=0.3)

            # 2. Визуализация распределения по классам
            # Подготовка данных для второго графика
            introvert_points = {'x': [], 'y': []}
            extrovert_points = {'x': [], 'y': []}

            for i in range(len(y_test)):
                x, y = X_pca[i, 0], X_pca[i, 1]
                if y_test[i] == 0:
                    introvert_points['x'].append(x)
                    introvert_points['y'].append(y)
                else:
                    extrovert_points['x'].append(x)
                    extrovert_points['y'].append(y)

            # Рисуем распределение по истинным классам
            if introvert_points['x']:
                ax2.scatter(introvert_points['x'], introvert_points['y'],
                            c='blue', marker='o',
                            label='Истинные интроверты',
                            alpha=0.5, s=50)

            if extrovert_points['x']:
                ax2.scatter(extrovert_points['x'], extrovert_points['y'],
                            c='red', marker='s',
                            label='Истинные экстраверты',
                            alpha=0.5, s=50)

            # Выделяем центроиды
            if introvert_points['x']:
                centroid_x = np.mean(introvert_points['x'])
                centroid_y = np.mean(introvert_points['y'])
                ax2.scatter([centroid_x], [centroid_y],
                            c='blue', marker='*',
                            s=200, label='Центр интровертов',
                            edgecolors='black', linewidth=1.5)

            if extrovert_points['x']:
                centroid_x = np.mean(extrovert_points['x'])
                centroid_y = np.mean(extrovert_points['y'])
                ax2.scatter([centroid_x], [centroid_y],
                            c='red', marker='*',
                            s=200, label='Центр экстравертов',
                            edgecolors='black', linewidth=1.5)

            ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
            ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
            ax2.set_title('Распределение по истинным классам')
            ax2.legend(loc='best')
            ax2.grid(True, alpha=0.3)

            # Добавляем общую статистику
            accuracy = accuracy_score(y_test, y_pred) if y_pred is not None else 0
            stats_text = f'Точность: {accuracy:.2%}\n'
            stats_text += f'Всего точек: {len(y_test)}\n'

            # Подсчет ошибок
            fp = len(categories['false_positive']['x'])
            fn = len(categories['false_negative']['x'])
            stats_text += f'False Positive: {fp}\n'
            stats_text += f'False Negative: {fn}'

            fig.suptitle(f'Анализ классификации', fontsize=16, y=1.02)
            #fig.text(0.5, -0.02, stats_text, ha='center', fontsize=10,
                     #bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

            plt.tight_layout()
            plt.show()

            # Выводим подробную статистику в консоль
            self._print_detailed_statistics(results)

        except Exception as e:
            print(f"Ошибка в детальной визуализации: {e}")
            import traceback
            traceback.print_exc()

    def _print_detailed_statistics(self, results):
        """Вывод детальной статистики"""
        y_test = results.get('y_test')
        y_pred = results.get('y_pred')

        if y_test is None or y_pred is None:
            return

        # Расчет метрик
        accuracy = accuracy_score(y_test, y_pred)

        # Подсчет по категориям
        categories = {
            'correct_introvert': 0,
            'correct_extrovert': 0,
            'false_positive': 0,  # Интроверт предсказан как экстраверт
            'false_negative': 0  # Экстраверт предсказан как интроверт
        }

        for true, pred in zip(y_test, y_pred):
            if true == pred:  # Правильно
                if true == 0:
                    categories['correct_introvert'] += 1
                else:
                    categories['correct_extrovert'] += 1
            else:  # Неправильно
                if true == 0:
                    categories['false_positive'] += 1
                else:
                    categories['false_negative'] += 1

        print("\n" + "=" * 50)
        print("ДЕТАЛЬНАЯ СТАТИСТИКА КЛАССИФИКАЦИИ")
        print("=" * 50)
        print(f"Общая точность: {accuracy:.2%}")
        print(f"\nРаспределение результатов:")
        print(f"  Правильные интроверты: {categories['correct_introvert']}")
        print(f"  Правильные экстраверты: {categories['correct_extrovert']}")
        print(f"  False Positive (интроверт→экстраверт): {categories['false_positive']}")
        print(f"  False Negative (экстраверт→интроверт): {categories['false_negative']}")

        # Процентные соотношения
        total = len(y_test)
        print(f"\nПроцентное соотношение:")
        print(f"  Доля правильных: {(categories['correct_introvert'] + categories['correct_extrovert']) / total:.1%}")
        print(f"  Доля ошибок: {(categories['false_positive'] + categories['false_negative']) / total:.1%}")

        if categories['false_positive'] + categories['false_negative'] > 0:
            print(f"\nАнализ ошибок:")
            print(
                f"  Доля FP от всех ошибок: {categories['false_positive'] / (categories['false_positive'] + categories['false_negative']):.1%}")
            print(
                f"  Доля FN от всех ошибок: {categories['false_negative'] / (categories['false_positive'] + categories['false_negative']):.1%}")

    def predict(self, image_path, image_path_2, image_path_3):
        """Предсказание для нового изображения"""
        if not self.is_trained:
            raise ValueError("Модель не обучена. Сначала вызовите метод train().")

        features_1 = self.extract_facial_features(image_path)
        if features_1 is None:
            return None
        features_2 = self.extract_facial_features(image_path_2)
        if features_2 is None:
            return None
        features_3 = self.extract_facial_features(image_path_3)
        if features_3 is None:
            return None

        features = np.mean([features_1, features_2, features_3], axis=0)

        features_scaled = self.scaler.transform([features])
        prediction = self.knn_classifier.predict(features_scaled)[0]
        probability = self.knn_classifier.predict_proba(features_scaled)[0]

        return {
            'prediction': 'Экстраверт' if prediction == 1 else 'Интроверт',
            'confidence': probability[prediction],
            'probabilities': {
                'Интроверт': probability[0],
                'Экстраверт': probability[1]
            }
        }

    def predict_1(self, image_path):
        """Предсказание для нового изображения"""
        if not self.is_trained:
            raise ValueError("Модель не обучена. Сначала вызовите метод train().")

        features = self.extract_facial_features(image_path)
        if features is None:
            return None

        features_scaled = self.scaler.transform([features])
        prediction = self.knn_classifier.predict(features_scaled)[0]
        probability = self.knn_classifier.predict_proba(features_scaled)[0]

        return {
            'prediction': 'Экстраверт' if prediction == 1 else 'Интроверт',
            'confidence': probability[prediction],
            'probabilities': {
                'Интроверт': probability[0],
                'Экстраверт': probability[1]
            }
        }

    def save_model(self, filepath):
        """Сохранение обученной модели"""
        if not self.is_trained:
            raise ValueError("Модель не обучена.")

        with open(filepath, 'wb') as f:
            pickle.dump({
                'classifier': self.knn_classifier,
                'scaler': self.scaler,
                'is_trained': self.is_trained
            }, f)
        print(f"Модель сохранена в {filepath}")

    def load_model(self, filepath):
        """Загрузка обученной модели"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.knn_classifier = model_data['classifier']
        self.scaler = model_data['scaler']
        self.is_trained = model_data['is_trained']
        print(f"Модель загружена из {filepath}")


def main():
    # Инициализация классификатора
    classifier = PersonalityClassifier()

    # Пути к папкам с фотографиями
    extroverts_folder = "C:\\Users\\alex\\PycharmProjects\\PersonalityClassifier\\DATASET\\extroverts_1"  # Замените на реальный путь
    introverts_folder = "C:\\Users\\alex\\PycharmProjects\\PersonalityClassifier\\DATASET\\introverts_1"  # Замените на реальный путь

    try:
        # Обучение модели
        #results = classifier.train(extroverts_folder, introverts_folder, n_neighbors=7)

        # Визуализация результатов
        #print("\nВизуализация разбиения на классы...")
        #classifier.visualize_classification(results, method='all')

        # Интерактивная визуализация (требуется plotly)
        #try:
            #classifier.create_interactive_plot(results)
        #except ImportError:
            #print("Plotly не установлен. Пропускаем интерактивную визуализацию.")

        # Сохранение модели
        #classifier.save_model("personality_classifier.pkl")

        classifier.load_model("C:\\Users\\alex\\PycharmProjects\\PersonalityClassifier\\personality_classifier.pkl")

        # Пример предсказания для нового изображения
        test_image_1 = "C:\\Users\\alex\\PycharmProjects\\PersonalityClassifier\\face1.jpg"
        test_image_2 = "C:\\Users\\alex\\PycharmProjects\\PersonalityClassifier\\face2.jpg"
        test_image_3 = "C:\\Users\\alex\\PycharmProjects\\PersonalityClassifier\\face3.jpg"
        # Замените на реальный путь
        if os.path.exists(test_image_1) and os.path.exists(test_image_2) and os.path.exists(test_image_3):
            prediction = classifier.predict_1(test_image_2)
            if prediction:
                print(f"\nПредсказание по 1 фото:")
                print(f"Результат: {prediction['prediction']}")
                print(f"Уверенность: {prediction['confidence']:.4f}")
                print(f"Вероятности: {prediction['probabilities']}")
            prediction = classifier.predict(test_image_1, test_image_2, test_image_3)
            if prediction:
                print(f"\nПредсказание по 3 фото:")
                print(f"Результат: {prediction['prediction']}")
                print(f"Уверенность: {prediction['confidence']:.4f}")
                print(f"Вероятности: {prediction['probabilities']}")

    except Exception as e:
        print(f"Ошибка: {e}")


if __name__ == "__main__":
    main()