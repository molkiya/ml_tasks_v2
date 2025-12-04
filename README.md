# Machine Learning Experiments Repository

Репозиторий для экспериментов с машинным обучением и глубоким обучением.

## 📁 Структура проекта

```
ml/
├── src/                          # Исходный код
│   ├── experiments/              # ML эксперименты
│   │   ├── anomaly_detector.py   # Автоэнкодер для обнаружения аномалий
│   │   ├── gradient.py           # Градиентный спуск
│   │   ├── ml_3.5-3.7.py         # Эксперименты 3.5-3.7
│   │   ├── ml_4.1-4.2.py         # Эксперименты 4.1-4.2
│   │   ├── ml_clusterization.py  # Кластеризация (KMeans, AffinityPropagation, MeanShift)
│   │   ├── off-3.1main.py        # Офлайн эксперимент 3.1
│   │   ├── off-3.4main.py        # Офлайн эксперимент 3.4
│   │   └── Optimizing.py         # Оптимизация
│   ├── deep_learning/            # Эксперименты по глубокому обучению
│   │   ├── dl_f_t_preparing_text_data/
│   │   ├── dl_f_t_representing_groups_of_words/
│   │   ├── generative_deep_learning_DeepDream/
│   │   ├── generative_deep_learning_generative_adversarial_networks/
│   │   ├── generative_deep_learning_images_with_variational_autoencoders/
│   │   ├── generative_deep_learning_neural_style_transfer/
│   │   └── generative_deep_learning_text_generation/
│   └── index.py                  # MNIST классификация
├── data/                         # Данные
│   ├── aclImdb/                  # IMDB датасет
│   ├── data.csv                  # Основной датасет
│   └── jena_climate_2009_2016.csv # Данные о климате
├── models/                       # Сохраненные модели
│   ├── visualizations/           # Графики и визуализации
│   └── *.keras                   # Сохраненные модели Keras
├── notebooks/                    # Jupyter notebooks (опционально)
├── utils/                        # Утилиты
├── docs/                         # Документация и документы
├── .env.example                  # Пример конфигурации
├── requirements.txt              # Зависимости Python
└── README.md                     # Этот файл

```

## 🚀 Установка

1. Клонируйте репозиторий:
```bash
git clone <repository-url>
cd ml
```

2. Создайте виртуальное окружение:
```bash
python -m venv venv
source venv/bin/activate  # На Windows: venv\Scripts\activate
```

3. Установите зависимости:
```bash
pip install -r requirements.txt
```

4. Создайте файл `.env` на основе `.env.example`:
```bash
cp .env.example .env
```

5. Настройте пути к данным в `.env` файле.

## 📊 Эксперименты

### Базовые ML эксперименты

- **Градиентный спуск** (`src/experiments/gradient.py`) - Реализация градиентного спуска для классификации
- **Кластеризация** (`src/experiments/ml_clusterization.py`) - KMeans, AffinityPropagation, MeanShift
- **Автоэнкодер** (`src/experiments/anomaly_detector.py`) - Обнаружение аномалий с помощью автоэнкодера

### Глубокое обучение

- **MNIST классификация** (`src/index.py`) - Сверточная нейронная сеть для классификации цифр
- **Работа с текстом** - Подготовка и представление текстовых данных
- **Генеративные модели** - GAN, VAE, DeepDream, Neural Style Transfer
- **Трансформеры** - Sequence-to-sequence модели и трансформеры

## 🔧 Использование

### Запуск экспериментов

```bash
# Запуск автоэнкодера
python src/experiments/anomaly_detector.py

# Запуск кластеризации
python src/experiments/ml_clusterization.py

# Запуск MNIST классификации
python src/index.py
```

### Работа с данными

Данные должны быть размещены в папке `data/`. Убедитесь, что пути к данным указаны правильно в файле `.env`.

## 📝 Зависимости

Основные библиотеки:
- **TensorFlow/Keras** - Глубокое обучение
- **Pandas** - Обработка данных
- **NumPy** - Численные вычисления
- **Scikit-learn** - Машинное обучение
- **Matplotlib/Seaborn** - Визуализация

Полный список зависимостей см. в `requirements.txt`.

## 📈 Модели

Сохраненные модели находятся в папке `models/`. Модели сохраняются в формате `.keras`.

## 🎨 Визуализации

Графики и визуализации сохраняются в `models/visualizations/`.

## 📄 Лицензия

Этот проект предназначен для образовательных целей.

## 🤝 Вклад

Приветствуются улучшения и дополнения к проекту!

