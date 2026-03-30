# FIFA Player Rating Predictor

Проект по предсказанию рейтинга футболистов FIFA с помощью моделей машинного обучения. Игроки классифицируются по группам позиций (вратари, защитники, полузащитники, нападающие), для каждой группы обучена отдельная модель.

## Структура проекта

### Ноутбуки (исследование и обучение)

- **Samsung_1.ipynb** — предобработка исходного датасета (`data.csv`): очистка, разбиение на train/test/val выборки
- **Samsung_2.ipynb** — обучение и подбор моделей (GradientBoosting, RandomForest, MLP, DecisionTree, NaiveBayes) для каждой позиционной группы
- **Samsung_3.ipynb** — валидация обученных моделей на отложенной выборке (accuracy ~93–97%)

### Веб-приложение (Flask)

- **app.py** — Flask-сервер с API для анализа и сравнения игроков
- **templates/index.html** — SPA-интерфейс с radar-чартами (Chart.js), поиском игроков, анализом и сравнением; поддержка RU/EN
- **Samsung_app.py** — оригинальная десктопная версия приложения на tkinter + matplotlib

### Модели и данные

- **mod_gk.sav**, **mod_def.sav**, **mod_mid.sav**, **mod_for.sav** — обученные модели (GradientBoosting / RandomForest) для каждой позиционной группы
- **retrain_models.py** — скрипт переобучения моделей для совместимости с текущей версией scikit-learn
- **data.csv** — исходный датасет FIFA 19
- **train_data.csv**, **test_data.csv** — обучающая и тестовая выборки
- **val_data_with_targets.csv** — валидационная выборка с метками
- **val_data_for_app.csv** — валидационная выборка для приложения (без меток)

## Запуск

```bash
pip install flask pandas scikit-learn joblib numpy
python app.py
```

Приложение будет доступно по адресу `http://localhost:8080`.

## Технологии

- Python, scikit-learn, pandas, joblib
- Flask, Chart.js
- GradientBoostingClassifier, RandomForestClassifier

---

# FIFA Player Rating Predictor (EN)

A machine learning project for predicting FIFA player ratings. Players are classified by position groups (goalkeepers, defenders, midfielders, forwards), with a separate model trained for each group.

## Project Structure

### Notebooks (research & training)

- **Samsung_1.ipynb** — preprocessing of the original dataset (`data.csv`): cleaning, splitting into train/test/val sets
- **Samsung_2.ipynb** — model training and tuning (GradientBoosting, RandomForest, MLP, DecisionTree, NaiveBayes) for each position group
- **Samsung_3.ipynb** — validation of trained models on a holdout set (accuracy ~93–97%)

### Web Application (Flask)

- **app.py** — Flask server with API for player analysis and comparison
- **templates/index.html** — SPA interface with radar charts (Chart.js), player search, analysis, and comparison; RU/EN language support
- **Samsung_app.py** — original desktop version of the app built with tkinter + matplotlib

### Models & Data

- **mod_gk.sav**, **mod_def.sav**, **mod_mid.sav**, **mod_for.sav** — trained models (GradientBoosting / RandomForest) for each position group
- **retrain_models.py** — script to retrain models for compatibility with the current scikit-learn version
- **data.csv** — original FIFA 19 dataset
- **train_data.csv**, **test_data.csv** — training and test sets
- **val_data_with_targets.csv** — validation set with labels
- **val_data_for_app.csv** — validation set for the app (without labels)

## Getting Started

```bash
pip install flask pandas scikit-learn joblib numpy
python app.py
```

The app will be available at `http://localhost:8080`.

## Tech Stack

- Python, scikit-learn, pandas, joblib
- Flask, Chart.js
- GradientBoostingClassifier, RandomForestClassifier

