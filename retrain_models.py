"""Переобучение моделей для совместимости с текущей версией scikit-learn."""
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

train = pd.read_csv("train_data.csv")

FEATURE_COLS = [
    'Weak Foot', 'Skill Moves', 'Crossing', 'Finishing', 'HeadingAccuracy',
    'ShortPassing', 'Volleys', 'Dribbling', 'Curve', 'FKAccuracy', 'LongPassing',
    'BallControl', 'Acceleration', 'SprintSpeed', 'Agility', 'Reactions', 'Balance',
    'ShotPower', 'Jumping', 'Stamina', 'Strength', 'LongShots', 'Aggression',
    'Interceptions', 'Positioning', 'Vision', 'Penalties', 'Composure', 'Marking',
    'StandingTackle', 'SlidingTackle', 'GKDiving', 'GKHandling', 'GKKicking',
    'GKPositioning', 'GKReflexes',
]

POSITION_GROUPS = {
    'gk': {'GK'},
    'def': {'LWB', 'RWB', 'LB', 'LCB', 'CB', 'RCB', 'RB'},
    'mid': {'LAM', 'CAM', 'RAM', 'LM', 'LCM', 'CM', 'RCM', 'RM', 'LDM', 'CDM', 'RDM'},
    'for': {'ST', 'LS', 'RS', 'LW', 'LF', 'CF', 'RF', 'RW'},
}

MODELS = {
    'gk': GradientBoostingClassifier(n_estimators=60, criterion='friedman_mse', max_features='sqrt'),
    'def': GradientBoostingClassifier(n_estimators=60, criterion='friedman_mse', max_features='sqrt', max_leaf_nodes=10),
    'mid': GradientBoostingClassifier(n_estimators=30, subsample=0.3, criterion='friedman_mse', max_features='sqrt'),
    'for': RandomForestClassifier(n_estimators=10, criterion='gini', max_depth=10, max_features='sqrt', max_leaf_nodes=30),
}

FILENAMES = {
    'gk': 'mod_gk.sav',
    'def': 'mod_def.sav',
    'mid': 'mod_mid.sav',
    'for': 'mod_for.sav',
}

for group, positions in POSITION_GROUPS.items():
    subset = train[train['Position'].isin(positions)]
    X = subset[FEATURE_COLS]
    y = subset['Overall']
    model = MODELS[group]
    model.fit(X, y)
    joblib.dump(model, FILENAMES[group])
    print(f"{group}: trained on {len(X)} samples, saved to {FILENAMES[group]}")
