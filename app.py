import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request

app = Flask(__name__)

# Загрузка данных и моделей при старте
data = pd.read_csv("val_data_for_app.csv")

models = {
    'gk': joblib.load('mod_gk.sav'),
    'def': joblib.load('mod_def.sav'),
    'mid': joblib.load('mod_mid.sav'),
    'for': joblib.load('mod_for.sav'),
}

POSITION_GROUPS = {
    'gk': {'GK'},
    'def': {'LWB', 'RWB', 'LB', 'LCB', 'CB', 'RCB', 'RB'},
    'for': {'ST', 'LS', 'RS', 'LW', 'LF', 'CF', 'RF', 'RW'},
}

LABELS = {
    'gk': ['GKDiving', 'GKHandling', 'GKKicking', 'GKPositioning', 'GKReflexes'],
    'def': ['Aggression', 'Interceptions', 'BallControl', 'Jumping', 'Marking', 'StandingTackle', 'SlidingTackle'],
    'for': ['Finishing', 'HeadingAccuracy', 'Dribbling', 'SprintSpeed', 'ShotPower', 'LongShots', 'Penalties'],
    'mid': ['ShortPassing', 'LongPassing', 'Dribbling', 'SprintSpeed', 'Vision', 'Stamina', 'Crossing'],
}

FEATURE_COLS = [
    'Weak Foot', 'Skill Moves', 'Crossing', 'Finishing', 'HeadingAccuracy',
    'ShortPassing', 'Volleys', 'Dribbling', 'Curve', 'FKAccuracy', 'LongPassing',
    'BallControl', 'Acceleration', 'SprintSpeed', 'Agility', 'Reactions', 'Balance',
    'ShotPower', 'Jumping', 'Stamina', 'Strength', 'LongShots', 'Aggression',
    'Interceptions', 'Positioning', 'Vision', 'Penalties', 'Composure', 'Marking',
    'StandingTackle', 'SlidingTackle', 'GKDiving', 'GKHandling', 'GKKicking',
    'GKPositioning', 'GKReflexes',
]


def get_position_group(position):
    for group, positions in POSITION_GROUPS.items():
        if position in positions:
            return group
    return 'mid'


def predict_player(idx):
    row = data.iloc[idx]
    position = row['Position']
    group = get_position_group(position)
    model = models[group]
    labels = LABELS[group]
    features = row[FEATURE_COLS].values.reshape(1, -1)
    prediction = str(model.predict(features)[0])
    stats = row[labels].tolist()
    return {
        'index': idx,
        'name': row['Name'],
        'position': position,
        'group': group,
        'prediction': prediction,
        'labels': labels,
        'stats': stats,
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/search', methods=['GET'])
def search():
    q = request.args.get('q', '').strip().lower()
    if len(q) < 1:
        return jsonify([])
    mask = data['Name'].str.lower().str.contains(q, na=False)
    results = data[mask].head(20)
    return jsonify([
        {'index': int(i), 'name': row['Name'], 'position': row['Position']}
        for i, row in results.iterrows()
    ])


@app.route('/predict', methods=['POST'])
def predict():
    idx = int(request.json['index'])
    return jsonify(predict_player(idx))


@app.route('/compare', methods=['POST'])
def compare():
    indices = request.json['indices']
    results = [predict_player(int(i)) for i in indices]
    return jsonify(results)


if __name__ == '__main__':
    app.run(debug=True, port=8080)
