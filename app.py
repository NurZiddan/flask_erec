from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load model dan scaler
knn_model = joblib.load('knn_model.pkl')
scaler_model = joblib.load('scaler.pkl')

# Inisialisasi LabelEncoder
le_jenis_kelamin = LabelEncoder()
le_domisili = LabelEncoder()
le_role = LabelEncoder()
le_rank = LabelEncoder()

def convert_mantan(val):
    if isinstance(val, str):
        val = val.lower()
        if val == 'ya':
            return 0
        elif val == 'tidak':
            return 1
    elif val in [0, '0']:
        return 0
    elif val in [1, '1']:
        return 1
    return 0

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        if not isinstance(data, list):
            return jsonify({'error': 'Input harus berupa list data'}), 400

        df = pd.DataFrame(data)

        # Pastikan semua kolom yang diperlukan ada
        required_cols = ['nama_lengkap', 'umur', 'jenis_kelamin', 'domisili', 'role', 'nick', 'free_fire_id',
                         'rank', 'rasio_kill', 'rasio_headshot', 'jumlah_match', 'mantan_tim_esport']

        for col in required_cols:
            if col not in df.columns:
                return jsonify({'error': f'Kolom "{col}" tidak ditemukan di input'}), 400

        # --- PREPROCESSING ---

        num_cols = ['umur', 'rasio_kill', 'rasio_headshot', 'jumlah_match']
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col].fillna(df[col].mean(), inplace=True)

        cat_cols = ['jenis_kelamin', 'domisili', 'role', 'rank']
        for col in cat_cols:
            df[col] = df[col].fillna(df[col].mode()[0]).astype(str)

        df['mantan_tim_esport'] = df['mantan_tim_esport'].apply(convert_mantan).astype(int)

        # Encode categorical features
        df['Jenis Kelamin'] = le_jenis_kelamin.fit_transform(df['jenis_kelamin'])
        df['Domisili'] = le_domisili.fit_transform(df['domisili'])
        df['Role'] = le_role.fit_transform(df['role'])
        df['Rank'] = le_rank.fit_transform(df['rank'])

        # Poin tambahan dari mantan tim
        df['Poin Tambahan'] = df['mantan_tim_esport'] * 5

        # Hitung Nilai Mentah
        df['Nilai Mentah'] = (
            df['rasio_kill'] * df['jumlah_match'] * 0.5 +
            df['rasio_headshot'] * df['jumlah_match'] * 0.5 +
            df['Poin Tambahan']
        )

        # Normalisasi ke skala 0–100
        minmax_scaler = MinMaxScaler(feature_range=(0, 100))
        df['Nilai'] = minmax_scaler.fit_transform(df[['Nilai Mentah']])
        df['Nilai'] = df['Nilai'].round(2)

        # Ranking
        df['Peringkat'] = df['Nilai'].rank(method='min', ascending=False).astype(int)

        # Data untuk prediksi
        X_input = df[[
            'umur', 'Jenis Kelamin', 'Domisili', 'Role',
            'rasio_kill', 'rasio_headshot', 'jumlah_match',
            'mantan_tim_esport', 'Rank'
        ]]

        X_scaled = scaler_model.transform(X_input)

        knn_preds = knn_model.predict(X_scaled)

        # Mapping prediksi ke label skill level
        skill_level_map = {0: 'Beginner', 1: 'Intermediate', 2: 'Professional'}
        skill_pred_labels = [skill_level_map.get(pred, 'Unknown') for pred in knn_preds]

        # Susun hasil response
        result = []
        for i, row in df.iterrows():
            result.append({
                'nama_lengkap': row['nama_lengkap'],
                'nilai': row['Nilai'],
                'peringkat': row['Peringkat'],
                'skill_level_prediksi': skill_pred_labels[i]
            })

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
