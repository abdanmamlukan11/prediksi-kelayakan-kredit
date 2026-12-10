from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)  # Mengizinkan akses dari aplikasi web Vue.js

# Memuat model dan penyama skala hasil generate Google Colab
model = joblib.load('model_kelayakan_kredit_rf.pkl')
scaler = joblib.load('skala_kelayakan_kredit.pkl')

@app.route('/prediksi', methods=list(('POST',)))
def prediksi():
    data = request.json
    
    # Menyusun 11 fitur input sesuai urutan kolom dataset saat pelatihan
    fitur = np.array([[
        int(data['Gender']),            # 1: Laki-laki, 0: Perempuan
        int(data['Married']),           # 1: Menikah, 0: Belum
        int(data['Dependents']),        # 0, 1, 2, 3
        int(data['Education']),         # 0: Lulusan Sarjana, 1: Bukan
        int(data['Self_Employed']),     # 1: Wiraswasta, 0: Bukan
        float(data['ApplicantIncome']), # Pendapatan Pemohon
        float(data['CoapplicantIncome']), # Pendapatan Pasangan
        float(data['LoanAmount']),      # Jumlah Pinjaman
        float(data['Loan_Amount_Term']),# Jangka Waktu (Bulan)
        float(data['Credit_History']),  # 1.0: Baik, 0.0: Bermasalah
        int(data['Property_Area'])      # 0: Pedesaan, 1: Semi-Kota, 2: Perkotaan
    ]])
    
    # Menyamakan skala angka menggunakan scaler dari Google Colab
    fitur_scaled = scaler.transform(fitur)
    
    # Melakukan prediksi kelayakan kredit
    hasil = model.predict(fitur_scaled)[0]
    probabilitas = model.predict_proba(fitur_scaled)[0]
    
    status = "LAYAK DISETUJUI" if hasil == 1 else "BERISIKO DITOLAK"
    keyakinan = round(float(max(probabilitas)) * 100, 2)
    
    return jsonify({
        'status': status,
        'kode': int(hasil),
        'keyakinan': keyakinan
    })

if __name__ == '__main__':
    app.run(port=5000, debug=True)
