import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import REPORT_DIRS, MODEL_DIR

def parse_summary_file(filepath):
    """Mengekstrak nilai metrik dari file training_summary.txt"""
    metrics = {
        "Akurasi": 0.0,
        "Presisi": 0.0,
        "Recall": 0.0,
        "F1-Score": 0.0,
        "CV F1 Mean": 0.0
    }
    
    if not os.path.exists(filepath):
        return None

    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
        
        # Ekstrak nilai menggunakan regex
        acc_match = re.search(r"Akurasi\s*:\s*([\d\.]+)%", content)
        if acc_match: metrics["Akurasi"] = float(acc_match.group(1))
            
        prec_match = re.search(r"Presisi\s*:\s*([\d\.]+)%", content)
        if prec_match: metrics["Presisi"] = float(prec_match.group(1))
            
        rec_match = re.search(r"Recall\s*:\s*([\d\.]+)%", content)
        if rec_match: metrics["Recall"] = float(rec_match.group(1))
            
        f1_match = re.search(r"F1-Score\s*:\s*([\d\.]+)%", content)
        if f1_match: metrics["F1-Score"] = float(f1_match.group(1))
            
        cv_match = re.search(r"CV F1 Mean\s*:\s*([\d\.]+)%", content)
        if cv_match: metrics["CV F1 Mean"] = float(cv_match.group(1))
            
    return metrics

def generate_comparison_report():
    print("\n" + "=" * 60)
    print("   GENERATE ALL MODELS COMPARISON REPORT")
    print("=" * 60)
    
    results = []
    
    # 1. Baca semua file summary
    for model_name, report_dir in REPORT_DIRS.items():
        summary_path = os.path.join(report_dir, "training_summary.txt")
        print(f"[1] Membaca laporan: {model_name}...")
        
        metrics = parse_summary_file(summary_path)
        if metrics:
            metrics["Model"] = model_name
            results.append(metrics)
        else:
            print(f"    -> [WARNING] File tidak ditemukan: {summary_path}")
            
    if not results:
        print("[ERROR] Tidak ada laporan yang ditemukan. Jalankan 2_train_models.py terlebih dahulu.")
        return
        
    # 2. Buat DataFrame dan simpan ke CSV
    df = pd.DataFrame(results)
    # Reorder columns
    cols = ["Model", "Akurasi", "Presisi", "Recall", "F1-Score", "CV F1 Mean"]
    df = df[cols]
    
    csv_path = os.path.join(MODEL_DIR, "all_models_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[2] Tabel CSV berhasil disimpan: {csv_path}")
    print("\nPreview Data:")
    print(df.to_string(index=False))
    
    # 3. Visualisasi Bar Chart
    print("\n[3] Membuat Visualisasi Grafik Batang (Bar Chart)...")
    
    # Set up matplotlib figure
    plt.figure(figsize=(12, 6))
    
    # Melt dataframe untuk memudahkan plotting seaborn
    # Kita hanya plot Akurasi, F1-Score, dan CV F1 Mean agar grafik tidak terlalu padat
    df_melted = pd.melt(df, id_vars="Model", 
                        value_vars=["Akurasi", "F1-Score", "CV F1 Mean"],
                        var_name="Metrik", value_name="Persentase (%)")
    
    # Plot grouped bar chart
    sns.set_theme(style="whitegrid")
    ax = sns.barplot(x="Model", y="Persentase (%)", hue="Metrik", data=df_melted, palette="viridis")
    
    # Tambahkan angka di atas tiap batang
    for p in ax.patches:
        ax.annotate(format(p.get_height(), '.1f'), 
                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha = 'center', va = 'center', 
                    xytext = (0, 9), 
                    textcoords = 'offset points',
                    fontsize=9)
        
    # Formatting
    plt.title("Perbandingan Performa 4 Model Machine Learning", fontsize=16, fontweight='bold', pad=20)
    plt.ylim(0, 115) # Kasih ruang di atas untuk angka text
    plt.legend(title='Metrik Evaluasi', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    # Simpan Gambar
    chart_path = os.path.join(MODEL_DIR, "all_models_chart.png")
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    -> Grafik berhasil disimpan: {chart_path}")
    print("\n" + "=" * 60)
    print("[SELESAI] Semua laporan perbandingan berhasil dibuat!")
    print("=" * 60)

if __name__ == "__main__":
    generate_comparison_report()
