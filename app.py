"""Dashboard pengelompokan negara tujuan menetap WNI (K-means pada proporsi tujuan menetap yang dinormalisasi Min-Max, data Kemlu 2023).
Dashboard hanya membaca berkas CSV hasil eksperimen; tidak ada pelatihan model di sini."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Klaster Negara Tujuan Menetap WNI", page_icon="🌏", layout="wide")

FITUR = ["bekerja", "belajar", "magang", "lain_lain", "mendampingi_pasangan", "anggota_keluarga"]
LABEL = {"bekerja": "Bekerja", "belajar": "Belajar", "magang": "Magang", "lain_lain": "Lain-lain",
         "mendampingi_pasangan": "Mendampingi suami/istri", "anggota_keluarga": "Anggota keluarga"}
# Palet merah-biru-kuning-putih
BIRU, MERAH, KUNING, BIRU_MUDA, NAVY, ABU = "#1d3f9e", "#d62839", "#f6b800", "#5b8def", "#14213d", "#8d99ae"
WARNA = [BIRU, KUNING, ABU, MERAH, BIRU_MUDA, "#ff9aa2"]   # bekerja, belajar, magang, lain-lain, pasangan, keluarga
K_UTAMA = 4   # K final: titik siku Elbow dan Silhouette tertinggi bersama K = 6 (selisih 0,001)



CSS = f"""
<style>
.stApp {{ background: #ffffff; }}
.block-container {{ padding-top: 3rem; max-width: 1200px; }}
.hero {{ background: linear-gradient(120deg, {BIRU} 0%, {NAVY} 100%); color: #fff; padding: 1.6rem 1.8rem 1.4rem;
        border-radius: 14px; border-bottom: 6px solid {KUNING}; margin-bottom: 1.1rem; }}
.hero .tag {{ display: inline-block; background: {MERAH}; color: #fff; font-size: .72rem; font-weight: 700; letter-spacing: .08em;
        padding: .2rem .7rem; border-radius: 999px; margin-bottom: .6rem; }}
.hero h1 {{ color: #fff; font-size: 1.9rem; line-height: 1.25; margin: 0 0 .5rem; padding: 0; }}
.hero p {{ color: #dbe6ff; font-size: .9rem; margin: 0; }}
[data-testid="stMetric"] {{ background: #fff; border: 1px solid #e3e8f5; border-left: 6px solid {MERAH}; border-radius: 12px;
        padding: .8rem 1rem; box-shadow: 0 2px 8px rgba(20,33,61,.06); }}
[data-testid="stMetric"]:nth-of-type(2n) {{ border-left-color: {KUNING}; }}
[data-testid="stMetricLabel"] p {{ color: {ABU}; font-weight: 600; }}
[data-testid="stMetricValue"] {{ color: {BIRU}; font-weight: 800; }}
.stTabs [data-baseweb="tab-list"] {{ gap: .4rem; border-bottom: 2px solid #e3e8f5; }}
.stTabs [data-baseweb="tab"] {{ background: #f3f6ff; border-radius: 10px 10px 0 0; padding: .55rem 1rem; color: {NAVY}; font-weight: 600; }}
.stTabs [aria-selected="true"] {{ background: {BIRU}; color: #fff !important; border-bottom: 4px solid {KUNING}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {MERAH}; }}
h2, h3 {{ color: {BIRU}; }}
[data-testid="stSidebar"] {{ background: #eef3ff; border-right: 4px solid {KUNING}; }}
[data-testid="stSidebar"] h1 {{ color: {MERAH}; }}
.stDownloadButton button {{ background: {MERAH}; color: #fff; border: 0; border-radius: 10px; font-weight: 700; }}
.stDownloadButton button:hover {{ background: #b81f2e; color: #fff; }}
[data-testid="stCaptionContainer"] {{ color: #5c6784; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data
def muat():
    return pd.read_csv("data/klaster_semua_K.csv"), pd.read_csv("data/metrik_K.csv")


try:
    data, metrik = muat()
except FileNotFoundError:
    st.error("Berkas data/klaster_semua_K.csv atau data/metrik_K.csv tidak ditemukan. "
             "Jalankan buat_data_dashboard.py terlebih dahulu.")
    st.stop()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("Pengaturan")
K = st.sidebar.select_slider("Jumlah klaster (K)", options=[int(k) for k in metrik["K"]], value=K_UTAMA,
                             help="K = 4 ditetapkan sebagai K final (titik siku Elbow; Silhouette setara dengan K = 6).")
kolom = f"K{K}"
st.sidebar.caption("Seluruh angka dihitung dari 96 negara. Filter kawasan dan pencarian negara hanya tersedia pada tab Keanggotaan negara.")

# ringkasan per klaster untuk K terpilih
prof = data.groupby(kolom)[FITUR].mean()
ukuran = data.groupby(kolom).size()
pangsa = data.groupby(kolom)["total_wni"].sum() / data["total_wni"].sum() * 100
def jenis(k):
    """Jenis klaster dari rata-rata proporsi: Tenaga Kerja, Pendidikan, Keluarga (mendampingi + anggota keluarga), atau Campuran (didominasi Lain-lain)."""
    c = prof.loc[k]
    d = {"Tenaga Kerja": c["bekerja"], "Pendidikan": c["belajar"],
         "Keluarga": c["mendampingi_pasangan"] + c["anggota_keluarga"], "Campuran": c["lain_lain"]}
    t = max(d, key=d.get)
    return t, d[t]
nama = {k: f"C{k} - Klaster {jenis(k)[0]} ({jenis(k)[1] * 100:.0f}%)" for k in prof.index}
data["klaster"] = data[kolom].map(nama)

# ------------------------------------------------------------------ header
st.markdown("""
<div class="hero">
  <span class="tag">DASHBOARD PROTOTIPE</span>
  <h1>Pengelompokan Negara Tujuan Menetap WNI di Luar Negeri</h1>
  <p>K-means pada proporsi tujuan menetap yang dinormalisasi Min-Max (bekerja, belajar, magang, lain-lain, mendampingi suami/istri, anggota keluarga).
  Data: Data Agregat Tujuan Menetap WNI di Luar Negeri Tahun 2023, Kementerian Luar Negeri (data.go.id).</p>
</div>
""", unsafe_allow_html=True)

m = metrik.set_index("K").loc[K]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah negara", len(data))
c2.metric("Total WNI", f"{int(data['total_wni'].sum()):,}".replace(",", "."))
c3.metric("K terpilih", K)
c4.metric("Silhouette score", f"{m['Silhouette']:.3f}".replace(".", ","))

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Ringkasan klaster", "Penentuan K", "Profil centroid", "Peta klaster (PCA)", "Keanggotaan negara", "Catatan metode"])

# ------------------------------------------------------------------ tab 1
with tab1:
    st.subheader(f"Ringkasan klaster pada K = {K}")
    r = pd.DataFrame({"Klaster": [nama[k] for k in prof.index], "Jumlah negara": ukuran.values,
                      "Pangsa WNI (%)": pangsa.round(1).values})
    st.dataframe(r, hide_index=True, width='stretch')
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh([f"Klaster {k}" for k in prof.index][::-1], ukuran.values[::-1], color=BIRU)
    ax.set_xlabel("Jumlah negara"); ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig); plt.close(fig)
    st.caption("Nama klaster ditentukan dari tujuan dengan rata-rata proporsi terbesar. Klaster Keluarga menggabungkan tujuan "
               "mendampingi suami/istri dan anggota keluarga/pengikut; Klaster Campuran didominasi kategori Lain-lain yang tidak merinci tujuannya.")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.subheader("Elbow (WCSS) dan Silhouette untuk K = 2 sampai 8")
    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(metrik.K, metrik.SSE, "o-", color=BIRU)
        ax.axvline(K_UTAMA, ls="--", color=ABU, lw=1.2); ax.axvline(K, color=MERAH, lw=1.5, alpha=.8)
        ax.set_xlabel("K"); ax.set_ylabel("WCSS"); ax.set_title(f"Elbow (siku pada K = {K_UTAMA})", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig); plt.close(fig)
    with b:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(metrik.K, metrik.Silhouette, "o-", color="#e0a100")
        ax.axvline(K, color=MERAH, lw=1, alpha=.6)
        ax.set_xlabel("K"); ax.set_ylabel("Silhouette score")
        ax.set_title(f"Silhouette (tertinggi pada K = {int(metrik.loc[metrik.Silhouette.idxmax(), 'K'])})", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig); plt.close(fig)
    t = metrik.rename(columns={"Ukuran_min": "Klaster terkecil", "Ukuran_maks": "Klaster terbesar"}).copy()
    t = t.rename(columns={"SSE": "WCSS"}); t["WCSS"] = t["WCSS"].round(2); t["Silhouette"] = t["Silhouette"].round(3)
    st.dataframe(t, hide_index=True, width='stretch')
    st.caption("Garis merah menandai K yang dipilih. Laju penurunan WCSS melandai setelah K = 4. Silhouette K = 4 (0,388) hampir sama "
               "dengan K = 6 (0,389), sehingga K = 4 dipilih karena klasternya lebih seimbang dan lebih mudah ditafsirkan. "
               "Nilai di bawah 0,5 menunjukkan klaster yang ada tetapi tidak sepenuhnya tegas.")

# ------------------------------------------------------------------ tab 3
with tab3:
    st.subheader(f"Centroid klaster: rata-rata proporsi tujuan menetap (%) pada K = {K}")
    fig, ax = plt.subplots(figsize=(9, 4))
    lebar = 0.8 / len(FITUR); x = np.arange(len(prof))
    for i, f in enumerate(FITUR):
        ax.bar(x + i * lebar, prof[f] * 100, lebar, label=LABEL[f], color=WARNA[i])
    ax.set_xticks(x + 0.4 - lebar / 2); ax.set_xticklabels([f"C{k}" for k in prof.index])
    ax.set_ylabel("Rata-rata proporsi (%)"); ax.legend(fontsize=8, ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig); plt.close(fig)
    tp = (prof * 100).copy(); tp.columns = [LABEL[c] for c in tp.columns]
    tp.insert(0, "Negara", ukuran.values); tp.insert(1, "Pangsa WNI (%)", pangsa.round(1).values)
    tp.index = [nama[k] for k in tp.index]
    st.dataframe(tp.round(2), width='stretch')
    st.caption("Setiap nilai adalah rata-rata proporsi tujuan menetap negara anggota klaster. Hasil bersifat deskriptif "
               "dan tidak menjelaskan hubungan sebab-akibat.")

# ------------------------------------------------------------------ tab 4 (PCA)
with tab4:
    st.subheader(f"Persebaran 96 negara dalam dua komponen utama (PCA), K = {K}")
    if {"PC1", "PC2"} <= set(data.columns):
        pilih = st.selectbox("Tandai satu negara (opsional)", ["(tidak ada)"] + sorted(data["negara"].tolist()))
        fig, ax = plt.subplots(figsize=(8, 5))
        palet = [BIRU, MERAH, KUNING, "#2a9d8f", BIRU_MUDA, "#f28c28", "#7b2cbf", ABU]
        for i, k in enumerate(sorted(data[kolom].unique())):
            d = data[data[kolom] == k]
            ax.scatter(d["PC1"], d["PC2"], s=42, color=palet[i % len(palet)], alpha=.85, edgecolor="white", linewidth=.5, label=f"C{k}")
        if pilih != "(tidak ada)":
            r = data[data["negara"] == pilih].iloc[0]
            ax.scatter([r["PC1"]], [r["PC2"]], s=240, facecolor="none", edgecolor=NAVY, linewidth=2)
            ax.annotate(pilih.title(), (r["PC1"], r["PC2"]), xytext=(8, 8), textcoords="offset points", fontsize=9, color=NAVY, fontweight="bold")
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(title="Klaster", fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig); plt.close(fig)
        if pilih != "(tidak ada)":
            st.info(f"{pilih.title()} berada pada {nama[int(r[kolom])]}.")
        st.caption("PCA dihitung dari data proporsi yang sudah dinormalisasi Min-Max, hanya untuk visualisasi dua dimensi. "
                   "Titik yang berdekatan atau saling tumpang tindih adalah negara di perbatasan antarklaster.")
    else:
        st.warning("Kolom PC1 dan PC2 tidak ada pada data.")

# ------------------------------------------------------------------ tab 5
with tab5:
    st.subheader("Keanggotaan klaster tiap negara")
    kaw = sorted(data["kawasan"].unique())
    pilih_kaw = st.multiselect("Filter kawasan", kaw, default=kaw)
    cari = st.text_input("Cari negara")
    pil_klaster = st.multiselect("Filter klaster", sorted(data["klaster"].unique()), default=sorted(data["klaster"].unique()))
    v = data[data.kawasan.isin(pilih_kaw) & data.klaster.isin(pil_klaster)]
    if cari:
        v = v[v.negara.str.contains(cari, case=False, na=False)]
    tampil = v[["negara", "kawasan", "total_wni", "klaster"] + FITUR].copy().rename(columns=LABEL).rename(
        columns={"negara": "Negara", "kawasan": "Kawasan", "total_wni": "Total WNI", "klaster": "Klaster"})
    tampil[[LABEL[f] for f in FITUR]] = (tampil[[LABEL[f] for f in FITUR]] * 100).round(2)
    st.dataframe(tampil.style.format({LABEL[f]: "{:.2f}" for f in FITUR} | {"Total WNI": "{:,.0f}"}),
                 hide_index=True, width='stretch')
    st.caption(f"{len(v)} dari {len(data)} negara ditampilkan.")
    st.download_button("Unduh tabel (CSV)", tampil.to_csv(index=False).encode("utf-8"),
                       file_name=f"keanggotaan_klaster_K{K}.csv", mime="text/csv")

# ------------------------------------------------------------------ tab 6
with tab6:
    st.subheader("Catatan metode dan keterbatasan")
    st.markdown("""
**Data.** Data agregat tujuan menetap WNI di luar negeri tahun 2023 (Kemlu, data.go.id): 96 negara dan enam tujuan menetap.

**Persiapan data.** Baris *Grand Total* dibuang, jumlah WNI diubah menjadi proporsi per negara, lalu dinormalisasi **Min-Max** ke rentang 0 sampai 1.
Total WNI tidak dipakai sebagai fitur, sehingga yang dikelompokkan adalah pola tujuan, bukan ukuran negara.

**Metode.** K-means (k-means++, 10 kali inisialisasi, maksimum 300 iterasi, jarak Euclidean), K = 2 sampai 8. K = 4 ditetapkan sebagai K final
karena laju penurunan WCSS melandai setelah K = 4, dan Silhouette K = 4 (0,388) hampir sama dengan K = 6 (0,389) dengan klaster yang lebih seimbang.

**Klaster (K = 4).** C1 Keluarga (38 negara), C2 Campuran (11 negara), C3 Pendidikan (12 negara), C4 Tenaga Kerja (35 negara).

**Keterbatasan.**
- Satu periode data (2023) dan tidak ada label sebenarnya, sehingga evaluasi bersifat internal.
- Silhouette 0,388 termasuk kategori cukup (0,25 sampai 0,49): klaster ada tetapi batasnya tidak tegas, dan Klaster C2 paling lemah (Malaysia berada di perbatasan).
- Kategori "Lain-lain" bersifat heterogen sehingga membatasi tafsir Klaster Campuran.
- Hasil deskriptif, bukan penjelasan sebab-akibat. Dashboard ini adalah prototipe sederhana, bukan sistem siap produksi.
""")
