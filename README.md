# 🌶️ Chili Leaf Disease Dataset

**Chili Leaf Disease Dataset** adalah kumpulan citra daun cabai yang diklasifikasikan ke dalam 5 kategori penyakit daun pada cabai rawit. Dataset ini dirancang untuk penelitian dan pengembangan sistem deteksi penyakit daun cabai rawit berbasis **Computer Vision** dan **Deep Learning**, khususnya menggunakan algoritma **Convolutional Neural Network (CNN)**.

Dataset ini dikumpulkan melalui kaggle dan roboflow, dataset ini menyediakan gambar daun cabai rawit dalam berbagai kondisi, sehingga dapat dimanfaatkan untuk membangun model klasifikasi gambar serta pengembangan aplikasi 

---

## 📦 Dataset

Dataset ini saat ini berisi **5000 gambar** dalam **5 kategori**. Jumlah gambar dapat berubah, sehingga skrip membaca file langsung dari folder:

- 🌿 **Healthy Leaf** (Daun Sehat)
- 🍃 **Leaf Curl** (Daun Keriting)
- 🍂 **Leaf Spot** (Daun Bercak)
- 🧴 **Whitefly Leaf** (Daun Hama Putih)
- 💛 **Yellowish Leaf** (Daun Kuning)

## 🧪 Kode Pendukung: Klasifikasi CNN

`train_classifier.py` adalah prototipe awal untuk topik klasifikasi citra daun
cabai. Skrip membaca subfolder kelas, membagi data secara acak dan terstratifikasi
ke data latih (70%), validasi (15%), dan uji (15%), lalu melatih CNN sederhana.
Nilai akurasi data uji yang dicetak hanya menggambarkan performa pada pembagian
dataset ini; nilai tersebut bukan jaminan akurasi di kondisi lapangan.
Draft artikel sampai Bab I tersedia di [BAB1.md](BAB1.md). Judulnya masih perlu
disesuaikan dengan judul jurnal/topik yang telah disetujui.

### Menjalankan

Pasang dependensi ke interpreter Python yang digunakan di terminal/VS Code:

```powershell
python -m pip install -r requirements-classifier.txt
python train_classifier.py --epochs 10
```

Jika VS Code menampilkan impor PyTorch/Pillow tidak ditemukan, pilih interpreter
Python yang sama dengan terminal atau pasang dependensi pada interpreter yang
dipilih di VS Code.

Folder dataset secara default dibaca dari lokasi skrip. Model tersimpan sebagai
`model_daun_cabai.pth` di direktori kerja. Untuk mengklasifikasikan satu citra:

```powershell
python train_classifier.py --predict "C:\path\ke\gambar.jpg" --model model_daun_cabai.pth
```

Nama folder menjadi label kelas. Prototipe ini mendukung alur teknis awal
(pemuatan data, pelatihan, evaluasi sederhana, dan prediksi), tetapi belum
mencakup validasi oleh pakar, uji lapangan, optimasi model, atau penerapan aplikasi.
Skor softmax pada prediksi bukan persentase akurasi.
Sebagai perkiraan untuk presentasi, kode ini mendukung sekitar **40% aspek
implementasi teknis awal** topik; angka ini adalah estimasi cakupan fitur kode,
bukan hasil pengukuran ilmiah, persentase akurasi, atau kontribusi terhadap
keseluruhan penelitian.
