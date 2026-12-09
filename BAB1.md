# Klasifikasi Citra Daun Cabai Berdasarkan Kondisi Daun Menggunakan CNN

## BAB I PENDAHULUAN

### 1.1 Latar Belakang

Daun merupakan salah satu bagian tanaman cabai yang dapat diamati untuk
mengenali perubahan kondisi tanaman. Pada dataset yang digunakan dalam proyek
ini, citra daun dikelompokkan ke dalam lima label folder, yaitu *Healthy Leaf*,
*Leaf Curl*, *Spot Leaf*, *Whitefly Leaf*, dan *Yellowish Leaf*. Pengamatan
visual terhadap banyak citra satu per satu dapat memerlukan waktu dan hasilnya
dapat berbeda antar pengamat. Karena itu, diperlukan prototipe yang dapat
membantu mengelompokkan citra secara konsisten berdasarkan label yang tersedia.

Computer vision memungkinkan informasi visual pada citra diproses oleh
komputer. Salah satu pendekatan yang dapat digunakan untuk klasifikasi citra
adalah *Convolutional Neural Network* (CNN), yang mempelajari pola visual dari
data latih. Pada proyek ini, CNN digunakan sebagai pendekatan awal untuk
mengklasifikasikan citra daun cabai ke dalam lima label dataset. Klaim mengenai
penelitian terdahulu dan manfaat metode perlu didukung dengan sitasi dari
jurnal yang telah dikumpulkan.

Dataset pada folder proyek berisi 5.000 citra dalam lima kategori. Program
pendukung membagi citra pada setiap kategori menjadi data latih, validasi, dan
uji, kemudian melatih model CNN sederhana. Kinerja awal diamati menggunakan
akurasi pada data uji yang dipisahkan dari data latih. Hasil tersebut hanya
menggambarkan performa pada dataset dan pembagian yang digunakan, bukan
jaminan bahwa model dapat mengenali penyakit secara akurat di lapangan.

Berdasarkan hal tersebut, proyek ini berfokus pada pembuatan prototipe
klasifikasi citra daun cabai berdasarkan lima label yang tersedia dan
pengukuran kinerja awalnya. Prototipe ini diharapkan menjadi dasar untuk
penelitian lanjutan dengan validasi label, pengujian pada citra lapangan, dan
pengembangan model yang lebih baik.

### 1.2 Rumusan Masalah

1. Bagaimana menyiapkan dataset citra daun cabai yang memiliki lima label kelas
   untuk proses klasifikasi?
2. Bagaimana membangun prototipe CNN untuk mengklasifikasikan citra daun cabai
   ke dalam lima label tersebut?
3. Bagaimana kinerja awal prototipe CNN berdasarkan pengujian pada data uji?

### 1.3 Tujuan Penelitian

1. Menyiapkan dataset citra daun cabai ke dalam data latih, validasi, dan uji.
2. Membangun program awal klasifikasi citra daun cabai menggunakan CNN.
3. Mengukur dan melaporkan akurasi awal model pada data uji.

### 1.4 Manfaat Penelitian

1. **Manfaat akademis:** menjadi contoh penerapan awal computer vision dan CNN
   untuk klasifikasi citra daun.
2. **Manfaat praktis:** menyediakan prototipe yang dapat memprediksi label
   dataset dari sebuah citra untuk demonstrasi dan pengembangan lanjutan.
3. **Manfaat bagi penelitian berikutnya:** menjadi dasar untuk mengevaluasi
   kualitas data, mencoba arsitektur lain, dan menguji model pada citra yang
   dikumpulkan secara independen.

### 1.5 Batasan Masalah

1. Penelitian menggunakan dataset yang tersedia pada proyek ini, dengan lima
   label folder: *Healthy Leaf*, *Leaf Curl*, *Spot Leaf*, *Whitefly Leaf*,
   dan *Yellowish Leaf*.
2. Label mengikuti nama folder dataset dan belum dinyatakan sebagai diagnosis
   yang telah diverifikasi oleh pakar.
3. Metode yang digunakan adalah CNN sederhana sebagai baseline; penelitian ini
   tidak membandingkan banyak arsitektur atau melakukan optimasi menyeluruh.
4. Evaluasi awal menggunakan pembagian data latih 70%, validasi 15%, dan uji
   15% secara acak pada tiap kelas dengan seed yang ditetapkan program.
5. Program hanya melakukan klasifikasi citra, bukan segmentasi area lesi,
   identifikasi penyebab penyakit, atau rekomendasi penanganan tanaman.
6. Pengujian lapangan, validasi pakar, dan penerapan aplikasi belum termasuk
   dalam ruang lingkup proyek ini.

> **Catatan penyusunan:** tambahkan sitasi dari jurnal yang menjadi dasar topik
> pada latar belakang dan manfaat metode sebelum artikel dikumpulkan. Judul di
> atas bersifat sementara dan perlu disesuaikan dengan judul jurnal/topik yang
> telah disetujui.
