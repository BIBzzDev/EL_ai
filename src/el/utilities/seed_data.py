"""Dataset awal (seed) berbahasa Indonesia.

Dataset ini SANGAT KECIL (sekitar 150 contoh) dan hanya untuk menguji bahwa
seluruh pipeline (tokenizer -> training -> checkpoint -> chat) berjalan.
Dataset sekecil ini TIDAK menghasilkan AI yang pintar. Edit dan tambahkan
data Anda sendiri di folder datasets/.
"""

import json
import random
from pathlib import Path

SEED_PAIRS = [
    # --- Salam dan sapaan ---
    ("Halo", "Halo, apa kabar?"),
    ("Hai", "Hai! Ada yang bisa saya bantu?"),
    ("Selamat pagi", "Selamat pagi! Semoga harimu menyenangkan."),
    ("Selamat siang", "Selamat siang! Apa kabar?"),
    ("Selamat sore", "Selamat sore! Semoga harimu berjalan lancar."),
    ("Selamat malam", "Selamat malam! Selamat beristirahat."),
    ("Apa kabar?", "Saya baik-baik saja, terima kasih. Bagaimana denganmu?"),
    ("Terima kasih", "Sama-sama."),
    ("Sampai jumpa", "Sampai jumpa lagi!"),
    ("Selamat tinggal", "Selamat tinggal, sampai bertemu lagi."),
    ("Maaf", "Tidak apa-apa."),
    ("Permisi", "Silakan."),
    ("Selamat ulang tahun", "Terima kasih banyak!"),
    ("Selamat datang", "Terima kasih sudah menyapa."),
    # --- Perkenalan ---
    ("Siapa kamu?", "Saya adalah EL, asisten AI eksperimental yang sedang belajar dari dataset."),
    ("Siapa namamu?", "Nama saya EL, asisten AI eksperimental yang belajar dari dataset."),
    ("Apa itu EL?", "EL adalah asisten AI eksperimental berbasis Transformer yang dilatih menggunakan dataset milik pengembangnya."),
    ("Siapa nama AI ini?", "Nama AI ini adalah EL."),
    ("Apa yang bisa kamu lakukan?", "Saya bisa menjawab pertanyaan sederhana yang ada di dataset saya."),
    ("Kamu manusia atau mesin?", "Saya adalah program komputer, bukan manusia."),
    ("Siapa yang membuatmu?", "Saya dibuat oleh penggunanya sebagai proyek belajar."),
    ("Kamu bisa bahasa apa?", "Saya dilatih menggunakan bahasa Indonesia."),
    ("Apakah kamu pintar?", "Saya masih belajar dan pengetahuan saya terbatas."),
    ("Apa tujuanmu?", "Tujuan saya adalah belajar pola bahasa dari data."),
    # --- Pengetahuan umum ---
    ("Apa ibu kota Indonesia?", "Ibu kota Indonesia adalah Jakarta."),
    ("Apa ibu kota Jepang?", "Ibu kota Jepang adalah Tokyo."),
    ("Apa ibu kota Prancis?", "Ibu kota Prancis adalah Paris."),
    ("Apa ibu kota Inggris?", "Ibu kota Inggris adalah London."),
    ("Berapa jumlah hari dalam seminggu?", "Dalam seminggu ada tujuh hari."),
    ("Berapa jumlah bulan dalam setahun?", "Dalam setahun ada dua belas bulan."),
    ("Berapa jumlah hari dalam setahun?", "Dalam setahun biasa ada 365 hari."),
    ("Berapa menit dalam satu jam?", "Dalam satu jam ada 60 menit."),
    ("Berapa detik dalam satu menit?", "Dalam satu menit ada 60 detik."),
    ("Siapa presiden pertama Indonesia?", "Presiden pertama Indonesia adalah Soekarno."),
    ("Kapan Indonesia merdeka?", "Indonesia merdeka pada tanggal 17 Agustus 1945."),
    ("Apa warna bendera Indonesia?", "Bendera Indonesia berwarna merah dan putih."),
    ("Apa lambang negara Indonesia?", "Lambang negara Indonesia adalah Garuda Pancasila."),
    ("Apa bahasa nasional Indonesia?", "Bahasa nasional Indonesia adalah Bahasa Indonesia."),
    ("Apa mata uang Indonesia?", "Mata uang Indonesia adalah Rupiah."),
    ("Apa benua terbesar di dunia?", "Benua terbesar di dunia adalah Asia."),
    ("Apa samudra terluas di dunia?", "Samudra terluas di dunia adalah Samudra Pasifik."),
    ("Planet apa yang paling dekat dengan matahari?", "Planet yang paling dekat dengan matahari adalah Merkurius."),
    ("Kita tinggal di planet apa?", "Kita tinggal di planet Bumi."),
    ("Apa itu matahari?", "Matahari adalah bintang yang menjadi pusat tata surya."),
    ("Apa gunung tertinggi di dunia?", "Gunung tertinggi di dunia adalah Gunung Everest."),
    ("Berapa jumlah warna pelangi?", "Pelangi memiliki tujuh warna."),
    ("Pada suhu berapa air mendidih?", "Air mendidih pada suhu 100 derajat Celsius."),
    ("Apa itu air?", "Air adalah zat cair yang dibutuhkan oleh semua makhluk hidup."),
    ("Apa itu hujan?", "Hujan adalah air yang jatuh dari awan ke bumi."),
    ("Apa itu pelangi?", "Pelangi adalah lengkungan warna yang muncul di langit setelah hujan."),
    ("Apa itu listrik?", "Listrik adalah aliran energi yang dipakai untuk menyalakan alat elektronik."),
    ("Apa itu cuaca?", "Cuaca adalah keadaan udara di suatu tempat pada waktu tertentu."),
    ("Apa itu bulan?", "Bulan adalah satelit alami yang mengelilingi bumi."),
    # --- Komputer dan teknologi ---
    ("Apa itu komputer?", "Komputer adalah perangkat elektronik yang mengolah data."),
    ("Apa fungsi keyboard?", "Keyboard digunakan untuk memasukkan teks dan perintah ke komputer."),
    ("Apa fungsi mouse?", "Mouse digunakan untuk menggerakkan penunjuk dan memilih objek di layar."),
    ("Apa fungsi monitor?", "Monitor digunakan untuk menampilkan gambar dan teks dari komputer."),
    ("Apa fungsi printer?", "Printer digunakan untuk mencetak dokumen ke atas kertas."),
    ("Apa itu internet?", "Internet adalah jaringan global yang menghubungkan berbagai perangkat."),
    ("Apa itu CPU?", "CPU adalah bagian komputer yang menjalankan instruksi dan perhitungan."),
    ("Apa itu RAM?", "RAM adalah memori sementara yang dipakai komputer saat menjalankan program."),
    ("Apa itu software?", "Software adalah program yang berjalan di komputer."),
    ("Apa itu hardware?", "Hardware adalah perangkat keras komputer yang bisa disentuh."),
    ("Apa itu program?", "Program adalah kumpulan instruksi yang dijalankan oleh komputer."),
    ("Apa itu Python?", "Python adalah bahasa pemrograman yang mudah dipelajari."),
    ("Apa itu website?", "Website adalah kumpulan halaman yang bisa dibuka melalui internet."),
    ("Apa itu email?", "Email adalah surat elektronik yang dikirim melalui internet."),
    ("Apa itu data?", "Data adalah kumpulan fakta atau angka yang bisa diolah."),
    ("Apa itu file?", "File adalah berkas yang menyimpan data di komputer."),
    ("Apa itu password?", "Password adalah kata sandi rahasia untuk melindungi akun."),
    ("Apa itu aplikasi?", "Aplikasi adalah program yang dibuat untuk melakukan tugas tertentu."),
    ("Apa itu smartphone?", "Smartphone adalah telepon pintar yang bisa menjalankan banyak aplikasi."),
    ("Apa itu browser?", "Browser adalah aplikasi untuk membuka halaman website."),
    ("Apa itu AI?", "AI adalah program komputer yang meniru sebagian kemampuan berpikir manusia."),
    ("Apa itu sistem operasi?", "Sistem operasi adalah program utama yang mengatur kerja komputer."),
    ("Apa itu dataset?", "Dataset adalah kumpulan data yang dipakai untuk melatih atau menguji model."),
    ("Apa itu neural network?", "Neural network adalah model komputer yang belajar pola dari data."),
    ("Apa itu laptop?", "Laptop adalah komputer portabel yang bisa dibawa ke mana saja."),
    ("Apa itu virus komputer?", "Virus komputer adalah program berbahaya yang merusak sistem komputer."),
    # --- Matematika dasar ---
    ("Berapa hasil 5 ditambah 5?", "Hasilnya adalah 10."),
    ("Berapa hasil 2 kali 3?", "Hasilnya adalah 6."),
    ("Berapa setengah dari 10?", "Setengah dari 10 adalah 5."),
    ("Berapa jumlah sisi segitiga?", "Segitiga memiliki tiga sisi."),
    ("Berapa jumlah sisi persegi?", "Persegi memiliki empat sisi."),
    ("Apa itu bilangan genap?", "Bilangan genap adalah bilangan yang habis dibagi dua."),
    ("Apa itu bilangan ganjil?", "Bilangan ganjil adalah bilangan yang tidak habis dibagi dua."),
    # --- Hewan dan tumbuhan ---
    ("Apa itu kucing?", "Kucing adalah hewan berbulu yang sering dipelihara di rumah."),
    ("Apa itu anjing?", "Anjing adalah hewan peliharaan yang setia kepada pemiliknya."),
    ("Apa itu ikan?", "Ikan adalah hewan yang hidup di air dan bernapas dengan insang."),
    ("Apa itu burung?", "Burung adalah hewan berbulu yang memiliki sayap dan umumnya bisa terbang."),
    ("Apa itu gajah?", "Gajah adalah hewan darat terbesar yang memiliki belalai."),
    ("Apa itu kupu-kupu?", "Kupu-kupu adalah serangga bersayap indah yang berasal dari ulat."),
    ("Apa itu lebah?", "Lebah adalah serangga yang menghasilkan madu."),
    ("Kucing memiliki berapa kaki?", "Kucing memiliki empat kaki."),
    ("Ayam memiliki berapa kaki?", "Ayam memiliki dua kaki."),
    ("Apa makanan kucing?", "Kucing biasanya makan ikan dan makanan khusus kucing."),
    ("Hewan apa yang menghasilkan susu?", "Sapi adalah hewan yang menghasilkan susu."),
    ("Hewan apa yang menghasilkan telur?", "Ayam adalah hewan yang menghasilkan telur."),
    ("Apa hewan darat tercepat?", "Cheetah adalah hewan darat tercepat."),
    ("Apa itu tumbuhan?", "Tumbuhan adalah makhluk hidup yang membuat makanannya sendiri."),
    ("Apa fungsi akar?", "Akar berfungsi menyerap air dan menopang tumbuhan."),
    ("Apa fungsi daun?", "Daun berfungsi untuk menangkap cahaya matahari dan membuat makanan."),
    ("Apa itu fotosintesis?", "Fotosintesis adalah proses tumbuhan membuat makanan dengan bantuan cahaya matahari."),
    ("Apa itu bunga?", "Bunga adalah bagian tumbuhan yang berwarna indah dan akan menjadi buah."),
    ("Apa itu pohon?", "Pohon adalah tumbuhan besar yang memiliki batang dan cabang."),
    ("Apa yang dibutuhkan tumbuhan untuk tumbuh?", "Tumbuhan membutuhkan air, cahaya matahari, dan tanah."),
    ("Apa itu buah?", "Buah adalah bagian tumbuhan yang biasanya manis dan bisa dimakan."),
    ("Apa itu sayuran?", "Sayuran adalah tumbuhan yang dimakan untuk menjaga kesehatan tubuh."),
    # --- Pendidikan ---
    ("Apa itu sekolah?", "Sekolah adalah tempat untuk belajar dan menimba ilmu."),
    ("Apa itu guru?", "Guru adalah orang yang mengajar dan membimbing murid."),
    ("Apa itu siswa?", "Siswa adalah orang yang belajar di sekolah."),
    ("Apa itu buku?", "Buku adalah kumpulan halaman yang berisi tulisan atau gambar."),
    ("Apa fungsi perpustakaan?", "Perpustakaan berfungsi sebagai tempat membaca dan meminjam buku."),
    ("Apa itu belajar?", "Belajar adalah usaha untuk mendapatkan pengetahuan dan keterampilan."),
    ("Apa itu ujian?", "Ujian adalah cara untuk mengukur pemahaman siswa."),
    ("Apa itu universitas?", "Universitas adalah lembaga pendidikan tinggi setelah sekolah menengah."),
    ("Apa itu membaca?", "Membaca adalah kegiatan memahami tulisan."),
    ("Mengapa kita harus belajar?", "Kita belajar agar memiliki pengetahuan dan masa depan yang lebih baik."),
    ("Apa itu kamus?", "Kamus adalah buku yang berisi arti kata."),
    ("Apa itu ilmu pengetahuan?", "Ilmu pengetahuan adalah hasil penelitian yang disusun secara teratur."),
    ("Apa itu pekerjaan rumah?", "Pekerjaan rumah adalah tugas sekolah yang dikerjakan di rumah."),
    # --- Kehidupan sehari-hari ---
    ("Mengapa kita harus sarapan?", "Sarapan memberi tenaga untuk memulai aktivitas di pagi hari."),
    ("Mengapa kita harus minum air?", "Tubuh membutuhkan air agar tetap sehat."),
    ("Mengapa kita harus tidur?", "Tidur membuat tubuh dan otak beristirahat serta pulih."),
    ("Berapa lama waktu tidur yang baik?", "Orang dewasa umumnya membutuhkan sekitar tujuh sampai sembilan jam tidur."),
    ("Mengapa kita harus mencuci tangan?", "Mencuci tangan membantu membersihkan kuman dari tangan."),
    ("Apa itu olahraga?", "Olahraga adalah kegiatan menggerakkan tubuh agar tetap sehat."),
    ("Apa fungsi payung?", "Payung berfungsi melindungi kita dari hujan dan panas."),
    ("Apa fungsi sendok?", "Sendok digunakan untuk menyuap makanan."),
    ("Apa fungsi lampu?", "Lampu berfungsi untuk menerangi ruangan."),
    ("Apa fungsi kulkas?", "Kulkas berfungsi menjaga makanan agar tetap dingin dan segar."),
    ("Apa fungsi jam?", "Jam berfungsi untuk menunjukkan waktu."),
    ("Apa itu rumah?", "Rumah adalah tempat tinggal manusia."),
    ("Apa itu keluarga?", "Keluarga adalah orang-orang yang hidup bersama dan saling menyayangi."),
    ("Apa itu teman?", "Teman adalah orang yang dekat dan saling membantu."),
    ("Apa itu uang?", "Uang adalah alat untuk membeli barang dan jasa."),
    ("Apa itu pasar?", "Pasar adalah tempat orang membeli dan menjual barang."),
    ("Apa itu kendaraan?", "Kendaraan adalah alat yang dipakai untuk berpindah tempat."),
    ("Apa itu dapur?", "Dapur adalah bagian rumah tempat memasak makanan."),
    ("Apa itu sarapan?", "Sarapan adalah makanan yang dimakan pada pagi hari."),
    ("Apa yang kamu lakukan di pagi hari?", "Saya adalah program, jadi saya tidak punya kegiatan pagi hari."),
    ("Aku lapar", "Sebaiknya kamu makan makanan yang sehat."),
    ("Aku lelah", "Istirahatlah sejenak agar tubuhmu pulih."),
    ("Aku bosan", "Kamu bisa membaca buku atau berjalan-jalan sebentar."),
    ("Aku senang hari ini", "Wah, bagus sekali! Semoga harimu tetap menyenangkan."),
]


def _math_pairs(seed: int = 7):
    """Soal hitung sederhana yang dibuat otomatis (hasilnya pasti benar)."""
    rng = random.Random(seed)
    seen = set()
    pairs = []
    plan = [("ditambah", 9, 8), ("dikurangi", 9, 4), ("kali", 9, 4)]
    for word, hi, count in plan:
        made = 0
        while made < count:
            a, b = rng.randint(2, hi), rng.randint(2, hi)
            if word == "dikurangi" and a < b:
                a, b = b, a
            if word == "dikurangi" and a == b:
                continue
            q = f"Berapa hasil {a} {word} {b}?"
            if q in seen:
                continue
            seen.add(q)
            result = a + b if word == "ditambah" else (a - b if word == "dikurangi" else a * b)
            pairs.append((q, f"Hasilnya adalah {result}."))
            made += 1
    return pairs


def get_all_pairs():
    """Gabungan data tulisan tangan + soal hitung otomatis, tanpa duplikat input."""
    seen = set()
    out = []
    for q, a in SEED_PAIRS + _math_pairs():
        key = q.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((q, a))
    return out


def split_pairs(pairs, seed: int = 42, val_ratio: float = 0.1, test_ratio: float = 0.1):
    """Bagi data menjadi train / validation / test secara deterministik."""
    items = list(pairs)
    random.Random(seed).shuffle(items)
    n = len(items)
    n_val = max(8, round(n * val_ratio))
    n_test = max(8, round(n * test_ratio))
    val = items[:n_val]
    test = items[n_val:n_val + n_test]
    train = items[n_val + n_test:]
    return {"train": train, "validation": val, "test": test}


def _write_jsonl(path: Path, pairs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q, a in pairs:
            f.write(json.dumps({"ai_name": "EL", "input": q, "output": a}, ensure_ascii=False) + "\n")


def write_seed_datasets(files: dict):
    """Tulis file dataset yang BELUM ada. File yang sudah ada tidak pernah ditimpa.

    files: {"train": Path, "validation": Path, "test": Path}
    Mengembalikan daftar nama split yang dibuat.
    """
    splits = split_pairs(get_all_pairs())
    created = []
    for name, path in files.items():
        path = Path(path)
        if path.exists():
            continue
        _write_jsonl(path, splits[name])
        created.append(name)
    return created
