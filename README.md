 <div align="center">

# EL — Experimental Language Model

### Build · Train · Evaluate · Chat

**A small, fully local, decoder-only Transformer language model built with Python and PyTorch.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Experimental-orange)](#project-status)

**EL is an educational project for understanding how a language model works—from raw text to token IDs, Transformer training, model checkpoints, evaluation, and text generation.**

</div>

---

## About EL

EL adalah proyek *language model* eksperimental yang dibuat menggunakan **Python** dan **PyTorch**. Proyek ini mengimplementasikan pipeline model bahasa autoregresif secara lokal, tanpa bergantung pada API AI eksternal maupun model pretrained.

Tujuan utama EL bukan menjadi pengganti ChatGPT atau model komersial, melainkan menyediakan fondasi yang relatif kecil, modular, dan mudah dipelajari untuk memahami serta mengembangkan komponen inti sebuah model bahasa.

### Apa yang bisa dilakukan EL?

- Mengubah pasangan teks pertanyaan dan jawaban menjadi data training.
- Membangun vocabulary dan mengubah teks menjadi token ID.
- Memproses token menggunakan arsitektur Transformer Decoder.
- Melatih parameter model dengan PyTorch.
- Menyimpan dan melanjutkan training melalui checkpoint.
- Mengukur performa model menggunakan beberapa metrik evaluasi.
- Menghasilkan jawaban secara autoregresif melalui terminal.

> **Important:** Status proyek masih experimental dan educational. Dataset bawaan berukuran kecil dan hanya ditujukan untuk menguji pipeline. Model yang dilatih dengan data sedikit dapat menghafal contoh, memberikan jawaban tidak akurat, atau menghasilkan teks berulang. EL belum setara model bahasa skala besar dan belum disiapkan untuk penggunaan produksi.

## Key Features

| Area | Fitur | Keterangan |
|---|---|---|
| Tokenizer | Word-level tokenizer | Special tokens, vocabulary, dan penambahan token secara append-only. |
| Model | Decoder-only Transformer | Causal multi-head self-attention, positional embedding, residual connection, dan LayerNorm. |
| Training | PyTorch training loop | AdamW / Adam / SGD, gradient accumulation, gradient clipping, scheduler, dan early stopping. |
| Checkpoint | Best & last | Menyimpan checkpoint terbaik dan terbaru serta mendukung resume training. |
| Evaluation | Model metrics | Loss, perplexity, token accuracy, exact match, dan token F1. |
| Dataset tools | JSONL validation | Memeriksa format, duplikasi, overlap split, dan manifest SHA-256. |
| Inference | Terminal chat | Generate jawaban dari checkpoint tanpa API eksternal. |
| Configuration | YAML | Pengaturan model, training, tokenizer, path, dan generation terpusat. |

## Architecture

EL menggunakan pendekatan **autoregressive language modeling**. Model belajar memprediksi token berikutnya berdasarkan token-token sebelumnya.

```mermaid
flowchart TD
    A[Dataset JSONL<br/>input + output] --> B[Dataset Loader]
    B --> C[Tokenizer<br/>text → token IDs]
    C --> D[Token + Position Embedding]
    D --> E[Transformer Decoder Blocks]
    E --> F[Output Projection]
    F --> G[Next-token Prediction]
    G --> H[Loss Calculation]
    H --> I[Backpropagation + Optimizer]
    I --> J[Checkpoint<br/>best.pt / last.pt]
    J --> K[Inference Generator]
    K --> L[EL Terminal Chat]
```

### Alur proses

1. **Dataset** — menyiapkan contoh `input` dan `output` sebagai materi pembelajaran.
2. **Tokenizer** — memecah teks menjadi token dan mengubah token menjadi angka.
3. **Embedding** — mengubah token ID menjadi vektor dan menambahkan informasi posisi.
4. **Transformer Decoder** — mempelajari hubungan antartoken dengan causal self-attention. Setiap posisi hanya dapat memperhatikan token sebelumnya dan dirinya sendiri.
5. **Output projection** — menghasilkan skor kemungkinan untuk token berikutnya.
6. **Loss & backpropagation** — menghitung kesalahan prediksi dan gradien untuk memperbarui bobot model.
7. **Checkpoint** — menyimpan bobot dan informasi yang diperlukan untuk melanjutkan atau menggunakan model.
8. **Inference** — menghasilkan token satu per satu sampai batas token tercapai atau kondisi berhenti terpenuhi.

EL adalah model decoder autoregresif, bukan database pengetahuan. Secara default EL tidak melakukan pencarian internet, retrieval dokumen, atau pemanggilan tools.

## Project Structure

Struktur kode dipisahkan ke dalam package `src/el/` agar modul aplikasi tidak bercampur dengan dataset, konfigurasi, file runtime, dan dokumentasi.

```text
EL/
├── src/
│   └── el/
│       ├── __init__.py
│       ├── cli.py
│       ├── tokenizer/
│       │   ├── __init__.py
│       │   └── tokenizer.py
│       ├── model/
│       │   ├── __init__.py
│       │   ├── neural_network.py
│       │   ├── embeddings.py
│       │   ├── attention.py
│       │   ├── feedforward.py
│       │   ├── transformer_block.py
│       │   └── language_model.py
│       ├── training/
│       │   ├── __init__.py
│       │   ├── dataset_io.py
│       │   ├── dataset_loader.py
│       │   ├── optimizer.py
│       │   ├── checkpoint.py
│       │   └── trainer.py
│       ├── inference/
│       │   ├── __init__.py
│       │   └── generator.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   └── evaluator.py
│       └── utilities/
│           ├── __init__.py
│           ├── config.py
│           ├── logger.py
│           └── seed_data.py
│
├── config/
│   └── config.yaml
├── datasets/
│   ├── train.jsonl
│   ├── validation.jsonl
│   ├── test.jsonl
│   └── README.md
├── storage/
│   ├── checkpoints/
│   └── tokenizer/
├── logs/
├── tests/
│   └── test_dataset_io.py
├── main.py
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

### Struktur modular

- **Kode aplikasi terpusat:** seluruh source code berada di `src/el/`.
- **Batas tanggung jawab jelas:** `model/` mengurus arsitektur, `training/` mengurus proses belajar, dan `inference/` mengurus penggunaan model.
- **Mudah diuji:** pengujian berada di `tests/`.
- **Konfigurasi terpisah:** parameter eksperimen dikelola melalui file YAML.
- **Data dan artefak terpisah:** dataset, checkpoint, vocabulary, dan log tidak bercampur dengan source code.
- **Siap dikembangkan sebagai package:** `pyproject.toml` memungkinkan instalasi editable dan menyediakan perintah `el-ai`.

## Requirements

- Python **3.9 atau lebih baru** (Python 3.11/3.12 direkomendasikan).
- pip dan virtual environment.
- PyTorch 2.x.
- NumPy.
- PyYAML.
- RAM 4 GB atau lebih untuk mencoba konfigurasi kecil. Kebutuhan aktual bergantung pada ukuran model dan dataset.
- GPU NVIDIA/CUDA bersifat opsional. EL juga dapat dijalankan di CPU.

Periksa instalasi Python:

```bash
python --version
python -m pip --version
```

## Getting Started

Semua perintah dijalankan dari **folder utama `EL/`**.

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/EL.git
cd EL
```

Ganti `USERNAME/EL` dengan alamat repository GitHub milik Anda.

### 2. Create Virtual Environment

**Windows — PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Jika PowerShell memblokir aktivasi environment:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**Windows — Command Prompt:**

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika ingin memasang PyTorch CPU secara eksplisit, gunakan instruksi instalasi yang sesuai dengan sistem operasi dari [situs resmi PyTorch](https://pytorch.org/get-started/locally/).

Pastikan dependensi lainnya terpasang:

```bash
pip install numpy PyYAML
```

### 4. Setup Project

```bash
python main.py setup
```

Perintah ini menyiapkan direktori runtime dan membuat dataset contoh jika file dataset belum tersedia. File yang sudah ada tidak ditimpa.

### 5. Check Configuration and Dataset

```bash
python main.py status
python main.py add-data
```

`status` menampilkan informasi konfigurasi, dataset, dan checkpoint. `add-data` memeriksa format JSONL, input duplikat, overlap antarsplit, serta informasi vocabulary.

### 6. Train Model

```bash
python main.py train
```

EL akan membaca konfigurasi dari `config/config.yaml`, membangun tokenizer dan model, menjalankan training, melakukan validasi, lalu menyimpan checkpoint.

### 7. Evaluate Model

```bash
python main.py evaluate
```

Evaluasi dilakukan pada split train, validation, dan test yang tersedia.

### 8. Chat with EL

```bash
python main.py chat
```

Ketik pertanyaan pada prompt `Kamu >`. Ketik `keluar` untuk mengakhiri sesi.

> **Recommended workflow:** `setup` → siapkan dataset → `add-data` → `train` → `evaluate` → `chat`.

## Command Reference

| Command | Fungsi |
|---|---|
| `python main.py setup` | Membuat folder runtime dan dataset contoh yang belum tersedia. |
| `python main.py status` | Menampilkan status konfigurasi, dataset, dan checkpoint. |
| `python main.py add-data` | Memvalidasi dataset dan menampilkan perubahan vocabulary/data. |
| `python main.py train` | Memulai training baru. Menolak menimpa checkpoint yang sudah ada. |
| `python main.py train --force` | Memulai training dari nol dan mengganti checkpoint lama. Backup dahulu. |
| `python main.py resume` | Melanjutkan training dari checkpoint terakhir. |
| `python main.py resume --epochs 30` | Menambahkan 30 epoch training. |
| `python main.py evaluate` | Menghitung metrik pada dataset. |
| `python main.py chat` | Membuka sesi chat terminal. |

### Additional Options

```bash
python main.py chat --checkpoint best
python main.py chat --checkpoint last --temperature 0 --max-tokens 30
python main.py evaluate --checkpoint best --samples 10
python main.py --config config/config.yaml status
```

Saat training, tekan `Ctrl+C` untuk menghentikan proses. Checkpoint dari epoch yang telah selesai tetap tersimpan. Gunakan `python main.py resume` untuk melanjutkan.

### Chat Commands

| Perintah | Fungsi |
|---|---|
| `/temp 0.7` | Mengubah temperature sampling. |
| `/topk 10` | Membatasi kandidat token menjadi top-k. |
| `/max 40` | Mengubah jumlah maksimum token baru. |
| `/info` | Menampilkan pengaturan generation saat ini. |
| `/help` | Menampilkan bantuan perintah chat. |
| `keluar` | Mengakhiri sesi chat. |

## Dataset Guide

Folder `datasets/` menggunakan format **JSONL** (*JSON Lines*): satu objek JSON untuk setiap baris. Jangan menyimpan seluruh record sebagai satu array JSON.

### Dataset Files

| File | Kegunaan | Catatan |
|---|---|---|
| `train.jsonl` | Memperbarui bobot model. | Berisi contoh training. |
| `validation.jsonl` | Memantau kemampuan generalisasi selama training. | Tidak digunakan sebagai data training utama. |
| `test.jsonl` | Evaluasi akhir. | Simpan untuk evaluasi setelah pemilihan konfigurasi. |

### Record Format

```json
{"ai_name":"EL","input":"Apa itu internet?","output":"Internet adalah jaringan global yang menghubungkan perangkat."}
{"ai_name":"EL","input":"Siapa nama AI ini?","output":"Nama AI ini adalah EL."}
```

Arti setiap field:

- `ai_name`: metadata identitas dataset; isi dengan `EL`.
- `input`: pertanyaan, instruksi, atau prompt.
- `output`: jawaban target yang diharapkan.

**Catatan:** hanya `input` dan `output` yang digunakan sebagai teks training. `ai_name` adalah metadata dan tidak otomatis disisipkan ke prompt model. `input` dan `output` harus berupa teks yang tidak kosong; batas saat ini 2.000 karakter untuk setiap kolom.

### Add Your Own Dataset

1. Buka `datasets/train.jsonl` menggunakan VS Code atau editor teks.
2. Tambahkan satu record JSON baru pada baris paling bawah.
3. Pastikan menggunakan tanda kutip ganda dan format JSON valid.
4. Pastikan `ai_name` bernilai `EL`.
5. Simpan file menggunakan encoding UTF-8.
6. Jalankan pemeriksaan dataset:

```bash
python main.py add-data
```

7. Jika sudah memiliki checkpoint dan ingin melanjutkan pembelajaran:

```bash
python main.py resume --epochs 30
```

Untuk memulai ulang dari awal:

```bash
python main.py train --force
```

### Dataset Quality Checklist

- [ ] Jawaban benar, jelas, konsisten, dan relevan dengan tujuan model.
- [ ] Pertanyaan memiliki variasi bahasa dan cara penyampaian.
- [ ] Tidak ada duplikasi berlebihan atau jawaban yang saling bertentangan.
- [ ] Train, validation, dan test memiliki pemisahan yang tepat.
- [ ] Pertanyaan yang sama tidak tersebar di split berbeda.
- [ ] Tidak ada password, API key, data rahasia, atau informasi pribadi.
- [ ] Anda memiliki hak untuk menggunakan seluruh data.
- [ ] Dataset sudah di-backup sebelum perubahan besar.

`add-data` membantu mendeteksi kesalahan format, duplikasi input, dan overlap sederhana. Pemeriksaan otomatis ini bukan jaminan bahwa seluruh data bebas bias atau kesalahan fakta.

## Configuration

Pengaturan utama berada di `config/config.yaml`. File ini memisahkan konfigurasi eksperimen dari source code.

| Bagian | Parameter penting | Kegunaan |
|---|---|---|
| `paths` | `datasets_dir`, `train_file`, `checkpoint_dir`, `tokenizer_dir`, `log_dir` | Lokasi dataset dan artefak runtime. |
| `tokenizer` | `max_vocab_size`, `min_frequency`, `lowercase` | Mengatur vocabulary dan tokenisasi. |
| `model` | `embedding_dim`, `num_layers`, `num_heads`, `context_length`, `ff_dim`, `dropout`, `activation` | Mengatur ukuran dan arsitektur Transformer. |
| `training` | `optimizer`, `learning_rate`, `batch_size`, `epochs`, `grad_clip`, `patience`, `device` | Mengatur proses training. |
| `generation` | `checkpoint`, `max_new_tokens`, `temperature`, `top_k` | Mengatur cara model menghasilkan jawaban. |

### Configuration Notes

- `embedding_dim` harus habis dibagi `num_heads`.
- `batch_size` yang lebih kecil dapat membantu saat RAM/VRAM terbatas.
- `context_length` menentukan panjang konteks token yang dapat diproses.
- `temperature` mengatur variasi sampling; nilai `0` digunakan untuk pemilihan yang lebih deterministik/greedy sesuai implementasi generator.
- `top_k: 0` menonaktifkan pembatasan top-k.
- Perubahan arsitektur setelah training memerlukan training dari awal dengan konfigurasi yang konsisten.
- Vocabulary dapat diperbesar secara append-only agar ID token lama tetap terjaga. Perubahan ukuran parameter dapat menyebabkan optimizer direset.

Untuk perangkat dengan resource terbatas, mulai dari konfigurasi kecil. Ubah satu atau dua parameter dalam satu eksperimen, lalu bandingkan hasil evaluasi.

## Evaluation Metrics

EL menyediakan metrik berikut:

| Metric | Makna | Cara membaca |
|---|---|---|
| Loss | Besarnya kesalahan prediksi token. | Umumnya lebih rendah lebih baik. |
| Perplexity | Ukuran ketidakpastian model saat memprediksi token. | Umumnya lebih rendah lebih baik. |
| Token accuracy | Proporsi token yang diprediksi tepat. | Lebih tinggi biasanya lebih baik. |
| Exact match | Proporsi hasil generation yang sama persis dengan target. | Ketat; perbedaan satu token dapat membuat hasil tidak cocok. |
| Token F1 | Keseimbangan precision dan recall pada token jawaban. | Membantu melihat kemiripan token, bukan kebenaran faktual. |

Jangan menilai kualitas model hanya dari satu metrik. Jika hasil train jauh lebih baik daripada validation/test, model mungkin mengalami *overfitting*. Periksa juga contoh jawaban secara manual.

## Checkpoints, Tokenizer & Logs

Folder runtime akan berisi artefak seperti berikut setelah aplikasi dijalankan:

```text
storage/
├── checkpoints/
│   ├── best.pt
│   ├── last.pt
│   └── data_manifest.json
└── tokenizer/
    └── vocab.json

logs/
└── el.log
```

- `best.pt`: model dari epoch dengan validation loss terbaik.
- `last.pt`: checkpoint terbaru untuk melanjutkan training.
- `data_manifest.json`: membantu membandingkan dataset saat ini dengan dataset pada training sebelumnya.
- `vocab.json`: menyimpan vocabulary tokenizer.
- `el.log`: catatan aktivitas dan informasi proses.

Checkpoint dan artefak runtime diabaikan oleh `.gitignore` agar file besar atau hasil eksperimen lokal tidak otomatis masuk ke repository. Backup `datasets/` dan `storage/` secara terpisah jika ingin menjaga hasil training.

## Testing

Jalankan unit test dari root project:

```bash
python -m unittest discover -s tests -v
```

Tes yang tersedia memeriksa pembacaan dataset JSONL, validasi metadata, dan kompatibilitas record lama tanpa field `ai_name`.

## Troubleshooting

<details>
<summary><strong>ModuleNotFoundError: No module named 'torch'</strong></summary>

Aktifkan virtual environment lalu jalankan:

```bash
pip install -r requirements.txt
```

</details>

<details>
<summary><strong>ModuleNotFoundError: No module named 'yaml'</strong></summary>

```bash
pip install PyYAML
```

</details>

<details>
<summary><strong>CUDA tidak tersedia</strong></summary>

Ubah `training.device` menjadi `auto` atau `cpu` di `config/config.yaml`. Pastikan instalasi PyTorch sesuai dengan driver dan versi CUDA perangkat jika ingin menggunakan GPU.

</details>

<details>
<summary><strong>RAM atau VRAM tidak cukup</strong></summary>

Turunkan `batch_size`, `embedding_dim`, `num_layers`, `context_length`, atau `ff_dim`. Tutup aplikasi lain yang menggunakan memori, lalu jalankan ulang eksperimen.

</details>

<details>
<summary><strong>Dataset tidak terbaca</strong></summary>

Pastikan file menggunakan UTF-8, satu objek JSON per baris, dan `input` serta `output` berisi teks. Jalankan `python main.py add-data` untuk melihat baris yang bermasalah.

</details>

<details>
<summary><strong>Checkpoint tidak cocok dengan konfigurasi</strong></summary>

Gunakan arsitektur yang sama dengan checkpoint. Jika ingin mengubah arsitektur, backup checkpoint lama lalu mulai training baru dengan:

```bash
python main.py train --force
```

</details>

<details>
<summary><strong>Jawaban berulang atau tidak relevan</strong></summary>

Periksa variasi dan kualitas dataset, duplikasi input, ukuran vocabulary, context length, serta hasil validation/test. Dataset kecil sangat mudah membuat model menghafal contoh.

</details>

## Roadmap

Berikut beberapa arah pengembangan untuk iterasi selanjutnya:

- [ ] Tokenizer subword seperti BPE atau SentencePiece.
- [ ] Dataset streaming dan sharding untuk data yang lebih besar.
- [ ] Mixed precision dan optimasi penggunaan GPU.
- [ ] Profiling waktu training dan penggunaan memori.
- [ ] Format data percakapan multi-turn.
- [ ] Retrieval-Augmented Generation (RAG) untuk menjawab berdasarkan dokumen.
- [ ] API inference menggunakan FastAPI.
- [ ] Automated regression test dan safety evaluation.
- [ ] Monitoring, versioning dataset/model, dan deployment hardening.

Roadmap tersebut merupakan rencana pengembangan, bukan fitur yang sudah tersedia saat ini.

## Contributing

Kontribusi, ide, laporan bug, dan saran pengembangan sangat terbuka.

1. Fork repository.
2. Buat branch baru: `git checkout -b feature/nama-fitur`.
3. Lakukan perubahan dengan menjaga pemisahan tanggung jawab modul.
4. Jalankan test:

```bash
python -m unittest discover -s tests -v
```

5. Commit perubahan dan buat Pull Request dengan penjelasan yang jelas.

Untuk perubahan arsitektur atau format dataset, sertakan alasan, dampak terhadap checkpoint lama, dan cara menguji perubahan tersebut.

## License

Pilih dan tambahkan file `LICENSE` sebelum mendistribusikan repository secara publik. Pastikan hak penggunaan seluruh dataset dan dependensi telah diperiksa. Repository ini belum menyertakan file lisensi.

## Project Status & Disclaimer

EL merupakan proyek eksperimen untuk pembelajaran dan pengembangan. Tidak ada jaminan bahwa output model benar, aman, atau sesuai untuk keputusan penting. Evaluasi hasil secara mandiri dan jangan memasukkan data sensitif ke dataset.

---

<div align="center">

**EL — Learn the internals. Build your own language model.**

Made for learning, experimentation, and continuous improvement.

</div>