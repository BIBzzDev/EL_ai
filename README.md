 <div align="center">

# EL AI — Experimental Language Model

### Build · Train · Evaluate · Generate

**An experimental decoder-only Transformer language model built from scratch with Python and PyTorch.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Version](https://img.shields.io/badge/Version-2.0.0-blue)](pyproject.toml)
[![Status](https://img.shields.io/badge/Status-Experimental-orange)](#project-status)

**EL AI is a local language model project designed to explore the internal mechanisms of modern language models, including tokenization, Transformer architecture, model training, checkpoint management, evaluation, and autoregressive text generation.**

[Overview](#overview) · [Architecture](#architecture) · [Installation](#installation) · [Dataset](#dataset-system) · [Commands](#command-reference)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Project Goals](#project-goals)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [How EL AI Works](#how-el-ai-works)
- [Model Architecture](#model-architecture)
- [Tokenizer System](#tokenizer-system)
- [Dataset System](#dataset-system)
- [Training Pipeline](#training-pipeline)
- [Checkpoint Management](#checkpoint-management)
- [Inference and Text Generation](#inference-and-text-generation)
- [Configuration](#configuration)
- [Installation](#installation)
- [Getting Started](#getting-started)
- [Command Reference](#command-reference)
- [Adding New Knowledge](#adding-new-knowledge)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

**EL AI (Experimental Language Model)** adalah proyek pengembangan *language model* berbasis neural network yang dibangun menggunakan Python dan PyTorch.

Proyek ini mengimplementasikan arsitektur **Decoder-only Transformer** dengan pendekatan *autoregressive language modeling*. Model dilatih menggunakan pasangan teks `input` dan `output` dari dataset lokal untuk mempelajari pola bahasa dan menghasilkan token berikutnya berdasarkan konteks sebelumnya.

Berbeda dengan aplikasi chatbot yang hanya menghubungkan pengguna ke API AI eksternal, EL AI memiliki komponen inti model bahasa sendiri.

Komponen tersebut mencakup:

- Custom word-level tokenizer.
- Vocabulary management.
- Token dan positional embedding.
- Causal multi-head self-attention.
- Transformer decoder blocks.
- Feed-forward network.
- Language model output projection.
- Training engine berbasis PyTorch.
- Optimizer dan learning rate scheduler.
- Validation dan checkpoint management.
- Text generation dan inference engine.
- Dataset validation dan fingerprinting.

EL AI dirancang agar dapat dikembangkan secara bertahap. Dataset dapat ditambahkan tanpa harus selalu membangun ulang seluruh proyek, sedangkan vocabulary memiliki mekanisme penambahan token yang mempertahankan ID token lama.

### Project Information

| Property | Value |
|---|---|
| Project | EL AI |
| Full Name | Experimental Language Model |
| Package Name | `el-ai` |
| Current Version | `2.0.0` |
| Language | Python |
| Deep Learning Framework | PyTorch |
| Architecture | Decoder-only Transformer |
| Tokenizer | Custom Word-level Tokenizer |
| Configuration | YAML |
| Dataset Format | JSONL |
| Interface | Command-line Interface |
| Execution | Local |
| External AI API | Not required |

## Project Goals

EL AI dikembangkan dengan beberapa tujuan utama.

### 1. Understand Language Model Internals

Memahami bagaimana model bahasa bekerja dari proses paling dasar, mulai dari teks mentah, tokenisasi, embedding, attention, hingga prediksi token berikutnya.

### 2. Build a Transformer from Scratch

Mengimplementasikan komponen utama Transformer menggunakan PyTorch tanpa menjadikan model pretrained sebagai fondasi utama.

### 3. Local Model Training

Menyediakan sistem training yang dapat dijalankan pada perangkat lokal, baik menggunakan CPU maupun GPU NVIDIA yang mendukung CUDA.

### 4. Modular Architecture

Memisahkan komponen tokenizer, model, training, inference, evaluation, dan utilities agar setiap bagian dapat dikembangkan secara independen.

### 5. Expandable Dataset

Memudahkan pengguna menambahkan data pembelajaran melalui file JSONL tanpa harus mengubah source code utama.

### 6. Continuous Development

Menyiapkan fondasi untuk pengembangan berikutnya, seperti tokenizer subword, dataset yang lebih besar, optimasi training, dan sistem retrieval.

## Key Features

| Component | Description |
|---|---|
| Custom Tokenizer | Mengubah teks menjadi token ID dan sebaliknya. |
| Vocabulary Builder | Membangun vocabulary dari dataset training. |
| Special Tokens | Mendukung PAD, UNK, BOS, EOS, dan SEP. |
| Vocabulary Expansion | Menambahkan token baru tanpa mengubah ID token lama. |
| Transformer Decoder | Menggunakan causal multi-head self-attention. |
| Positional Embedding | Memberikan informasi posisi pada setiap token. |
| Feed-Forward Network | Memproses representasi hasil attention. |
| Weight Tying | Menggunakan kembali bobot token embedding pada output projection. |
| Training Engine | Melatih model menggunakan PyTorch. |
| Multiple Optimizers | Mendukung AdamW, Adam, dan SGD. |
| Learning Rate Scheduler | Mendukung cosine dan constant schedule. |
| Gradient Accumulation | Mengakumulasi gradien sebelum optimizer step. |
| Gradient Clipping | Membatasi nilai gradien selama training. |
| Early Stopping | Menghentikan training ketika validation loss tidak membaik sesuai konfigurasi. |
| Checkpoint System | Menyimpan checkpoint best dan last. |
| Resume Training | Melanjutkan training dari checkpoint terakhir. |
| Dataset Validation | Memeriksa format JSONL dan data yang tidak valid. |
| Dataset Manifest | Menggunakan SHA-256 untuk mendeteksi perubahan dataset. |
| Evaluation | Menguji model menggunakan dataset train, validation, dan test. |
| Text Generation | Menghasilkan teks secara autoregresif. |
| CLI | Menjalankan seluruh proses melalui terminal. |

## Technology Stack

EL AI menggunakan beberapa teknologi utama.

| Technology | Purpose |
|---|---|
| Python 3.9+ | Bahasa pemrograman utama. |
| PyTorch 2.x | Neural network dan proses training. |
| NumPy | Komputasi numerik. |
| PyYAML | Membaca konfigurasi YAML. |
| JSON / JSONL | Penyimpanan vocabulary dan dataset. |
| SHA-256 | Fingerprinting dataset. |
| Setuptools | Packaging dan instalasi project. |

### Dependencies

Dependency utama yang digunakan:

```text
torch>=2.0.0,<3.0.0
numpy>=1.23,<3.0
PyYAML>=6.0,<7.0
```

Seluruh dependency tersebut tercantum di `requirements.txt` dan `pyproject.toml`.

## System Architecture

EL AI menggunakan arsitektur modular dengan beberapa lapisan tanggung jawab.

Secara umum, sistem dibagi menjadi enam bagian:

1. **Interface Layer** — menerima perintah pengguna melalui CLI.
2. **Configuration Layer** — membaca dan memvalidasi konfigurasi aplikasi.
3. **Data Layer** — membaca, memvalidasi, dan menyiapkan dataset.
4. **Model Layer** — menjalankan tokenizer dan Transformer.
5. **Training Layer** — mengoptimalkan parameter model dan mengelola checkpoint.
6. **Inference Layer** — memuat model terlatih dan menghasilkan jawaban.

### High-Level Architecture

```mermaid
flowchart TD
    USER[User]
    CLI[Command Line Interface]
    CONFIG[Configuration Manager]

    DATA[JSONL Dataset]
    VALIDATOR[Dataset Validator]
    TOKENIZER[Tokenizer]
    VOCAB[Vocabulary]

    MODEL[Language Model]
    EMBEDDING[Token and Position Embedding]
    TRANSFORMER[Transformer Decoder]
    OUTPUT[Output Projection]

    TRAINER[Training Engine]
    OPTIMIZER[Optimizer and Scheduler]
    EVALUATOR[Evaluation Engine]

    CHECKPOINT[Checkpoint Manager]
    INFERENCE[Inference Generator]
    RESPONSE[Generated Response]

    USER --> CLI
    CLI --> CONFIG
    CLI --> DATA

    DATA --> VALIDATOR
    VALIDATOR --> TOKENIZER
    TOKENIZER --> VOCAB
    TOKENIZER --> MODEL

    MODEL --> EMBEDDING
    EMBEDDING --> TRANSFORMER
    TRANSFORMER --> OUTPUT

    OUTPUT --> TRAINER
    TRAINER --> OPTIMIZER
    OPTIMIZER --> TRAINER

    TRAINER --> EVALUATOR
    TRAINER --> CHECKPOINT

    CHECKPOINT --> INFERENCE
    INFERENCE --> MODEL
    MODEL --> RESPONSE
    RESPONSE --> USER

    CONFIG --> TOKENIZER
    CONFIG --> MODEL
    CONFIG --> TRAINER
    CONFIG --> INFERENCE
```

Diagram tersebut menggambarkan hubungan utama komponen. Dalam implementasi sebenarnya, setiap perintah CLI menjalankan jalur proses yang berbeda. Contohnya, `status` tidak menjalankan training, sedangkan `chat` memuat checkpoint yang sudah tersedia.

## Project Structure

Berikut struktur direktori utama repository EL AI.

```text
EL_ai/
│
├── config/
│   └── config.yaml
│
├── datasets/
│   ├── train.jsonl
│   ├── validation.jsonl
│   ├── test.jsonl
│   └── README.md
│
├── logs/
│
├── src/
│   └── el/
│       ├── __init__.py
│       ├── cli.py
│       │
│       ├── tokenizer/
│       │   ├── __init__.py
│       │   └── tokenizer.py
│       │
│       ├── model/
│       │   ├── __init__.py
│       │   ├── neural_network.py
│       │   ├── embeddings.py
│       │   ├── attention.py
│       │   ├── feedforward.py
│       │   ├── transformer_block.py
│       │   └── language_model.py
│       │
│       ├── training/
│       │   ├── __init__.py
│       │   ├── dataset_io.py
│       │   ├── dataset_loader.py
│       │   ├── optimizer.py
│       │   ├── checkpoint.py
│       │   └── trainer.py
│       │
│       ├── inference/
│       │   ├── __init__.py
│       │   └── generator.py
│       │
│       ├── evaluation/
│       │   ├── __init__.py
│       │   └── evaluator.py
│       │
│       └── utilities/
│           ├── __init__.py
│           ├── config.py
│           ├── logger.py
│           └── seed_data.py
│
├── storage/
│   ├── checkpoints/
│   └── tokenizer/
│
├── tests/
│   └── test_dataset_io.py
│
├── main.py
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

### Root Directory

| File / Folder | Responsibility |
|---|---|
| `config/` | Menyimpan konfigurasi utama aplikasi. |
| `datasets/` | Menyimpan dataset training, validation, dan testing. |
| `logs/` | Menyimpan log aktivitas aplikasi. |
| `src/` | Menyimpan seluruh source code Python. |
| `storage/` | Menyimpan checkpoint dan vocabulary hasil training. |
| `tests/` | Menyimpan unit test. |
| `main.py` | Launcher untuk menjalankan CLI. |
| `pyproject.toml` | Metadata package, dependency, dan CLI entry point. |
| `requirements.txt` | Daftar dependency Python. |
| `.gitignore` | Mengatur file yang tidak perlu dimasukkan ke Git. |

### 1. Tokenizer Module

Lokasi:

```text
src/el/tokenizer/
├── __init__.py
└── tokenizer.py
```

Tokenizer bertanggung jawab mengubah teks menjadi representasi numerik yang dapat diproses oleh neural network.

Tugas utamanya:

- Memecah teks menjadi token.
- Membangun vocabulary dari dataset.
- Mengubah token menjadi token ID.
- Mengubah token ID menjadi teks.
- Menyimpan dan memuat vocabulary.
- Menambahkan token baru tanpa mengubah ID token lama.

Tokenizer ini menggunakan pendekatan **word-level tokenization**, bukan BPE atau SentencePiece.

### 2. Model Module

Lokasi:

```text
src/el/model/
├── __init__.py
├── neural_network.py
├── embeddings.py
├── attention.py
├── feedforward.py
├── transformer_block.py
└── language_model.py
```

Folder ini merupakan inti arsitektur neural network EL AI.

| File | Responsibility |
|---|---|
| `neural_network.py` | Menyediakan komponen dasar neural network yang digunakan model. |
| `embeddings.py` | Mengubah token ID menjadi token embedding dan menambahkan positional information. |
| `attention.py` | Mengimplementasikan causal multi-head self-attention. |
| `feedforward.py` | Mengimplementasikan feed-forward network. |
| `transformer_block.py` | Menggabungkan attention, feed-forward, normalization, dan residual connection. |
| `language_model.py` | Menggabungkan seluruh komponen menjadi model bahasa utama. |

**`language_model.py` adalah pusat model.** File ini menerima token ID, memprosesnya melalui Transformer blocks, lalu menghasilkan logits untuk memprediksi token berikutnya.

### 3. Training Module

Lokasi:

```text
src/el/training/
├── __init__.py
├── dataset_io.py
├── dataset_loader.py
├── optimizer.py
├── checkpoint.py
└── trainer.py
```

Folder ini bertanggung jawab atas seluruh proses pembelajaran model.

| File | Responsibility |
|---|---|
| `dataset_io.py` | Membaca, memvalidasi, dan memeriksa dataset JSONL. |
| `dataset_loader.py` | Mengubah contoh dataset menjadi batch yang dapat digunakan model. |
| `optimizer.py` | Membangun optimizer, mengatur weight decay, dan learning rate. |
| `checkpoint.py` | Menyimpan serta memuat checkpoint model. |
| `trainer.py` | Menjalankan training loop, validation, dan resume training. |

`trainer.py` menghubungkan dataset, tokenizer, model, optimizer, evaluator, dan checkpoint manager.

### 4. Inference Module

Lokasi:

```text
src/el/inference/
├── __init__.py
└── generator.py
```

Inference digunakan setelah model selesai dilatih.

Tanggung jawabnya:

- Memuat checkpoint.
- Memulihkan tokenizer.
- Membangun model sesuai konfigurasi checkpoint.
- Mengubah pertanyaan menjadi token ID.
- Menjalankan autoregressive generation.
- Mengubah hasil token menjadi teks.

### 5. Evaluation Module

Lokasi:

```text
src/el/evaluation/
├── __init__.py
└── evaluator.py
```

Evaluation digunakan untuk memeriksa performa model.

Proses evaluasi membantu mengetahui apakah model mampu mempelajari pola dari dataset dan bagaimana performanya pada data validation maupun test.

### 6. Utilities Module

Lokasi:

```text
src/el/utilities/
├── __init__.py
├── config.py
├── logger.py
└── seed_data.py
```

| File | Responsibility |
|---|---|
| `config.py` | Membaca konfigurasi YAML dan menyediakan akses path. |
| `logger.py` | Mengatur logging ke terminal dan file. |
| `seed_data.py` | Membuat dataset awal jika dataset belum tersedia. |

### 7. Configuration Directory

Lokasi:

```text
config/
└── config.yaml
```

File ini menjadi pusat pengaturan model dan aplikasi.

Dengan konfigurasi terpusat, pengguna dapat mengubah ukuran model, optimizer, learning rate, batch size, jumlah epoch, dan parameter generation tanpa harus mengubah banyak file Python.

### 8. Dataset Directory

Lokasi:

```text
datasets/
├── train.jsonl
├── validation.jsonl
├── test.jsonl
└── README.md
```

Folder ini menyimpan seluruh materi pembelajaran model.

- `train.jsonl` digunakan untuk memperbarui bobot model.
- `validation.jsonl` digunakan untuk memantau performa selama training.
- `test.jsonl` digunakan untuk evaluasi akhir.

### 9. Storage Directory

Lokasi:

```text
storage/
├── checkpoints/
└── tokenizer/
```

Folder ini menyimpan artefak hasil training.

Contoh file yang akan dibuat ketika model dilatih:

```text
storage/
├── checkpoints/
│   ├── best.pt
│   ├── last.pt
│   └── data_manifest.json
│
└── tokenizer/
    └── vocab.json
```

File tersebut merupakan hasil runtime dan tidak harus tersedia sebelum training pertama.

## How EL AI Works

Bagian ini menjelaskan bagaimana data bergerak dari dataset sampai menjadi jawaban yang dihasilkan model.

### Step 1 — Dataset Input

Model menerima contoh berupa pasangan pertanyaan dan jawaban.

```json
{
  "ai_name": "EL",
  "input": "Apa itu Python?",
  "output": "Python adalah bahasa pemrograman tingkat tinggi."
}
```

Setiap record menjadi salah satu contoh pembelajaran.

### Step 2 — Tokenization

Tokenizer memecah teks menjadi token.

Contoh konseptual:

```text
Input:
Apa itu Python?

Tokens:
["apa", "itu", "python", "?"]
```

Setiap token kemudian dipetakan ke ID dalam vocabulary.

```text
Tokens:
["apa", "itu", "python", "?"]

Token IDs:
[15, 42, 108, 7]
```

Angka di atas hanya ilustrasi. ID aktual bergantung pada vocabulary hasil training.

### Step 3 — Special Tokens

EL AI memiliki lima special tokens:

| Token | Function |
|---|---|
| `<pad>` | Mengisi posisi kosong agar panjang sequence seragam. |
| `<unk>` | Menandai token yang tidak dikenal. |
| `<bos>` | Menandai awal sequence. |
| `<eos>` | Menandai akhir sequence. |
| `<sep>` | Memisahkan pertanyaan dan jawaban. |

Secara konseptual, format sequence pembelajaran menjadi:

```text
<BOS> pertanyaan <SEP> jawaban <EOS>
```

### Step 4 — Embedding

Token ID diubah menjadi vektor numerik menggunakan embedding layer.

Model juga menambahkan positional information agar Transformer dapat membedakan posisi setiap token.

### Step 5 — Transformer Processing

Representasi token diproses melalui beberapa Transformer decoder blocks.

Di dalam setiap block terdapat:

- Layer normalization.
- Multi-head causal self-attention.
- Residual connection.
- Feed-forward network.
- Dropout.

Causal attention memastikan sebuah posisi tidak dapat melihat token masa depan.

### Step 6 — Next Token Prediction

Setelah melewati seluruh Transformer blocks, model menghasilkan logits untuk setiap token dalam vocabulary.

Logits digunakan untuk menghitung kemungkinan token berikutnya dan menentukan prediksi model.

### Step 7 — Loss Calculation

Selama training, prediksi model dibandingkan dengan target token.

EL menggunakan cross-entropy loss dengan mekanisme `IGNORE_INDEX` untuk mengabaikan posisi yang tidak dihitung sebagai target.

Pada konfigurasi bawaan, `loss_on_answer_only` bernilai `true`, sehingga loss difokuskan pada token jawaban.

### Step 8 — Backpropagation

Gradien dihitung menggunakan backpropagation.

Optimizer kemudian memperbarui parameter model agar prediksi berikutnya menjadi lebih baik.

### Step 9 — Checkpoint

Setelah training berjalan, model menyimpan checkpoint.

- `best.pt` menyimpan checkpoint dengan validation loss terbaik.
- `last.pt` menyimpan kondisi training terbaru.

### Step 10 — Inference

Ketika pengguna menjalankan chat, EL memuat checkpoint, memproses pertanyaan, kemudian menghasilkan token satu per satu hingga mencapai kondisi berhenti.

## Model Architecture

EL AI menggunakan **Decoder-only Transformer** dengan pendekatan autoregressive, terinspirasi dari arsitektur GPT.

### Architecture Components

| Component | Function |
|---|---|
| Token Embedding | Mengubah token ID menjadi representasi vektor. |
| Positional Embedding | Memberikan informasi posisi token. |
| Multi-Head Attention | Mempelajari hubungan antartoken. |
| Causal Mask | Mencegah model melihat token masa depan. |
| Feed-Forward Network | Memproses representasi hasil attention. |
| Residual Connection | Mempertahankan informasi dari layer sebelumnya. |
| Layer Normalization | Menstabilkan proses pembelajaran. |
| Output Projection | Menghasilkan logits untuk prediksi token berikutnya. |

### Default Model Configuration

Konfigurasi bawaan pada `config/config.yaml`:

| Parameter | Default | Description |
|---|---:|---|
| `embedding_dim` | 128 | Dimensi embedding. |
| `num_layers` | 3 | Jumlah Transformer blocks. |
| `num_heads` | 4 | Jumlah attention heads. |
| `context_length` | 64 | Panjang maksimum sequence. |
| `ff_dim` | 512 | Dimensi hidden feed-forward. |
| `dropout` | 0.1 | Dropout probability. |
| `activation` | GELU | Activation function. |

Nilai tersebut merupakan konfigurasi awal yang kecil untuk eksperimen lokal, bukan ukuran model final.

### Causal Self-Attention

Self-attention digunakan untuk mempelajari hubungan antara token.

EL menggunakan Query, Key, dan Value untuk menghitung attention scores.

Secara sederhana:

\[
Attention(Q,K,V)=
softmax\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V
\]

Keterangan:

- `Q`: Query.
- `K`: Key.
- `V`: Value.
- `d_k`: Dimensi Key.
- `M`: Causal mask.

Causal mask memastikan model hanya dapat memperhatikan token pada posisi sebelumnya dan posisi saat ini.

### Weight Tying

EL menggunakan kembali bobot token embedding pada output projection.

Teknik ini dikenal sebagai *weight tying* dan mengurangi kebutuhan parameter tambahan pada output layer.

## Tokenizer System

EL AI menggunakan custom word-level tokenizer.

Tokenizer bekerja berdasarkan pemisahan kata, angka, dan tanda baca.

### Tokenization Example

```text
Original:
Saya sedang belajar Python.

Tokenized:
["saya", "sedang", "belajar", "python", "."]

Encoded:
[12, 31, 56, 108, 4]
```

Nilai token ID hanya ilustrasi.

### Vocabulary Management

Vocabulary dibangun dari teks pada `train.jsonl`.

Konfigurasi tokenizer:

```yaml
tokenizer:
  max_vocab_size: 8000
  min_frequency: 1
  lowercase: true
```

Penjelasan:

| Parameter | Function |
|---|---|
| `max_vocab_size` | Batas maksimum jumlah token. |
| `min_frequency` | Frekuensi minimum agar token masuk vocabulary. |
| `lowercase` | Menyamakan huruf besar dan kecil ketika tokenisasi. |

### Safe Vocabulary Expansion

Salah satu mekanisme penting EL AI adalah penambahan vocabulary secara append-only.

Artinya:

- Token lama tidak dihapus.
- ID token lama tidak berubah.
- Token baru ditambahkan pada bagian akhir vocabulary.
- Embedding untuk token baru diinisialisasi.
- Bobot embedding token lama dipertahankan.
- Output layer diperbesar mengikuti ukuran vocabulary.

Mekanisme ini memungkinkan model mempelajari kosakata tambahan ketika training dilanjutkan.

Namun, penambahan vocabulary dapat mengubah bentuk parameter. Karena itu, optimizer state dapat direset saat ukuran model berubah, sementara bobot model yang lama tetap dipertahankan.

## Dataset System

Dataset merupakan sumber utama pembelajaran EL AI.

Sistem menggunakan format **JSONL (JSON Lines)**, yaitu satu objek JSON pada setiap baris.

### Dataset Files

```text
datasets/
├── train.jsonl
├── validation.jsonl
├── test.jsonl
└── README.md
```

| Dataset | Purpose |
|---|---|
| Training | Memperbarui parameter model. |
| Validation | Memantau performa selama training. |
| Testing | Mengevaluasi model menggunakan data yang tidak digunakan sebagai training. |

### Dataset Format

Setiap baris menggunakan struktur berikut:

```json
{"ai_name":"EL","input":"Apa itu komputer?","output":"Komputer adalah perangkat elektronik yang memproses data."}
{"ai_name":"EL","input":"Apa itu internet?","output":"Internet adalah jaringan global yang menghubungkan perangkat."}
{"ai_name":"EL","input":"Siapa nama AI ini?","output":"Nama AI ini adalah EL."}
```

### Field Explanation

| Field | Description |
|---|---|
| `ai_name` | Identitas dataset. Nilainya harus `EL`; jika tidak tersedia, sistem menggunakan nilai default `EL`. |
| `input` | Pertanyaan atau prompt yang diberikan kepada model. |
| `output` | Jawaban target yang dipelajari model. |

Hanya `input` dan `output` yang digunakan sebagai teks pembelajaran. `ai_name` berfungsi sebagai metadata.

### Dataset Validation

EL memiliki sistem validasi dataset melalui `dataset_io.py`.

Pemeriksaan meliputi:

- JSON yang tidak valid.
- Record yang bukan objek JSON.
- Field `input` atau `output` yang tidak tersedia.
- Field yang bukan berupa teks.
- Input atau output kosong.
- Teks yang melebihi 2.000 karakter.
- Nilai `ai_name` yang tidak sesuai.
- File dengan encoding UTF-8 yang tidak valid.

Baris yang tidak valid akan dilewati dan dilaporkan melalui logger.

### Dataset Manifest

EL menggunakan SHA-256 untuk membuat fingerprint file dataset.

Manifest menyimpan informasi seperti:

- Jumlah contoh valid.
- Hash SHA-256 setiap split.

Dengan mekanisme ini, EL dapat mendeteksi apakah dataset mengalami perubahan sejak training sebelumnya.

Contoh lokasi:

```text
storage/checkpoints/data_manifest.json
```

Manifest membantu pengguna mengetahui apakah dataset telah berubah dan apakah training lanjutan diperlukan.

## Training Pipeline

Training engine berada di:

```text
src/el/training/trainer.py
```

Training merupakan proses utama yang memperbarui parameter neural network berdasarkan dataset.

### Training Flow

```mermaid
flowchart TD
    A[Start Training] --> B[Load Configuration]
    B --> C[Load Training Dataset]
    C --> D[Build Tokenizer]
    D --> E[Build Vocabulary]
    E --> F[Initialize Language Model]
    F --> G[Build Optimizer]
    G --> H[Create DataLoader]
    H --> I[Forward Pass]
    I --> J[Calculate Loss]
    J --> K[Backward Pass]
    K --> L[Gradient Clipping]
    L --> M[Optimizer Step]
    M --> N[Validation]
    N --> O{Best Validation Loss?}
    O -->|Yes| P[Save Best Checkpoint]
    O -->|No| Q[Check Early Stopping]
    P --> R[Save Last Checkpoint]
    Q --> R
    R --> S{More Epochs?}
    S -->|Yes| I
    S -->|No| T[Training Completed]
```

### Training Configuration

Konfigurasi training bawaan:

```yaml
training:
  optimizer: adamw
  learning_rate: 0.002
  min_learning_rate: 0.0002
  lr_schedule: cosine
  warmup_steps: 40
  weight_decay: 0.01
  batch_size: 16
  grad_accum_steps: 1
  epochs: 150
  grad_clip: 1.0
  patience: 40
  log_every_epochs: 5
  loss_on_answer_only: true
  seed: 42
  device: auto
```

### Optimizers

EL mendukung tiga optimizer:

| Optimizer | Description |
|---|---|
| AdamW | Optimizer utama dengan decoupled weight decay. |
| Adam | Adaptive gradient optimizer. |
| SGD | Stochastic Gradient Descent. |

### Learning Rate Schedule

EL mendukung:

- `cosine`: menurunkan learning rate menggunakan cosine schedule.
- `constant`: mempertahankan learning rate tetap.

### Gradient Accumulation

Parameter `grad_accum_steps` memungkinkan beberapa batch mengakumulasi gradien sebelum optimizer melakukan update.

Secara konseptual:

\[
EffectiveBatchSize =
BatchSize \times GradAccumSteps
\]

Dengan batch size 16 dan gradient accumulation 2, effective batch size menjadi 32.

### Early Stopping

Parameter `patience` digunakan untuk menentukan berapa epoch model dapat berjalan tanpa peningkatan validation loss sebelum training dihentikan.

Tujuannya adalah mengurangi training yang tidak memberikan peningkatan performa.

### Training from Scratch vs Resume

EL menyediakan dua mode training:

**Training baru:**

```bash
python main.py train
```

Training baru membangun vocabulary dan model dari awal.

Jika checkpoint `last.pt` sudah tersedia, perintah ini menolak menimpa checkpoint kecuali pengguna menggunakan `--force`.

**Resume training:**

```bash
python main.py resume
```

Resume memuat checkpoint terakhir dan melanjutkan pembelajaran.

```bash
python main.py resume --epochs 50
```

Perintah tersebut menambahkan 50 epoch training.

Resume juga memeriksa perubahan vocabulary dan dapat menambahkan token baru dari dataset training.

## Checkpoint Management

Checkpoint manager berada di:

```text
src/el/training/checkpoint.py
```

Checkpoint digunakan untuk menyimpan kondisi model agar dapat dimuat kembali tanpa harus mengulang seluruh training.

### Checkpoint Files

| File | Description |
|---|---|
| `best.pt` | Checkpoint dengan validation loss terbaik. |
| `last.pt` | Checkpoint training terbaru. |
| `vocab.json` | Vocabulary tokenizer yang digunakan model. |
| `data_manifest.json` | Informasi fingerprint dataset. |

### Best Checkpoint

`best.pt` digunakan ketika ingin memuat model dengan hasil validation loss terbaik yang tersimpan.

### Last Checkpoint

`last.pt` digunakan untuk melanjutkan training dari kondisi terakhir.

### Checkpoint Compatibility

Arsitektur model harus konsisten dengan checkpoint yang dimuat.

Parameter arsitektur seperti:

- `embedding_dim`
- `num_layers`
- `num_heads`
- `context_length`
- `ff_dim`
- `activation`

dikunci berdasarkan konfigurasi checkpoint saat resume.

Perubahan arsitektur memerlukan training baru.

Jika ingin memulai ulang:

```bash
python main.py train --force
```

Sebaiknya backup checkpoint lama sebelum menjalankan perintah tersebut.

## Inference and Text Generation

Inference engine berada di:

```text
src/el/inference/generator.py
```

Inference adalah proses menggunakan model yang sudah dilatih untuk menghasilkan jawaban.

### Inference Flow

```mermaid
flowchart TD
    A[User Input] --> B[Load Checkpoint]
    B --> C[Restore Tokenizer]
    C --> D[Encode Input]
    D --> E[Add BOS and SEP]
    E --> F[Language Model]
    F --> G[Predict Next Token]
    G --> H{EOS or Token Limit?}
    H -->|No| F
    H -->|Yes| I[Decode Generated Tokens]
    I --> J[Return Response]
```

### Generation Parameters

| Parameter | Description |
|---|---|
| `max_new_tokens` | Batas maksimum token baru yang dihasilkan. |
| `temperature` | Mengatur tingkat variasi sampling. |
| `top_k` | Membatasi kandidat token pada sejumlah token dengan skor tertinggi. |
| `checkpoint` | Memilih checkpoint best atau last. |

### Temperature

Temperature mengatur variasi dalam proses pemilihan token.

- Nilai lebih rendah menghasilkan pilihan yang lebih terarah.
- Nilai lebih tinggi meningkatkan variasi sampling.
- Nilai `0` menggunakan greedy decoding.

### Top-K Sampling

Top-K membatasi pilihan model pada sejumlah token dengan skor tertinggi.

Contoh:

```yaml
generation:
  temperature: 0.7
  top_k: 10
  max_new_tokens: 48
```

`top_k: 0` menonaktifkan pembatasan top-k.

### Important Inference Note

Antarmuka chat EL menerima input secara berulang melalui terminal, tetapi setiap pertanyaan diproses sebagai satu permintaan generation tersendiri.

Pada implementasi saat ini, riwayat percakapan sebelumnya tidak otomatis dimasukkan ke konteks pertanyaan berikutnya. EL juga tidak memiliki retrieval dokumen atau pencarian internet bawaan.

## Configuration

Konfigurasi utama berada di:

```text
config/config.yaml
```

File ini mengatur seluruh parameter utama aplikasi.

### Complete Configuration Reference

| Section | Parameter | Purpose |
|---|---|---|
| `project` | `name` | Nama internal project. |
| `project` | `display_name` | Nama tampilan project. |
| `project` | `language` | Bahasa konfigurasi project. |
| `paths` | `datasets_dir` | Lokasi folder dataset. |
| `paths` | `train_file` | Lokasi training dataset. |
| `paths` | `validation_file` | Lokasi validation dataset. |
| `paths` | `test_file` | Lokasi test dataset. |
| `paths` | `checkpoint_dir` | Lokasi checkpoint. |
| `paths` | `tokenizer_dir` | Lokasi vocabulary. |
| `paths` | `log_dir` | Lokasi log. |
| `tokenizer` | `max_vocab_size` | Batas vocabulary. |
| `tokenizer` | `min_frequency` | Frekuensi minimum token. |
| `tokenizer` | `lowercase` | Pengaturan lowercase. |
| `model` | `embedding_dim` | Ukuran embedding. |
| `model` | `num_layers` | Jumlah Transformer blocks. |
| `model` | `num_heads` | Jumlah attention heads. |
| `model` | `context_length` | Panjang sequence maksimum. |
| `model` | `ff_dim` | Ukuran feed-forward network. |
| `model` | `dropout` | Dropout probability. |
| `model` | `activation` | Activation function. |
| `training` | `optimizer` | Optimizer yang digunakan. |
| `training` | `learning_rate` | Learning rate awal. |
| `training` | `min_learning_rate` | Learning rate minimum. |
| `training` | `lr_schedule` | Learning rate schedule. |
| `training` | `warmup_steps` | Jumlah warmup steps. |
| `training` | `weight_decay` | Weight decay. |
| `training` | `batch_size` | Ukuran batch. |
| `training` | `grad_accum_steps` | Gradient accumulation steps. |
| `training` | `epochs` | Jumlah epoch. |
| `training` | `grad_clip` | Gradient clipping threshold. |
| `training` | `patience` | Early stopping patience. |
| `training` | `log_every_epochs` | Interval logging. |
| `training` | `loss_on_answer_only` | Menghitung loss pada token jawaban saja. |
| `training` | `seed` | Random seed. |
| `training` | `device` | Perangkat training. |
| `generation` | `checkpoint` | Checkpoint untuk inference. |
| `generation` | `max_new_tokens` | Batas token generation. |
| `generation` | `temperature` | Temperature sampling. |
| `generation` | `top_k` | Top-K sampling. |

### Device Configuration

EL mendukung:

```yaml
training:
  device: auto
```

Pilihan:

| Value | Behavior |
|---|---|
| `auto` | Menggunakan CUDA jika tersedia, selain itu CPU. |
| `cpu` | Memaksa penggunaan CPU. |
| `cuda` | Memaksa penggunaan NVIDIA CUDA. |

### Configuration Tips

- Pastikan `embedding_dim` dapat dibagi habis oleh `num_heads`.
- Gunakan batch size kecil ketika memori perangkat terbatas.
- Kurangi `context_length` jika penggunaan memori terlalu besar.
- Jangan mengubah arsitektur ketika ingin melanjutkan checkpoint lama.
- Gunakan dataset validation yang terpisah dari training.
- Lakukan backup checkpoint sebelum eksperimen besar.

## Installation

### Requirements

Sebelum menjalankan EL AI, pastikan perangkat memiliki:

- Python 3.9 atau lebih baru.
- pip.
- PyTorch 2.x.
- NumPy.
- PyYAML.
- RAM yang mencukupi sesuai ukuran model dan dataset.

GPU NVIDIA/CUDA bersifat opsional. Model dapat dijalankan menggunakan CPU.

### 1. Clone Repository

```bash
git clone https://github.com/BIBzzDev/EL_ai.git
cd EL_ai
```

### 2. Create Virtual Environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Jika aktivasi diblokir oleh PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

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

Jika ingin menggunakan versi PyTorch khusus CPU atau CUDA, ikuti konfigurasi instalasi dari dokumentasi resmi:

[PyTorch Installation Guide](https://pytorch.org/get-started/locally/)

### 4. Install EL AI Package

Untuk memasang project sebagai package dalam editable mode:

```bash
pip install -e .
```

Perintah tersebut membaca konfigurasi package dari `pyproject.toml`.

Package menyediakan CLI entry point:

```bash
el-ai --help
```

Selain itu, project tetap dapat dijalankan melalui launcher:

```bash
python main.py --help
```

## Getting Started

Setelah instalasi selesai, ikuti urutan berikut.

### Step 1 — Initialize Project

```bash
python main.py setup
```

Perintah ini akan:

- Membuat direktori runtime yang diperlukan.
- Memeriksa keberadaan dataset.
- Membuat dataset awal jika file belum tersedia.
- Mempertahankan file dataset yang sudah ada.
- Menampilkan jumlah contoh yang valid.

Dataset bawaan hanya digunakan untuk menguji pipeline. Dataset tersebut bukan sumber pengetahuan yang cukup untuk menghasilkan model berkualitas tinggi.

### Step 2 — Check Project Status

```bash
python main.py status
```

Perintah ini menampilkan:

- Konfigurasi model.
- Pengaturan training.
- Jumlah data pada setiap split.
- Perubahan dataset sejak training terakhir.
- Informasi checkpoint.
- Riwayat training yang tersedia.

### Step 3 — Validate Dataset

```bash
python main.py add-data
```

Perintah ini memeriksa dataset dan memberikan informasi tentang:

- Jumlah record valid.
- Baris yang bermasalah.
- Input duplikat.
- Overlap antara train dan validation/test.
- Token baru yang dapat ditambahkan ke vocabulary.
- Apakah dataset berubah sejak training sebelumnya.

### Step 4 — Train Model

```bash
python main.py train
```

EL akan:

1. Memuat konfigurasi.
2. Membaca dataset training dan validation.
3. Membangun vocabulary.
4. Menginisialisasi model Transformer.
5. Membuat optimizer.
6. Menjalankan training loop.
7. Menghitung validation loss.
8. Menyimpan checkpoint.

### Step 5 — Evaluate Model

```bash
python main.py evaluate
```

Evaluasi digunakan untuk memeriksa performa checkpoint pada dataset yang tersedia.

### Step 6 — Chat with EL

```bash
python main.py chat
```

Contoh tampilan:

```text
Model 'best' dimuat.

Kamu > Apa itu Python?

EL   > Python adalah bahasa pemrograman ...
```

Ketik:

```text
keluar
```

Untuk mengakhiri sesi.

## Command Reference

EL menyediakan beberapa perintah utama.

| Command | Description |
|---|---|
| `python main.py setup` | Membuat direktori dan dataset awal. |
| `python main.py status` | Menampilkan informasi project dan checkpoint. |
| `python main.py add-data` | Memeriksa dataset dan perubahan vocabulary. |
| `python main.py train` | Memulai training baru. |
| `python main.py train --force` | Memulai training dari awal dan mengganti checkpoint lama. |
| `python main.py resume` | Melanjutkan training dari checkpoint terakhir. |
| `python main.py resume --epochs 30` | Melanjutkan training dengan tambahan 30 epoch. |
| `python main.py evaluate` | Mengevaluasi model. |
| `python main.py chat` | Membuka terminal chat. |

### Chat Options

Memilih checkpoint:

```bash
python main.py chat --checkpoint best
```

Menggunakan checkpoint terakhir:

```bash
python main.py chat --checkpoint last
```

Mengatur temperature:

```bash
python main.py chat --temperature 0.7
```

Mengatur top-k:

```bash
python main.py chat --top-k 10
```

Mengatur maksimum token baru:

```bash
python main.py chat --max-tokens 30
```

Menggabungkan parameter:

```bash
python main.py chat --checkpoint best --temperature 0.7 --top-k 10 --max-tokens 48
```

### Evaluation Options

```bash
python main.py evaluate --checkpoint best
```

Menampilkan lebih banyak contoh hasil:

```bash
python main.py evaluate --checkpoint best --samples 10
```

### Custom Configuration

EL juga mendukung pemilihan file konfigurasi:

```bash
python main.py --config config/config.yaml status
```

## Adding New Knowledge

Salah satu bagian penting EL AI adalah kemampuan menambahkan dataset secara bertahap.

Pengguna tidak perlu mengedit source code model hanya untuk menambahkan contoh pembelajaran baru.

### 1. Open Training Dataset

Buka:

```text
datasets/train.jsonl
```

### 2. Add New Records

Tambahkan record baru pada baris paling bawah.

Contoh:

```json
{"ai_name":"EL","input":"Apa itu HTML?","output":"HTML adalah markup language untuk menyusun struktur halaman web."}
{"ai_name":"EL","input":"Apa itu CSS?","output":"CSS adalah stylesheet language untuk mengatur tampilan halaman web."}
{"ai_name":"EL","input":"Apa itu JavaScript?","output":"JavaScript adalah bahasa pemrograman yang membuat halaman web menjadi interaktif."}
```

Setiap baris harus berupa satu objek JSON yang valid.

### 3. Validate New Data

```bash
python main.py add-data
```

Pastikan tidak ada kesalahan format dan periksa apakah vocabulary perlu diperbesar.

### 4. Continue Training

Jika checkpoint sudah tersedia:

```bash
python main.py resume --epochs 30
```

EL akan memuat checkpoint terakhir dan melanjutkan training menggunakan keseluruhan training dataset, termasuk data lama dan data baru.

### 5. Evaluate the Updated Model

```bash
python main.py evaluate
```

Periksa hasil evaluasi dan beberapa contoh jawaban setelah training.

### When Should You Retrain from Scratch?

Gunakan training dari awal jika:

- Arsitektur model berubah.
- Dataset mengalami perubahan yang sangat besar.
- Ingin melakukan eksperimen baru.
- Checkpoint lama tidak lagi sesuai dengan konfigurasi.

Perintah:

```bash
python main.py train --force
```

Perintah ini mengganti checkpoint lama. Pastikan sudah melakukan backup jika ingin menyimpannya.

### Dataset Quality Recommendations

Kualitas dataset sangat berpengaruh terhadap hasil training.

Rekomendasi:

- Gunakan jawaban yang benar dan konsisten.
- Hindari duplikasi pertanyaan dengan jawaban berbeda.
- Gunakan variasi pertanyaan.
- Pisahkan data train, validation, dan test.
- Jangan mencampurkan pertanyaan yang sama ke split berbeda.
- Hindari data yang tidak relevan.
- Gunakan dataset yang memiliki hak penggunaan yang jelas.
- Jangan memasukkan password, API key, atau informasi pribadi.

Menambahkan lebih banyak data tidak otomatis membuat model lebih pintar. Kualitas, variasi, konsistensi, dan relevansi data juga penting.

## Evaluation

Evaluation digunakan untuk mengetahui bagaimana model bekerja setelah training.

EL menyediakan proses pengujian terhadap split:

- Training.
- Validation.
- Testing.

Jalankan:

```bash
python main.py evaluate
```

Gunakan hasil evaluasi untuk membandingkan eksperimen, memantau overfitting, dan memeriksa kualitas generation.

### Important Evaluation Notes

- Training loss yang rendah belum tentu berarti model mampu menjawab pertanyaan baru.
- Validation loss membantu memantau generalisasi.
- Test dataset sebaiknya tidak digunakan untuk mengatur training berulang kali.
- Hasil generation perlu diperiksa secara manual.
- Dataset yang terlalu kecil dapat menyebabkan model menghafal contoh.

## Testing

EL AI menyediakan direktori `tests/` untuk unit testing.

Jalankan test menggunakan:

```bash
python -m unittest discover -s tests -v
```

Test yang tersedia berada pada:

```text
tests/
└── test_dataset_io.py
```

Fokus pengujian tersebut adalah komponen pembacaan dan validasi dataset.

## Troubleshooting

### PyTorch Not Installed

Error:

```text
ModuleNotFoundError: No module named 'torch'
```

Solusi:

```bash
pip install -r requirements.txt
```

Pastikan virtual environment sudah aktif.

### PyYAML Not Installed

Error:

```text
ModuleNotFoundError: No module named 'yaml'
```

Solusi:

```bash
pip install PyYAML
```

### CUDA Not Available

Jika CUDA tidak tersedia, gunakan CPU:

```yaml
training:
  device: cpu
```

Atau gunakan:

```yaml
training:
  device: auto
```

### Dataset Not Found

Jalankan:

```bash
python main.py setup
```

Perintah tersebut membuat file dataset yang belum tersedia.

### Invalid Dataset Record

Pastikan setiap baris menggunakan JSON valid.

Format yang benar:

```json
{"ai_name":"EL","input":"Pertanyaan","output":"Jawaban"}
```

Pastikan:

- `input` berupa teks.
- `output` berupa teks.
- Keduanya tidak kosong.
- Panjang masing-masing tidak lebih dari 2.000 karakter.
- `ai_name` bernilai `EL` jika field tersebut disertakan.

### Checkpoint Already Exists

Jika ingin melanjutkan:

```bash
python main.py resume
```

Jika ingin memulai ulang:

```bash
python main.py train --force
```

### Checkpoint Architecture Mismatch

Pastikan konfigurasi arsitektur sesuai dengan checkpoint.

Jika ingin menggunakan arsitektur baru, jalankan training dari awal setelah melakukan backup checkpoint lama.

### Model Generates Repetitive Text

Beberapa kemungkinan penyebab:

- Dataset terlalu kecil.
- Banyak pertanyaan duplikat.
- Vocabulary tidak mencakup kosakata yang dibutuhkan.
- Training belum cukup.
- Model mengalami overfitting.
- Temperature terlalu rendah.

Perbaiki dataset dan lakukan evaluasi sebelum mengubah terlalu banyak parameter sekaligus.

### Out of Memory

Coba sesuaikan:

```yaml
model:
  embedding_dim: 64
  num_layers: 2
  context_length: 32
  ff_dim: 256

training:
  batch_size: 4
  grad_accum_steps: 4
  device: auto
```

Konfigurasi tersebut hanya contoh konfigurasi lebih kecil. Perubahan arsitektur memerlukan training baru.

## Limitations

EL AI masih merupakan proyek eksperimental. Beberapa batasan penting:

### 1. Word-Level Tokenizer

Tokenizer saat ini menggunakan pendekatan word-level. Token yang tidak terdapat dalam vocabulary akan dipetakan ke `<unk>`.

Ini berbeda dari tokenizer subword modern seperti BPE atau SentencePiece.

### 2. Small Model Architecture

Konfigurasi bawaan menggunakan model kecil dengan:

- 128 embedding dimensions.
- 3 Transformer layers.
- 4 attention heads.
- 64 context length.
- 512 feed-forward dimensions.

Model ini ditujukan untuk eksperimen dan pembelajaran, bukan untuk menyaingi model bahasa skala besar.

### 3. Dataset Dependency

Kemampuan model sangat bergantung pada kualitas dan jumlah dataset training.

Model tidak otomatis mengetahui seluruh informasi di internet.

### 4. No Built-in Internet Search

EL tidak melakukan pencarian internet secara otomatis.

### 5. No Document Retrieval

Belum tersedia sistem Retrieval-Augmented Generation (RAG) bawaan.

### 6. Limited Conversation Context

Antarmuka chat belum menyimpan dan mengirim riwayat percakapan sebelumnya sebagai konteks setiap pertanyaan.

### 7. Experimental Output

Jawaban yang dihasilkan dapat salah, tidak relevan, berulang, atau tidak masuk akal.

EL tidak boleh digunakan sebagai satu-satunya dasar keputusan penting.

## Roadmap

Roadmap berikut merupakan rencana pengembangan untuk iterasi berikutnya, bukan klaim fitur yang sudah tersedia.

### Tokenizer Improvements

- [ ] Byte Pair Encoding (BPE).
- [ ] Subword tokenization.
- [ ] Better unknown-token handling.
- [ ] Improved vocabulary management.

### Model Improvements

- [ ] Larger Transformer configurations.
- [ ] Improved positional encoding.
- [ ] More flexible attention implementation.
- [ ] Model profiling and parameter analysis.
- [ ] Better generation strategies.

### Training Improvements

- [ ] Mixed precision training.
- [ ] Training performance optimization.
- [ ] Dataset streaming.
- [ ] Dataset sharding.
- [ ] Better training monitoring.
- [ ] Experiment tracking.

### Dataset Improvements

- [ ] Support larger datasets.
- [ ] Dataset import utilities.
- [ ] Better dataset versioning.
- [ ] More comprehensive data validation.
- [ ] Multi-turn conversation format.

### Inference Improvements

- [ ] Conversation history.
- [ ] Streaming token generation.
- [ ] Inference API using FastAPI.
- [ ] Better generation controls.
- [ ] Batch inference.

### Advanced Features

- [ ] Retrieval-Augmented Generation.
- [ ] Document-based knowledge retrieval.
- [ ] Automated regression testing.
- [ ] Model version management.
- [ ] Safety evaluation.

## Contributing

Contributions, suggestions, bug reports, and improvements are welcome.

### Contribution Steps

1. Fork this repository.
2. Create a new branch.

```bash
git checkout -b feature/your-feature
```

3. Make your changes.
4. Run available tests.

```bash
python -m unittest discover -s tests -v
```

5. Commit your changes.

```bash
git add .
git commit -m "Add: your feature"
```

6. Push your branch.

```bash
git push origin feature/your-feature
```

7. Open a Pull Request.

For changes involving model architecture, tokenizer behavior, dataset format, or checkpoint compatibility, include a clear explanation of the impact.

## License

Repository ini belum menyertakan file `LICENSE` yang dapat digunakan untuk memastikan ketentuan distribusinya.

Sebelum menetapkan lisensi, tambahkan file lisensi yang sesuai dan periksa hak penggunaan dataset serta seluruh dependency.

## Project Status

**EL AI is an experimental language model project under active development.**

The current implementation provides a functional foundation for:

- Local dataset preparation.
- Tokenization and vocabulary construction.
- Decoder-only Transformer modeling.
- Model training and validation.
- Checkpoint saving and resuming.
- Evaluation.
- Local text generation.

The project is intended for educational purposes, experimentation, and continued development.

It is not a production-ready general-purpose AI assistant.

---

<div align="center">

# EL AI

**Understand the architecture. Train the model. Build the future.**

An independent language model experiment by **BIBzzDev**.

[GitHub Repository](https://github.com/BIBzzDev/EL_ai)

</div>
