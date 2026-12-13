# Dataset EL

Format JSONL UTF-8, satu objek JSON per baris. Setiap record memiliki metadata `ai_name: "EL"`. Kolom training adalah `input` (prompt) dan `output` (jawaban target); `ai_name` hanya metadata dan tidak otomatis menjadi token model.

```json
{"ai_name":"EL","input":"Siapa namamu?","output":"Nama saya EL, asisten AI eksperimental."}
```

- `train.jsonl`: data pembelajaran.
- `validation.jsonl`: pemantauan generalisasi selama training.
- `test.jsonl`: evaluasi akhir; jangan digunakan untuk memilih hyperparameter.

Hindari duplikasi dan kebocoran antar-split. Gunakan data yang akurat, bervariasi, dan legal untuk digunakan. Jangan masukkan password, rahasia, atau data pribadi.
