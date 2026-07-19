# 🖼️ CLIP-Based Multimodal Image–Text Retrieval

A semantic image search engine powered by **OpenAI's CLIP** (Contrastive Language-Image Pre-training). Search through images using natural language — just describe what you're looking for, and the system finds the best visual match.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-FF4B4B?logo=streamlit&logoColor=white)
![CLIP](https://img.shields.io/badge/OpenAI-CLIP-412991?logo=openai&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Example Queries](#-example-queries)
- [Tech Stack](#-tech-stack)
- [Future Enhancements](#-future-enhancements)
- [Contributing](#-contributing)

---

## 🧠 Overview

Traditional image search relies on manually assigned tags, filenames, or metadata. This project takes a fundamentally different approach — it uses **deep learning** to understand the *semantic meaning* of both images and text, enabling you to search images by describing them in plain English.

### Key Features

- 🔍 **Natural Language Search** — Describe what you want in everyday language
- 🧠 **Zero-Shot Retrieval** — Works on any image without custom training
- 🌐 **Streamlit Web UI** — Beautiful, interactive browser-based interface
- 💻 **CLI Mode** — Lightweight terminal-based search for quick use
- ⚡ **Real-Time Results** — Instant similarity scoring and ranking

---

## ⚙️ How It Works

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Load Images │────▶│  CLIP Encoder    │────▶│  Image Vectors  │
│  from folder │     │  (ViT-B/32)      │     │  (512-dim each) │
└──────────────┘     └──────────────────┘     └────────┬────────┘
                                                       │
┌──────────────┐     ┌──────────────────┐              │
│  User Text   │────▶│  CLIP Text       │              │
│  Query       │     │  Encoder         │              │
└──────────────┘     └──────┬───────────┘              │
                            │                          │
                            ▼                          ▼
                     ┌──────────────────────────────────┐
                     │     Cosine Similarity Matching   │
                     │   text_vector · image_vectors    │
                     └──────────────┬───────────────────┘
                                    │
                                    ▼
                          ┌──────────────────┐
                          │  Ranked Results  │
                          │  Best Match 🏆   │
                          └──────────────────┘
```

1. **Image Encoding** — All images in the `sample_data/` folder are passed through CLIP's Vision Transformer (ViT-B/32) to generate 512-dimensional feature vectors.
2. **Text Encoding** — The user's text query is tokenized and encoded into the same 512-dimensional vector space.
3. **Similarity Matching** — Cosine similarity is computed between the text vector and each image vector.
4. **Ranking** — Images are ranked by similarity score, and the best match is displayed.

> 💡 **Why CLIP?** CLIP was trained on ~400 million image-text pairs from the internet. It learned a shared embedding space where semantically similar images and text are close together — enabling true cross-modal understanding.

---

## 📁 Project Structure

```
CLIP-Multimodal-Retrieval/
├── app.py                 # CLI-based image retrieval
├── app_streamlit.py       # Streamlit web UI for image retrieval
├── requirements.txt       # Python dependencies
├── runtime.txt            # Python version specification
├── sample_data/           # Sample images for searching
│   ├── Ritesh.jpg.jpg
│   ├── beach.jpg.jpg
│   ├── caption.jpg.jpg
│   ├── car.jpg.jpg
│   ├── cat.jpg.jpg
│   └── laptop.jpg.jpg
└── README.md
```

---

## 🚀 Installation

### Prerequisites

- Python 3.10 or higher
- Git

### Steps

1. **Clone the repository**

   ```bash
   git clone https://github.com/Honatharva/CLIP-Multimodal-Retrieval.git
   cd CLIP-Multimodal-Retrieval
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Install CLIP**

   ```bash
   pip install git+https://github.com/openai/CLIP.git
   ```

> ⚠️ **Note:** On first run, the CLIP model (~338 MB) will be automatically downloaded and cached.

---

## 🖥️ Usage

### Option 1: Streamlit Web UI (Recommended)

```bash
streamlit run app_streamlit.py
```

This launches an interactive web interface at `http://localhost:8501` where you can:
- Type a text query in the search box
- See the best matching image displayed visually
- View similarity scores for all images

### Option 2: Command Line Interface

```bash
python app.py
```

This starts an interactive terminal loop:
```
Enter a text query (or 'exit' to stop): a cute animal
🔍 Best match: cat.jpg.jpg (Score: 26.45)

Enter a text query (or 'exit' to stop): exit
```

---

## 🔎 Example Queries

| Text Query | Expected Best Match | Why? |
|---|---|---|
| `"a furry animal"` | `cat.jpg.jpg` | Semantic understanding of "furry animal" → cat |
| `"ocean waves and sand"` | `beach.jpg.jpg` | Matches beach scenery concepts |
| `"a vehicle on the road"` | `car.jpg.jpg` | Associates "vehicle" with car imagery |
| `"computer for work"` | `laptop.jpg.jpg` | Understands "computer" relates to laptop |
| `"a person smiling"` | `Ritesh.jpg.jpg` | Matches human/person descriptions |

> 🧪 **Try creative queries!** CLIP understands abstract concepts too — try phrases like *"something relaxing"*, *"technology"*, or *"nature"*.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| [OpenAI CLIP](https://github.com/openai/CLIP) | Multimodal vision-language model |
| [PyTorch](https://pytorch.org/) | Deep learning framework |
| [Streamlit](https://streamlit.io/) | Web UI framework |
| [Pillow](https://pillow.readthedocs.io/) | Image processing |
| [NumPy](https://numpy.org/) | Numerical computations |

---

## 🔮 Future Enhancements

- [ ] 📤 **Image Upload** — Allow users to upload their own image dataset
- [ ] 🖼️ **Image-to-Image Search** — Find similar images using an image query
- [ ] 📊 **Top-K Results** — Display top N matching images in a grid
- [ ] 🚀 **GPU Acceleration** — CUDA support for faster inference
- [ ] 🗂️ **Large-Scale Indexing** — FAISS integration for million-scale image search
- [ ] 🔄 **Multiple CLIP Models** — Support for ViT-L/14, RN50, etc.

---

## 🤝 Contributing

Contributions are welcome! Feel free to:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📜 License

This project is open-source and available under the [MIT License](LICENSE).

---

## ⭐ Show Your Support

If you found this project helpful, give it a ⭐ on GitHub!

---

<p align="center">
  Built with ❤️ using OpenAI CLIP and Streamlit
</p>
