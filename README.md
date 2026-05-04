# 🔮 Little Arcana

This directory contains the Python implementation of the Little Arcana architecture, including the PyTorch model structures, Qdrant vector database integration, and a Flask Web UI.

## Prerequisites

- Python 3.9+
- An OpenAI API Key (or a compatible local endpoint like LM Studio / Ollama)

## Setup Instructions

1. **Export the Project**: Download this entire project to your local machine.
   ```bash
   git clone https://github.com/TylorShine/little_arcana.git
   ```
2. **Navigate to this directory**:
   ```bash
   cd little_arcana
   ```
3. **Get Little Arcana's model weights**: Download the model weights from [GitHub Releases](https://github.com/TylorShine/little_arcana/releases) and place them in the `models/` directory.
4. **Create a Virtual Environment** (Recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```
   or with `uv`:
   ```bash
   uv sync
   source .venv/bin/activate  # On Windows use `.venv\Scripts\activate`
   ```
5. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install torch # Or `uv install torch`, please follow the instructions on the [PyTorch website](https://pytorch.org/get-started/locally/)
   ```
6. **Configure Environment Variables**:
   Create a `.env` file in this directory with your API keys:
   ```env
   OPENAI_API_KEY="your_openai_api_key_here"
   # OPENAI_BASE_URL="http://localhost:11434/v1" # Uncomment for local LLMs
   # OPENAI_MODEL_NAME="gpt-4o-mini"
   ```

## Running the Application

Start the Flask Web UI:
```bash
python app.py
```

The application will be available at `http://localhost:5001`.

## Architecture Overview

- `core/`: Contains the core models/logic.
  - `GriffinTSHCModel` & `NoveltyClassifier`: PyTorch implementations of the compression and novelty detection models.
  - `TieredMemoryOrchestrator`: Manages L2/L3 memory using Qdrant.
  - `LittleArcanaAgent`: The facade class that orchestrates the LLM and memory components.
- `app.py`: The Flask backend serving the API and HTML template.
- `templates/index.html`: The frontend UI built with HTML, Tailwind CSS, and Vanilla JS.
