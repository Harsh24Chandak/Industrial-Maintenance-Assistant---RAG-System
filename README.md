# 🔧 Industrial Maintenance Assistant

AI-powered technical documentation search system. Upload any equipment manual and query it using natural language.


> This project expects a technical manual PDF as input. No sample manual is
> bundled here due to copyright — supply your own PDF and update the file
> path in `1_load_pdf.py` before running.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## ✨ Features

- **Universal PDF Support**: Works with any technical manual
- **Semantic Search**: AI understands context, not just keywords
- **Source Citations**: Every answer references manual sections
- **Maintenance Scheduler**: Auto-extracts maintenance intervals
- **100% Free**: Open-source stack, no API costs for basic use

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- Google Gemini API key (free tier)

### Installation

bash
# Clone repository
git clone https://github.com/Harsh24Chandak/Industrial-Maintenance-Assistant---RAG-System.git
cd Industrial-Maintenance-Assistant---RAG-System

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
