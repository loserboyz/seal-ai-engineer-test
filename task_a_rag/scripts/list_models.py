"""Tampilkan model Gemini yang bisa dipakai API key-mu.

Nama model Gemini sering berganti dan tidak semua tersedia di free tier.
Jalankan ini dulu, lalu isi VISION_MODEL & LLM_MODEL di .env.

    python -m scripts.list_models
"""
from google import genai

from app.config import settings


def main() -> None:
    client = genai.Client(api_key=settings.google_api_key)
    gen, emb = [], []
    for m in client.models.list():
        actions = m.supported_actions or []
        name = m.name.removeprefix("models/")
        if "generateContent" in actions:
            gen.append(name)
        if "embedContent" in actions:
            emb.append(name)
    print("Model untuk generate (LLM & vision):")
    for n in sorted(gen):
        print("  -", n)
    print("\nModel embedding:")
    for n in sorted(emb):
        print("  -", n)
    print("\nCek kuota aktif tiap model di: https://aistudio.google.com/ (menu Usage / Rate limit)")


if __name__ == "__main__":
    main()
