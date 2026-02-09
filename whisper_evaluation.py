import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

def transcribe_file(audio_path: str, output_dir: str = "outputs", language: str = "en") -> str:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("❌ OPENAI_API_KEY not found. Put it in a .env file (same folder as this script).")

    audio_file = Path(audio_path)
    if not audio_file.exists():
        raise FileNotFoundError(f"❌ Audio file not found: {audio_file.resolve()}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(api_key=api_key)

    print(f"🎧 Transcribing: {audio_file.name}")

    with audio_file.open("rb") as f:
        transcript = client.audio.transcriptions.create(
            model="gpt-4o-mini-transcribe",
            file=f,
            language=language, 
        )

    text = transcript.text

    txt_path = out_dir / f"{audio_file.stem}_transcript.txt"
    txt_path.write_text(text, encoding="utf-8")

    print("\n" + "=" * 50)
    print("📝 TRANSCRIPT")
    print("=" * 50)
    print(text)
    print("=" * 50)
    print(f"\n✅ Saved to: {txt_path.resolve()}")

    return text


if __name__ == "__main__":
    AUDIO_PATH = "/Users/user/Desktop/Ironhack/Week2/20260209/student1_audio.wav"
    transcribe_file(AUDIO_PATH, output_dir="outputs", language="en")  

    from pathlib import Path

transcript_path = Path("outputs/student1_audio_transcript.txt")
ground_truth_path = Path("outputs/student1_audio_ground_truth.txt")

text = transcript_path.read_text(encoding="utf-8")
ground_truth_path.write_text(text, encoding="utf-8")

print("✅ Ground truth saved to:", ground_truth_path.resolve())