import jiwer
import json
from pathlib import Path

def calculate_wer(reference, hypothesis):
    """
    Calculate Word Error Rate (WER) between reference and hypothesis
    (robust across jiwer versions)
    """

    transformation = jiwer.Compose([
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
    ])

    reference_clean = transformation(reference)
    hypothesis_clean = transformation(hypothesis)

    # ✅ jiwer >= 3.x
    result = jiwer.process_words(reference_clean, hypothesis_clean)

    # ✅ Word counts computed manually (works on any jiwer version)
    ref_words = len(reference_clean.split())
    hyp_words = len(hypothesis_clean.split())

    wer = result.wer

    return {
        "wer": wer,
        "accuracy": 1 - wer,
        "substitutions": result.substitutions,
        "insertions": result.insertions,
        "deletions": result.deletions,
        "hits": result.hits,
        "reference_words": ref_words,
        "hypothesis_words": hyp_words,
    }


def evaluate_whisper_accuracy(whisper_text, ground_truth_text):
    print("\n" + "=" * 50)
    print("EVALUATING WHISPER ACCURACY")
    print("=" * 50)

    results = calculate_wer(ground_truth_text, whisper_text)

    print(f"\nWord Error Rate (WER): {results['wer']:.4f} ({results['wer']*100:.2f}%)")
    print(f"Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")

    print("\nError Breakdown:")
    print(f"  Substitutions: {results['substitutions']}")
    print(f"  Insertions: {results['insertions']}")
    print(f"  Deletions: {results['deletions']}")
    print(f"  Correct words: {results['hits']}")

    print("\nWord Counts:")
    print(f"  Reference words: {results['reference_words']}")
    print(f"  Hypothesis words: {results['hypothesis_words']}")

    return results


if __name__ == "__main__":
    transcript_path = Path("outputs/student1_audio_transcript.txt")
    ground_truth_path = Path("outputs/student1_audio_ground_truth.txt")

    if not transcript_path.exists():
        raise FileNotFoundError(f"Missing file: {transcript_path.resolve()}")

    if not ground_truth_path.exists():
        raise FileNotFoundError(f"Missing file: {ground_truth_path.resolve()}")

    whisper_text = transcript_path.read_text(encoding="utf-8")
    ground_truth_text = ground_truth_path.read_text(encoding="utf-8")

    wer_results = evaluate_whisper_accuracy(whisper_text, ground_truth_text)

    output_json = Path("outputs/wer_results.json")
    output_json.parent.mkdir(parents=True, exist_ok=True)

    with output_json.open("w", encoding="utf-8") as f:
        json.dump(wer_results, f, indent=2)

    print(f"\n✅ WER evaluation saved to {output_json.resolve()}")