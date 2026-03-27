"""CLI entrypoint for transcript-based QA (RAG)."""

from pathlib import Path
import argparse

from rag_transcript_qa.audio_extraction import extract_audio
from rag_transcript_qa.transcription import transcribe_audio
from rag_transcript_qa.chunking import chunk_transcript, save_chunks
from rag_transcript_qa.indexing import build_and_save_index
from rag_transcript_qa.qa_engine import answer_question
from rag_transcript_qa.gta_guard import is_gta5_transcript


def cmd_build(
    video_path: Path,
    output_dir: Path,
    whisper_model: str,
    whisper_task: str | None,
    whisper_language: str | None,
    trim_silence: bool,
    clean_artifacts: bool,
    chunk_overlap_words: int,
    require_gta5: bool,
) -> None:
    """Run preprocessing pipeline and persist artifacts."""
    audio_path = output_dir / "audio.wav"
    transcript_path = output_dir / "transcript.json"
    chunks_path = output_dir / "chunks.json"
    faiss_path = output_dir / "transcript_index.faiss"
    chunk_map_path = output_dir / "chunk_id_to_text.json"
    row_map_path = output_dir / "faiss_row_to_chunk_id.json"

    print("[1/5] Extracting audio...")
    extract_audio(video_path, audio_path, trim_silence=trim_silence)

    print(f"[2/5] Transcribing audio with Whisper-{whisper_model}...")
    segments = transcribe_audio(
        audio_path,
        transcript_path,
        source_title=video_path.stem,
        source_path=str(video_path),
        model_name=whisper_model,
        task=whisper_task,
        language=whisper_language,
        clean_artifacts=clean_artifacts,
    )

    if require_gta5:
        is_gta5, matches = is_gta5_transcript(segments)
        if not is_gta5:
            marker_text = ", ".join(matches) if matches else "none"
            raise ValueError(
                "GTA 5-only mode blocked this video. "
                f"Detected GTA markers: {marker_text}. "
                "Use a GTA 5 gameplay video, or pass --allow-non-gta5 to override."
            )
        print(f"[gta-guard] GTA 5 markers detected: {', '.join(matches)}")

    print("[3/5] Chunking transcript...")
    chunks = chunk_transcript(
        segments,
        min_words=100,
        max_words=150,
        overlap_words=chunk_overlap_words,
    )
    save_chunks(chunks, chunks_path)

    print("[4/5] Building embeddings + FAISS index...")
    audit = build_and_save_index(chunks, faiss_path, chunk_map_path, row_map_path)
    print(
        "[audit] FAISS row mapping verified: "
        f"{audit['rows_checked']} rows aligned with {audit['chunk_count']} chunks."
    )

    print("[5/5] Done.")
    print(f"Artifacts saved to: {output_dir}")


def cmd_ask(
    output_dir: Path,
    question: str | None,
    provider: str,
    model: str,
    full_context_max_chars: int,
    max_top_k: int,
    allow_inference: bool,
    allow_online: bool,
    online_top_k: int,
    debug: bool,
) -> None:
    """Ask questions directly against transcript with the rebuilt QA engine."""
    transcript_path = output_dir / "transcript.json"
    if not transcript_path.exists():
        raise FileNotFoundError(
            f"Missing transcript at {transcript_path}. Run build first."
        )

    print("[1/1] Loading transcript QA engine...")

    def _run_answer(
        q_text: str,
        active_model: str,
    ) -> tuple[str, list]:
        return answer_question(
            question=q_text,
            transcript_path=transcript_path,
            provider=provider,
            model=active_model,
            allow_inference=allow_inference,
            full_context_max_chars=full_context_max_chars,
            evidence_max_windows=max(6, max_top_k),
            allow_online=allow_online,
            online_top_k=online_top_k,
        )

    def ask_once(q_text: str) -> None:
        print("[qa] Loading transcript context and answering...")
        try:
            answer, evidence = _run_answer(
                q_text=q_text,
                active_model=model,
            )
        except RuntimeError as exc:
            message = str(exc)
            if "OPENROUTER_API_KEY is not set" in message:
                print("\nAnswer:")
                print(
                    "OpenRouter API key missing in this shell. "
                    "Run: $env:OPENROUTER_API_KEY='YOUR_KEY' and retry."
                )
                return
            if "IBM_WATSON_API_KEY is not set" in message:
                print("\nAnswer:")
                print(
                    "IBM Watson API key missing in this shell. "
                    "Run: $env:IBM_WATSON_API_KEY='YOUR_KEY' and retry."
                )
                return
            if "IBM_WATSON_URL is not set" in message:
                print("\nAnswer:")
                print(
                    "IBM Watson URL missing in this shell. "
                    "Run: $env:IBM_WATSON_URL='https://<region>.ml.cloud.ibm.com' and retry."
                )
                return
            if "IBM_WATSON_PROJECT_ID is not set" in message:
                print("\nAnswer:")
                print("IBM Watson project ID missing in this shell. Run: $env:IBM_WATSON_PROJECT_ID='YOUR_PROJECT_ID' and retry.")
                return
            print("\nAnswer:")
            print(f"Provider error: {message}")
            return
        except Exception as exc:
            print("\nAnswer:")
            print(f"Unexpected error while answering: {exc}")
            return

        if debug and evidence:
            print("\nTop evidence windows:")
            for item in evidence:
                print(
                    f"- {_fmt_time(item.start)}-{_fmt_time(item.end)} "
                    f"(score={item.score:.4f})"
                )
        print("\nAnswer:")
        print(answer)

    def _fmt_time(seconds: float) -> str:
        total = max(int(round(seconds)), 0)
        m = (total % 3600) // 60
        s = total % 60
        h = total // 3600
        if h > 0:
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    if question:
        ask_once(question)
    else:
        print("\n[Interactive Mode] Type 'exit' or 'quit' to stop.")
        while True:
            try:
                user_input = input("\nQuestion: ").strip()
                if user_input.lower() in ("exit", "quit"):
                    break
                if not user_input:
                    continue
                ask_once(user_input)
            except KeyboardInterrupt:
                print("\nExiting...")
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcript QA with RAG")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build transcript + FAISS index artifacts")
    build_parser.add_argument("--video", type=Path, required=True, help="Path to input .mp4 video")
    build_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory to save generated artifacts",
    )
    build_parser.add_argument(
        "--whisper-model",
        type=str,
        default="small",
        help="Whisper model to use (e.g., small, medium, large-v3)",
    )
    build_parser.add_argument(
        "--whisper-task",
        type=str,
        choices=["transcribe", "translate"],
        default=None,
        help="Optional Whisper task",
    )
    build_parser.add_argument(
        "--whisper-language",
        type=str,
        default=None,
        help="Optional language code (e.g., ko, en)",
    )
    build_parser.add_argument(
        "--trim-silence",
        action="store_true",
        help="Trim long silence during audio extraction.",
    )
    build_parser.add_argument(
        "--no-clean-artifacts",
        action="store_true",
        help="Disable ASR artifact cleanup pass.",
    )
    build_parser.add_argument(
        "--chunk-overlap-words",
        type=int,
        default=20,
        help="Word overlap between adjacent chunks.",
    )
    build_parser.add_argument(
        "--allow-non-gta5",
        action="store_true",
        help="Disable GTA 5-only guard (enabled by default).",
    )

    ask_parser = subparsers.add_parser("ask", help="Ask a question against transcript artifacts")
    ask_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory containing saved artifacts",
    )
    ask_parser.add_argument("--question", type=str, default=None, help="Question text (optional)")
    ask_parser.add_argument(
        "--provider",
        type=str,
        choices=["openrouter", "watson"],
        default="openrouter",
        help="LLM provider to use for QA.",
    )
    ask_parser.add_argument(
        "--model",
        type=str,
        default="openrouter/free",
        help="Model ID for the selected provider (default: openrouter/free).",
    )
    ask_parser.add_argument(
        "--full-context-max-chars",
        type=int,
        default=40000,
        help="Max transcript context characters sent to the LLM (0 disables trimming).",
    )
    ask_parser.add_argument(
        "--max-top-k",
        type=int,
        default=8,
        help="Number of top evidence windows considered by the QA engine.",
    )
    ask_parser.add_argument(
        "--allow-inference",
        action="store_true",
        help="Allow best-effort inference from transcript terms.",
    )
    ask_parser.add_argument(
        "--allow-online",
        action="store_true",
        help="If transcript evidence is insufficient, use online lookup fallback.",
    )
    ask_parser.add_argument(
        "--online-top-k",
        type=int,
        default=3,
        help="Number of web snippets fetched for online fallback.",
    )
    ask_parser.add_argument(
        "--debug",
        action="store_true",
        help="Print retrieval component scores for debugging.",
    )

    args = parser.parse_args()

    if args.command == "build":
        cmd_build(
            video_path=args.video,
            output_dir=args.output_dir,
            whisper_model=args.whisper_model,
            whisper_task=args.whisper_task,
            whisper_language=args.whisper_language,
            trim_silence=args.trim_silence,
            clean_artifacts=not args.no_clean_artifacts,
            chunk_overlap_words=args.chunk_overlap_words,
            require_gta5=not args.allow_non_gta5,
        )
    elif args.command == "ask":
        cmd_ask(
            output_dir=args.output_dir,
            question=args.question,
            provider=args.provider,
            model=args.model,
            full_context_max_chars=args.full_context_max_chars,
            max_top_k=args.max_top_k,
            allow_inference=args.allow_inference,
            allow_online=args.allow_online,
            online_top_k=args.online_top_k,
            debug=args.debug,
        )
if __name__ == "__main__":
    main()
