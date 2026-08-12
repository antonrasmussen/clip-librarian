from __future__ import annotations

import argparse
import sys

from clip_librarian.config import load_settings
from clip_librarian.pipeline import IngestOptions, ingest
from clip_librarian.wiki import WikiStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="clip-librarian",
        description="Turn local or YouTube recordings into a searchable wiki with Muse Glimmer.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    ingest_p = sub.add_parser("ingest", help="Analyze a video into wiki pages")
    ingest_p.add_argument(
        "video",
        help="Local video path or YouTube URL (youtube.com / youtu.be)",
    )
    ingest_p.add_argument(
        "--mode",
        choices=("full", "scenes", "dry"),
        default="scenes",
        help="full=every chunk, scenes=scene-change windows (default), dry=no Glimmer",
    )
    ingest_p.add_argument("--no-whisper", action="store_true")
    ingest_p.add_argument(
        "--no-captions",
        action="store_true",
        help="Ignore YouTube captions and use Whisper (or nothing) instead",
    )
    ingest_p.add_argument("--chunk-seconds", type=float, default=45.0)
    ingest_p.add_argument("--max-chunks", type=int, default=0)
    ingest_p.add_argument("--no-refine", action="store_true")

    search_p = sub.add_parser("search", help="Full-text search the wiki")
    search_p.add_argument("query")
    search_p.add_argument("--limit", type=int, default=20)

    sub.add_parser("list", help="List ingested clips")
    serve_p = sub.add_parser("serve", help="Launch the Gradio UI")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=7860)

    args = parser.parse_args(argv)
    settings = load_settings()

    if args.cmd == "ingest":
        from clip_librarian.ffmpeg_bin import FfmpegError
        from clip_librarian.glimmer import GlimmerError
        from clip_librarian.youtube import YoutubeError

        try:
            record = ingest(
                args.video,
                IngestOptions(
                    mode=args.mode,
                    whisper=not args.no_whisper,
                    chunk_s=args.chunk_seconds,
                    max_chunks=args.max_chunks,
                    refine_diagrams=not args.no_refine,
                    prefer_captions=not args.no_captions,
                ),
                settings=settings,
                progress=lambda msg: print(msg, flush=True),
            )
        except (YoutubeError, FfmpegError, GlimmerError, FileNotFoundError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"\nDone: {record.wiki_dir / 'index.md'}")
        return 0

    wiki = WikiStore(settings.wiki_dir, settings.index_path)
    if args.cmd == "list":
        clips = wiki.list_clips()
        if not clips:
            print("No clips yet.")
            return 0
        for clip in clips:
            print(f"{clip['clip_id']}\t{clip['title']}")
        return 0

    if args.cmd == "search":
        hits = wiki.search(args.query, limit=args.limit)
        if not hits:
            print("No matches.")
            return 0
        for hit in hits:
            print(f"[{hit['clip_id']}] {hit['title']} ({hit['path']})")
            print(f"  {hit['snippet']}\n")
        return 0

    if args.cmd == "serve":
        from clip_librarian.app import build_demo

        demo = build_demo(settings)
        demo.launch(server_name=args.host, server_port=args.port)
        return 0

    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())
