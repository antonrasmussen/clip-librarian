from __future__ import annotations

from pathlib import Path

import gradio as gr

from clip_librarian.config import Settings, load_settings
from clip_librarian.pipeline import IngestOptions, ingest_iter
from clip_librarian.wiki import WikiStore


def _video_path(video) -> Path | None:
    if video is None:
        return None
    if isinstance(video, (str, Path)):
        return Path(video)
    if isinstance(video, dict):
        for key in ("path", "name", "video"):
            if video.get(key):
                return Path(video[key])
    return Path(str(video))


def build_demo(settings: Settings | None = None) -> gr.Blocks:
    cfg = settings or load_settings()
    wiki = WikiStore(cfg.wiki_dir, cfg.index_path)

    def refresh_clips():
        clips = wiki.list_clips()
        labels = [f"{c['title']} ({c['clip_id']})" for c in clips]
        mapping = {label: c["clip_id"] for label, c in zip(labels, clips)}
        return gr.update(choices=labels, value=labels[0] if labels else None), mapping

    def run_ingest(youtube_url, video, mode, whisper, prefer_captions, chunk_s, max_chunks, refine):
        url = (youtube_url or "").strip()
        if url:
            source: str | Path = url
        else:
            path = _video_path(video)
            if path is None or not path.exists():
                yield "Paste a YouTube URL or upload a video.", "", [], None
                return
            source = path
        opts = IngestOptions(
            mode=mode,
            whisper=bool(whisper),
            chunk_s=float(chunk_s or 45),
            max_chunks=int(max_chunks or 0),
            refine_diagrams=bool(refine),
            prefer_captions=bool(prefer_captions),
        )
        log: list[str] = []
        overview = ""
        gallery: list[str] = []
        clip_id = None
        try:
            for kind, payload in ingest_iter(source, options=opts, settings=cfg):
                if kind == "status":
                    log.append(str(payload))
                    yield "\n".join(log), overview, gallery, clip_id
                elif kind == "done":
                    clip_id = payload.clip_id
                    overview = (payload.wiki_dir / "index.md").read_text(encoding="utf-8")
                    gallery = [str(p) for p in payload.diagram_paths]
                    log.append("Done.")
                    yield "\n".join(log), overview, gallery, clip_id
        except Exception as exc:  # noqa: BLE001 — show in UI
            log.append(f"Error: {exc}")
            yield "\n".join(log), overview, gallery, clip_id

    def open_clip(label, mapping):
        mapping = mapping or {}
        clip_id = mapping.get(label)
        if not clip_id:
            return gr.update(choices=[], value=None), "", []
        pages = wiki.page_paths(clip_id)
        rels = [p.relative_to(wiki.clip_dir(clip_id)).as_posix() for p in pages]
        body = wiki.read_page(clip_id, rels[0]) if rels else ""
        diagrams = sorted((wiki.clip_dir(clip_id) / "diagrams").glob("*.jpg"))
        return gr.update(choices=rels, value=rels[0] if rels else None), body, [str(p) for p in diagrams]

    def open_page(label, mapping, relpath):
        mapping = mapping or {}
        clip_id = mapping.get(label)
        if not clip_id or not relpath:
            return ""
        return wiki.read_page(clip_id, relpath)

    def run_search(query):
        hits = wiki.search(query or "")
        if not hits:
            return "_No matches._" if (query or "").strip() else "_Type a query._"
        lines = ["### Search results", ""]
        for hit in hits:
            lines.append(f"**{hit['title']}** · `{hit['clip_id']}` · `{hit['path']}`")
            lines.append(f"{hit['snippet']}")
            lines.append("")
        return "\n".join(lines)

    with gr.Blocks(title="Clip Librarian") as demo:
        gr.Markdown(
            """
# Clip Librarian
YouTube links or local recordings → a searchable markdown wiki.

Muse Glimmer reads the pictures. Whisper (or YouTube captions) hears the words. Analysis stays on this machine.
            """.strip()
        )
        clip_map = gr.State({})

        with gr.Tabs():
            with gr.Tab("Ingest"):
                with gr.Row():
                    with gr.Column():
                        youtube_url = gr.Textbox(
                            label="YouTube URL",
                            placeholder="https://www.youtube.com/watch?v=…",
                        )
                        video = gr.Video(label="Or upload a file", sources=["upload"])
                    with gr.Column():
                        mode = gr.Radio(
                            choices=["full", "scenes", "dry"],
                            value="scenes",
                            label="Mode",
                            info="full = every 45s chunk · scenes = cut-aware (faster) · dry = FFmpeg only",
                        )
                        whisper = gr.Checkbox(value=True, label="Local Whisper if no captions")
                        prefer_captions = gr.Checkbox(
                            value=True,
                            label="Prefer YouTube captions when available",
                        )
                        chunk_s = gr.Slider(15, 90, value=45, step=5, label="Chunk length (seconds)")
                        max_chunks = gr.Number(value=0, precision=0, label="Max windows (0 = default)")
                        refine = gr.Checkbox(value=True, label="Refine diagram stills with Glimmer")
                        go = gr.Button("Ingest", variant="primary")
                log = gr.Textbox(label="Log", lines=12)
                overview = gr.Markdown(label="Wiki index")
                gallery = gr.Gallery(label="Diagrams", columns=3, height=360)
                last_clip = gr.Textbox(visible=False)

            with gr.Tab("Library") as library_tab:
                with gr.Row():
                    clip_dd = gr.Dropdown(label="Clip", choices=[])
                    page_dd = gr.Dropdown(label="Page", choices=[])
                    refresh_btn = gr.Button("Refresh", scale=0)
                page_md = gr.Markdown()
                lib_gallery = gr.Gallery(label="Diagrams", columns=3, height=320)

            with gr.Tab("Search"):
                query = gr.Textbox(label="Query", placeholder="attention residual stream …")
                search_btn = gr.Button("Search", variant="primary")
                results = gr.Markdown()

        go.click(
            fn=run_ingest,
            inputs=[youtube_url, video, mode, whisper, prefer_captions, chunk_s, max_chunks, refine],
            outputs=[log, overview, gallery, last_clip],
        )

        def _on_library_open():
            update, mapping = refresh_clips()
            labels = list(mapping.keys())
            if not labels:
                return update, mapping, gr.update(choices=[], value=None), "", []
            page_update, body, diagrams = open_clip(labels[0], mapping)
            return update, mapping, page_update, body, diagrams

        library_outputs = [clip_dd, clip_map, page_dd, page_md, lib_gallery]
        library_tab.select(fn=_on_library_open, outputs=library_outputs)
        refresh_btn.click(fn=_on_library_open, outputs=library_outputs)
        clip_dd.change(fn=open_clip, inputs=[clip_dd, clip_map], outputs=[page_dd, page_md, lib_gallery])
        page_dd.change(fn=open_page, inputs=[clip_dd, clip_map, page_dd], outputs=[page_md])
        search_btn.click(fn=run_search, inputs=[query], outputs=[results])
        query.submit(fn=run_search, inputs=[query], outputs=[results])

    return demo


def launch() -> None:
    build_demo().launch()


if __name__ == "__main__":
    launch()
