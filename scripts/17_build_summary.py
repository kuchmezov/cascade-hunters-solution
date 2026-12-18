"""Build the 1-2 page project summary: report/summary.html (self-contained) and report/summary.pdf.

Team name, repository URL and the AI-assistance note come from report/submission_meta.json, so the
document can be rebuilt after the repository is published:

    python scripts/17_build_summary.py

The PDF is printed by a headless Chromium browser (Edge or Chrome; set CHROME_PATH to override).
The script fails if the PDF is longer than two pages (hackathon limit).
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
TEMPLATE = REPORT / "summary_template.html"
META = REPORT / "submission_meta.json"
OUT_HTML = REPORT / "summary.html"
OUT_PDF = REPORT / "summary.pdf"
MAX_PAGES = 2

DEFAULT_META = {
    "team": "<team name>",
    "repo": "<public repository URL>",
    "video": "<video URL>",
    "ai_note": "",
}


def load_meta() -> dict:
    meta = dict(DEFAULT_META)
    if META.exists():
        meta.update(json.loads(META.read_text(encoding="utf-8")))
    return meta


def find_browser() -> str:
    cands = [os.environ.get("CHROME_PATH", ""),
             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Google\Chrome\Application\chrome.exe",
             shutil.which("chromium") or "", shutil.which("chromium-browser") or "",
             shutil.which("google-chrome") or "", shutil.which("microsoft-edge") or ""]
    for c in cands:
        if c and Path(c).exists():
            return c
    sys.exit("no Chromium-based browser found: set CHROME_PATH")


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fill(template: str, meta: dict) -> str:
    # optional header fields: dropped while they are still placeholders, so the PDF never shows "<team name>"
    for key in ("team", "repo"):
        if not meta.get(key) or meta[key] == DEFAULT_META[key]:
            template = re.sub(rf'<span data-opt="{key}">.*?</span>', "", template, flags=re.S)
    html = template.replace("{{TEAM}}", esc(meta["team"])).replace("{{REPO}}", esc(meta["repo"]))
    html = html.replace("{{VIDEO}}", esc(meta["video"])).replace("{{AI_NOTE}}", esc(meta.get("ai_note", "")))
    left = re.findall(r"\{\{[A-Z_]+\}\}", html)
    if left:
        sys.exit(f"unfilled placeholders in the template: {sorted(set(left))}")

    def embed(m: re.Match) -> str:
        path = REPORT / m.group(1)
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{data}"'

    return re.sub(r'src="(figures/[^"]+\.png)"', embed, html)


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    browser = find_browser()
    with tempfile.TemporaryDirectory() as prof:
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
               "--print-to-pdf-no-header", f"--user-data-dir={prof}", f"--print-to-pdf={pdf_path}",
               html_path.resolve().as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)


def count_pages(pdf_path: Path) -> int:
    return len(re.findall(rb"/Type\s*/Page(?![s\w])", pdf_path.read_bytes()))


def main() -> None:
    meta = load_meta()
    html = fill(TEMPLATE.read_text(encoding="utf-8"), meta)
    OUT_HTML.write_text(html, encoding="utf-8")
    if OUT_PDF.exists():
        OUT_PDF.unlink()
    print_pdf(OUT_HTML, OUT_PDF)
    n = count_pages(OUT_PDF)
    print(f"wrote {OUT_HTML.relative_to(ROOT)} and {OUT_PDF.relative_to(ROOT)}: {n} page(s), "
          f"{OUT_PDF.stat().st_size / 1e6:.2f} MB")
    for key in ("team", "repo"):
        if meta[key] == DEFAULT_META[key]:
            print(f"note: '{key}' is still a placeholder - edit {META.relative_to(ROOT)} and rerun")
    if n > MAX_PAGES:
        sys.exit(f"summary is {n} pages, the limit is {MAX_PAGES}")


if __name__ == "__main__":
    main()
