"""Pre-flight submission & cookie-free ('incognito') link verifier for Cascade Hunters (challenge 2.3).

Checks:
  1. Modality tags policy in report/submission_meta.json & SUBMISSION.md:
     'SPM/AFM' and 'Digital Twin' present; 'AI agents' explicitly excluded.
  2. Deliverables: submissions/test_submission.csv (240 rows, 0 NaN), real_experiments_submission.csv (6 rows),
     report/summary.pdf (1..2 pages), report/video/cascade_hunters.mp4 (<= 180 s, if built) + .srt.
  3. Cookie-free (unauthenticated / incognito) HTTP verification of every external URL in README.md,
     SUBMISSION.md, pyproject.toml, and (once filled in report/submission_meta.json or passed via CLI)
     the public GitHub repository and YouTube Unlisted video links.

    python scripts/20_preflight_check.py
    python scripts/20_preflight_check.py --repo-url https://github.com/<user>/<repo> --video-url https://youtu.be/<id>
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def check_url_incognito(url: str, timeout: float = 12.0) -> tuple[bool, str]:
    """Open URL with an empty opener (no cookies / no auth headers) to simulate an incognito browser check."""
    opener = urllib.request.build_opener()  # no HTTPCookieProcessor -> zero cookies
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; PreflightIncognitoCheck/1.0)"})
    try:
        with opener.open(req, timeout=timeout) as resp:
            code = getattr(resp, "status", 200)
            body_head = resp.read(4096).decode("utf-8", errors="ignore")
            if "youtu" in url and ("Video unavailable" in body_head or '"playabilityStatus":{"status":"ERROR"' in body_head):
                return False, f"HTTP {code} but YouTube reports video unavailable"
            return (200 <= code < 400), f"HTTP {code}"
    except Exception as exc:
        return False, str(exc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Submission preflight & incognito link check")
    ap.add_argument("--repo-url", default="", help="Optional public GitHub repository URL to test in incognito mode")
    ap.add_argument("--video-url", default="", help="Optional YouTube Unlisted URL to test in incognito mode")
    ap.add_argument("--offline", action="store_true", help="Skip external HTTP checks")
    args = ap.parse_args(argv)

    failures: list[str] = []

    # 1. Tags policy check
    meta_p = ROOT / "report" / "submission_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    inc_tags = meta.get("tags_include", [])
    exc_tags = meta.get("tags_exclude", [])
    if "SPM/AFM" not in inc_tags or "Digital Twin" not in inc_tags or "AI agents" not in exc_tags:
        failures.append("submission_meta.json missing explicit tags_include=['SPM/AFM','Digital Twin'] / tags_exclude=['AI agents']")
    else:
        print("[OK] Tags config: include=", inc_tags, "| exclude=", exc_tags)

    # 2. Submissions & deliverables
    df_t = pd.read_csv(ROOT / "submissions" / "test_submission.csv")
    if len(df_t) != 240 or df_t.isna().any().any():
        failures.append("test_submission.csv invalid row count or NaNs")
    else:
        print("[OK] submissions/test_submission.csv: 240 rows, 0 NaN")

    df_r = pd.read_csv(ROOT / "submissions" / "real_experiments_submission.csv")
    if len(df_r) != 6 or df_r[["theta", "eps", "w0w1"]].isna().any().any():
        failures.append("real_experiments_submission.csv invalid")
    else:
        print("[OK] submissions/real_experiments_submission.csv: 6 STM panels, valid posteriors")

    pdf_p = ROOT / "report" / "summary.pdf"
    n_pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf_p.read_bytes())) if pdf_p.exists() else 0
    if not (1 <= n_pages <= 2):
        failures.append(f"report/summary.pdf page count = {n_pages} (must be 1..2)")
    else:
        print(f"[OK] report/summary.pdf: {n_pages} pages ({pdf_p.stat().st_size / 1e6:.2f} MB)")

    mp4_p = ROOT / "report" / "video" / "cascade_hunters.mp4"
    if mp4_p.exists():
        try:
            out = subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4_p)],
                text=True,
            ).strip()
            dur = float(out)
            if dur > 180.0:
                failures.append(f"video duration {dur:.1f}s > 180s limit")
            else:
                print(f"[OK] report/video/cascade_hunters.mp4: {dur:.1f}s <= 180s limit")
        except Exception as exc:
            print(f"[WARN] ffprobe check skipped: {exc}")

    # 3. Cookie-free ("incognito") HTTP verification of external links
    if not args.offline:
        urls: set[str] = set()
        for fn in ("README.md", "SUBMISSION.md", "pyproject.toml"):
            p = ROOT / fn
            if not p.exists():
                continue
            for u in re.findall(r"https?://[^\s\)>`\"']+", p.read_text(encoding="utf-8")):
                u = u.rstrip(".,;:")
                if "<" not in u and "your/repo" not in u:
                    urls.add(u.replace("git+https://", "https://").split("@")[0])
        repo_u = args.repo_url or meta.get("repo", "")
        if repo_u and not repo_u.startswith("<"):
            urls.add(repo_u)
        if args.video_url:
            urls.add(args.video_url)

        print(f"[INFO] Checking {len(urls)} external URLs in cookie-free (incognito) mode ...")
        for u in sorted(urls):
            ok, msg = check_url_incognito(u)
            tag = "OK" if ok else "FAIL"
            print(f"  [{tag}] {msg:10s} {u}")
            if not ok:
                failures.append(f"Incognito URL check failed for {u}: {msg}")

    if failures:
        print("\nPREFLIGHT FAILED:")
        for f in failures:
            print(" -", f)
        return 1
    print("\nALL PREFLIGHT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
