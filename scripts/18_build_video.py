"""Build the ~2.5-minute pitch video: slides (HTML -> PNG via headless Edge/Chrome), studio-grade neural narration
(Microsoft Azure Neural TTS via edge-tts, with offline Windows SAPI fallback), subtitles (SRT) and MP4 (ffmpeg).

    python scripts/18_build_video.py            # -> report/video/cascade_hunters.mp4, .srt, report/video_script.md

Team name and repository URL come from report/submission_meta.json (see scripts/17_build_summary.py).
Pass --voice <edge-tts voice> (default en-US-ChristopherNeural), --sapi (offline fallback) or --no-tts (silent).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "video"
BUILD = OUT / "build"

BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
NEURAL_VOICE, NEURAL_RATE = "en-US-ChristopherNeural", "+18%"
NEURAL_FALLBACKS = ("en-US-ChristopherNeural", "en-US-GuyNeural", "en-US-EricNeural", "en-US-AriaNeural")
VOICE, RATE = "Microsoft Zira Desktop", 1
LEAD_IN, TAIL = 0.22, 0.38   # seconds of silence before / after each slide's narration

# Stretch slide: numbers from results/task3_v2/features_theory.csv (full step-0.1 runs s01_*, scripts/15_stretch_runs.py)
STRETCH = dict(
    callouts=[("g", "solver, not mean field", "IPT + CT-QMC mean field (lmf): gap 55, branch 48 meV — unchanged"),
              ("g", "not temperature", "5.8 K trims the energies by only 11% (gap 49 vs 28 meV in CT-QMC)"),
              ("g", "Oh 2021 at 1.13°", "larger angle → smaller cascade (−11/−17%): Oh's big gap needs strong coupling")],
    say="For the stretch goal, we ran three new full solver cascades. Putting Crippa's C-T-Q-M-C mean field inside "
        "I-P-T changes nothing, and cooling to five point eight Kelvin trims energies by only eleven percent: "
        "the factor of two comes from the I-P-T impurity solver itself. At Oh's one point one three degrees the "
        "cascade shrinks, confirming strong coupling.",
)

CSS = f"""
html,body{{margin:0;width:1920px;height:1080px;overflow:hidden;background:#fff;
  font-family:"Segoe UI",Calibri,Arial,sans-serif;color:{INK}}}
.top{{position:absolute;left:84px;right:84px;top:40px;display:flex;justify-content:space-between;color:{INK2};font-size:24px}}
h1{{position:absolute;left:84px;right:84px;top:86px;margin:0;font-size:56px;line-height:1.12;font-weight:700}}
.fig{{position:absolute;left:84px;right:84px;top:232px;bottom:238px;display:flex;align-items:center;justify-content:center}}
.fig img{{max-width:100%;max-height:100%}}
.callouts{{position:absolute;left:84px;right:84px;bottom:56px;display:flex;gap:26px}}
.c{{flex:1;border-left:7px solid {BLUE};background:#f2f6fc;padding:14px 22px;font-size:25px;line-height:1.25;color:#333}}
.c b{{font-size:40px;display:block;color:{INK};margin-bottom:2px}}
.c.o{{border-left-color:{ORANGE};background:#fef4ee}} .c.g{{border-left-color:{AQUA};background:#ebf9f5}}
.c.k{{border-left-color:#a8a8a8;background:#f4f4f4}}
.steps{{position:absolute;left:84px;right:84px;top:250px;display:flex;gap:22px;align-items:stretch}}
.s{{flex:1;background:#f2f6fc;border-top:8px solid {BLUE};padding:28px 28px 34px 28px;font-size:32px;line-height:1.32;color:#333;min-height:560px}}
.s .k{{font-size:64px;font-weight:700;color:{BLUE};line-height:1}}
.s b{{display:block;font-size:38px;color:{INK};margin:10px 0 14px 0;line-height:1.15}}
.arrow{{align-self:center;font-size:56px;color:#bbb}}
.foot{{position:absolute;left:84px;right:84px;bottom:70px;font-size:30px;color:#333}}
.title h1{{top:120px;font-size:100px}}
.title .subt{{position:absolute;left:84px;right:84px;top:250px;font-size:40px;line-height:1.3;color:#333}}
.title .meta{{position:absolute;left:84px;right:84px;top:390px;font-size:30px;color:{INK2}}}
.title .strip{{position:absolute;left:40px;right:40px;bottom:10px;height:560px;overflow:hidden}}
.title .strip img{{width:100%;margin-top:-58px}}
pre{{position:absolute;left:84px;right:84px;top:250px;margin:0;background:#f6f6f6;border-left:7px solid #a8a8a8;
  padding:26px 32px;font-family:Consolas,monospace;font-size:30px;line-height:1.45;color:#222;white-space:pre-wrap}}
"""


def meta() -> dict:
    p = ROOT / "report" / "submission_meta.json"
    m = {"team": "<team name>", "repo": "<public repository URL>"}
    if p.exists():
        m.update(json.loads(p.read_text(encoding="utf-8")))
    return m


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def img(name: str) -> str:
    return (FIG / name).resolve().as_uri()


def callouts(items) -> str:
    return '<div class="callouts">' + "".join(
        f'<div class="c {cls}"><b>{big}</b>{small}</div>' for cls, big, small in items) + "</div>"


def page(body: str, n: int, total: int, cls: str = "") -> str:
    top = ('<div class="top"><span>Cascade Hunters · ML for Microscopy Hackathon 3 · challenge 2.3</span>'
           f'<span>{n}/{total}</span></div>') if cls != "title" else ""
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head>'
            f'<body class="{cls}">{top}{body}</body></html>')


def slides(m: dict) -> list[dict]:
    team = "" if m["team"].startswith("<") else f" · {esc(m['team'])}"
    repo = "see the links in the submission" if m["repo"].startswith("<") else esc(m["repo"])
    S = []
    S.append(dict(cls="title", body=f"""
<h1>Cascade Hunters</h1>
<div class="subt">Exact inversion of the STM measurement model, and solver-calibrated cascade features for real magic-angle graphene</div>
<div class="meta">ML for Microscopy Hackathon 3 · Challenge 2.3{team}</div>
<div class="strip"><img src="{img('fig2_cascades.png')}"></div>""",
        say="Cascade Hunters. For the scored pseudo-experiments, we invert the S-T-M measurement model exactly. "
            "For real samples, we first measure the bias of the fast I-P-T solver against C-T-Q-M-C, and only then read the samples."))
    S.append(dict(body=f"""
<h1>Which simulation matches a measured cascade?</h1>
<div class="fig"><img src="{img('fig2_cascades.png')}"></div>""" + callouts([
        ("", "86 DMFT cascades", "θ 1.00–1.10°, screening ε 4–10, tunnelling ratio w0/w1 0.7–0.9"),
        ("o", "CT-QMC reference", "the more accurate solver, at one point: θ 1.05°, ε 6, w0/w1 0.8"),
        ("k", "all 7 datasets", "Wong, Oh, Choi STM + Xiao QTM + Zhang μ(ν) + Yu B-field + Hu optical")]),
        say="In magic-angle graphene, tunnelling spectra jump and reset at every integer filling. This is a cascade. "
            "The organisers simulated eighty-six cascades with D-M-F-T, varying the twist angle, the dielectric screening epsilon, "
            "and the tunnelling ratio. Which simulation matches a real microscope measurement?"))
    S.append(dict(body="""
<h1>Task 2: invert the measurement model, don’t learn it</h1>
<div class="steps">
 <div class="s"><div class="k">1</div><b>Particle–hole pre-calibration</b>A(ω,−ν) = A(−ω,ν) in theory: the measured asymmetry gives gate offset, lever-arm non-linearity and bias offset, model-free</div>
 <div class="arrow">›</div>
 <div class="s"><div class="k">2</div><b>Screen all 86 cascades</b>setpoint scale and smooth background eliminated in closed form (numba)</div>
 <div class="arrow">›</div>
 <div class="s"><div class="k">3</div><b>Profile likelihood</b>6-D → 8-D nuisance fit incl. filling inhomogeneity; multi-start rescue</div>
 <div class="arrow">›</div>
 <div class="s"><div class="k">4</div><b>Calibrated σ</b>Bayesian average with an independent SBI classifier</div>
</div>
<div class="foot">uses only <b>didv, bias, gate</b> · never the answers · 4.8 s per item on a laptop CPU</div>""",
        say="Instead of training a black box, we invert the published measurement model directly. Theory is particle-hole "
            "symmetric, so the asymmetry of a measured map reveals the gate and bias distortions, completely model-free. "
            "Next, all eighty-six cascades are screened with setpoint scale and background eliminated in closed form, "
            "and the leading candidates are refined by profile likelihood."))
    S.append(dict(body=f"""
<h1>Task 2: every validation item identified exactly</h1>
<div class="fig"><img src="{img('fig1_task2.png')}"></div>""" + callouts([
        ("", "1.000", "official dev scorer, 60/60, 2σ coverage 1.00"),
        ("", "360/360", "fresh validation items (baseline 0.857)"),
        ("", "60/60", "out of distribution, 3× hard distortions (baseline 0.517)"),
        ("", "≥ 2.35×", "loss margin over the runner-up on every hidden test item")]),
        say="Every validation item is identified exactly: sixty of sixty on the official scorer, three hundred sixty of "
            "three hundred sixty on fresh data, and sixty of sixty at three-times out-of-distribution distortion. "
            "On all two hundred forty hidden test items, the winner beats the runner-up by at least two point three five times, "
            "matching an independent S-B-I classifier on every item."))
    S.append(dict(body=f"""
<h1>Task 1: the same features on theory and experiment</h1>
<div class="fig"><img src="{img('fig3_features.png')}"></div>""" + callouts([
        ("o", "× 0.51 & × 0.57", "CT-QMC / IPT ratios: CNP gap 28.0 vs 54.8 meV; branch 26.2 vs 46.3 meV"),
        ("o", "pins less, resets earlier", "IPT: pinned 0.37 vs 0.51, reset −0.18 vs −0.10"),
        ("k", "what theory misses", "every sample resets later than any solver (+0.21); e–h asymmetry up to 17 meV")]),
        say="For real data, identical code measures four features on theory and experiment: the reset after each integer, "
            "the pinned window, the Hubbard branch, and the charge-neutrality gap. At the reference point, I-P-T nearly "
            "doubles both energy scales relative to C-T-Q-M-C: fifty-five versus twenty-eight milli-electron-volts on the "
            "gap, forty-six versus twenty-six on the branch. And every sample resets later than any solver."))
    S.append(dict(body=f"""
<h1>Task 3: calibrate the solver, then read the samples</h1>
<div class="fig"><img src="{img('fig4_task3.png')}"></div>""" + callouts([
        ("o", "rejected: 4 of 5 → 0", "raw IPT fails on 4 of 5 testable maps, calibrated on none; held-out gaps 6/6"),
        ("", "same device: 0.69σ", "Wong 2020 vs Oh 2021: ε 4.8 ± 1.1 vs 3.9 ± 0.7, the strong-coupling edge"),
        ("k", "θ: flat profile (Δχ² ≤ 0.44)", "practically unidentifiable at B=0; magneto-geometric check at B>0 (next)")]),
        say="Raw I-P-T is rejected on four of five testable maps; calibrated to C-T-Q-M-C, none is rejected, and held-out "
            "energies are predicted on all six. Wong twenty-twenty and Oh twenty-twenty-one agree within zero point seven "
            "sigma, p equals zero point five five, at epsilon around four."))
    S.append(dict(body=f"""
<h1>Practical θ limit at B = 0, AB &amp; 9 T diagnostics, all 7 papers</h1>
<div class="fig"><img src="{img('fig6_deep_physics.png')}"></div>""" + callouts([
        ("", "θ: B = 0 vs B > 0", "clean QMC at 1.05° → our inverter lands on 1.00°, ε = 8; Yu Středa: 1.048° & 1.076° (vs 1.06°, 1.09°)"),
        ("o", "AB & 9 T diagnostics", "AB μ(ν) tracks Zhang (r = 0.95, detrended 0.72); at 9 T only the CNP gap shrinks (−44 %)"),
        ("g", "same ≈ 40 K scale", "CT-QMC melts at ≈ 41 K (11.6 K grid), Zhang at 43 K; late resets also with no tip")]),
        say="At zero field, theta is practically unidentifiable: fed noiseless C-T-Q-M-C at one point zero five degrees, "
            "our exact inverter lands on the grid edge, because the solver error is as large as the whole theta signal. "
            "A magnetic field restores a geometric handle: the Streda spacing in Yu's data returns both twist angles to "
            "about one percent. At nine tesla only the charge-neutrality gap shrinks, a field effect beyond the zero-field model."))
    S.append(dict(body=f"""
<h1>Stretch: new cascades beyond the grid</h1>
<div class="fig"><img src="{img('fig5_stretch.png')}"></div>""" + callouts(STRETCH["callouts"]),
        say=STRETCH["say"]))
    S.append(dict(body=f"""
<h1>Reproducible on a laptop CPU</h1>
<pre>python scripts/05_eval_v2_benchmark.py --split test   # Task 2 inverter
python scripts/13_calibrated_sigmas.py                # σ + submission CSV
python scripts/14_task3_features_fit.py               # Tasks 1 + 3
python scripts/19_deep_physics_proofs.py              # θ limit, Streda, AB/9T, all 7 papers
python scripts/15_stretch_runs.py                     # new tbg-ipt cascades
pytest                                                # 19 automated tests + CI</pre>
<div class="foot">code, CLI (<code>cascade-bayes</code>) and README: <b>{repo}</b><br>submissions/test_submission.csv · submissions/real_experiments_submission.csv · report/summary.pdf</div>""",
        say="Every number, figure and cascade is reproducible on a laptop C-P-U with nineteen automated tests and a command-line tool. Thank you."))
    return S


def display_text(say: str) -> str:
    rep = {
        "C-T-Q-M-C": "CT-QMC", "C T Q M C": "CT-QMC",
        "I-P-T": "IPT", "I P T": "IPT",
        "D-M-F-T": "DMFT", "D M F T": "DMFT",
        "S-T-M": "STM", "S T M": "STM",
        "Q-T-M": "QTM", "Q T M": "QTM",
        "S-B-I": "SBI", "S B I": "SBI",
        "C-P-U": "CPU", "C P U": "CPU",
        "h-B-N": "hBN", "A-A": "AA",
        "W-S-e-two": "WSe₂", "U-two": "U₂",
        "T B G I P T": "tbg-ipt",
        "milli-electron-volts": "meV", "milli-electron-volt": "meV",
    }
    for a, b in sorted(rep.items(), key=lambda kv: -len(kv[0])):
        say = say.replace(a, b)
    return say


def browser() -> str:
    for c in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(c).exists():
            return c
    sys.exit("no Chromium-based browser found")


def render_png(html: Path, png: Path) -> None:
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([browser(), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                        "--force-device-scale-factor=1", "--window-size=1920,1080", f"--user-data-dir={prof}",
                        "--default-background-color=FFFFFFFF", f"--screenshot={png}", html.resolve().as_uri()],
                       check=True, capture_output=True, timeout=120)


def tts_sapi(items: list[tuple[str, Path]]) -> None:
    man = BUILD / "tts.json"
    man.write_text(json.dumps([{"text": t, "wav": str(w)} for t, w in items]), encoding="utf-8")
    ps = BUILD / "tts.ps1"
    ps.write_text(f"""param([string]$Manifest)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice("{VOICE}")
$s.Rate = {RATE}
$items = Get-Content -Raw -Encoding UTF8 $Manifest | ConvertFrom-Json
foreach ($it in $items) {{
  $fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(48000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
  $s.SetOutputToWaveFile($it.wav, $fmt)
  $s.Speak($it.text)
  $s.SetOutputToNull()
}}
""", encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps), "-Manifest", str(man)],
                   check=True, capture_output=True, timeout=600)


async def _neural_one(text: str, mp3_path: Path, wav_path: Path, voice: str, rate: str) -> str:
    import edge_tts
    candidates = [voice] + [v for v in NEURAL_FALLBACKS if v != voice]
    last_err = None
    for cand in candidates:
        for attempt in range(3):
            try:
                if mp3_path.exists():
                    mp3_path.unlink()
                comm = edge_tts.Communicate(text, voice=cand, rate=rate)
                await comm.save(str(mp3_path))
                if mp3_path.exists() and mp3_path.stat().st_size > 1000:
                    subprocess.run(
                        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(mp3_path),
                         "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
                        check=True,
                    )
                    await asyncio.sleep(0.35)
                    return cand
            except Exception as e:
                last_err = e
                await asyncio.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"all neural voices failed: {last_err}")


def tts(items: list[tuple[str, Path]], voice: str = NEURAL_VOICE, rate: str = NEURAL_RATE, force_sapi: bool = False) -> str:
    if not force_sapi:
        try:
            import edge_tts  # noqa: F401
            used_voices = []

            async def _run_all():
                for idx, (text, wav_p) in enumerate(items, 1):
                    mp3_p = BUILD / f"slide_{idx:02d}_neural.mp3"
                    spoken = text.replace("C-T-Q-M-C", "CT-QMC").replace("I-P-T", "IPT").replace("D-M-F-T", "DMFT")
                    spoken = spoken.replace("S-T-M", "STM").replace("Q-T-M", "QTM").replace("S-B-I", "SBI").replace("C-P-U", "CPU")
                    used = await _neural_one(spoken, mp3_p, wav_p, voice=voice, rate=rate)
                    used_voices.append(used)

            asyncio.run(_run_all())
            uniq = ", ".join(dict.fromkeys(used_voices))
            return f"Azure Neural TTS ({uniq}, rate={rate})"
        except Exception as e:
            print(f"warning: edge-tts neural synthesis unavailable ({e}); falling back to Windows SAPI")
    tts_sapi(items)
    return f"Windows SAPI ({VOICE})"


def wav_seconds(p: Path) -> float:
    with wave.open(str(p)) as w:
        return w.getnframes() / w.getframerate()


def srt_time(t: float) -> str:
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s - int(s)) * 1000)):03d}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--sapi", action="store_true", help="Force legacy offline Windows SAPI voice instead of Azure Neural TTS")
    ap.add_argument("--voice", default=NEURAL_VOICE, help="edge-tts neural voice name")
    ap.add_argument("--rate", default=NEURAL_RATE, help="edge-tts speaking rate (e.g. +13%%)")
    ap.add_argument("--reuse-slides", action="store_true", help="Reuse already-rendered slide_XX.png if present")
    args = ap.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    S = slides(meta())
    for i, sl in enumerate(S, 1):
        h = BUILD / f"slide_{i:02d}.html"
        png = BUILD / f"slide_{i:02d}.png"
        h.write_text(page(sl["body"], i, len(S), sl.get("cls", "")), encoding="utf-8")
        if not (args.reuse_slides and png.exists()):
            render_png(h, png)
    print(f"rendered {len(S)} slides")

    # narration script (for a human voice-over, and for the record)
    md = ["# Video script (~2.5 min)", "", "Slides: `report/video/build/slide_XX.png`; built by `scripts/18_build_video.py`.", ""]
    for i, sl in enumerate(S, 1):
        md += [f"**Slide {i}.** {display_text(sl['say'])}", ""]
    (ROOT / "report" / "video_script.md").write_text("\n".join(md), encoding="utf-8")

    wavs = [BUILD / f"slide_{i:02d}.wav" for i in range(1, len(S) + 1)]
    if args.no_tts:
        durs = [max(4.0, len(sl["say"].split()) / 2.6) for sl in S]
    else:
        engine = tts([(sl["say"], w) for sl, w in zip(S, wavs)], voice=args.voice, rate=args.rate, force_sapi=args.sapi)
        print(f"synthesised narration using {engine}")
        durs = [wav_seconds(w) for w in wavs]

    segs, t0, srt, k = [], 0.0, [], 1
    for i, (sl, d) in enumerate(zip(S, durs), 1):
        seg = BUILD / f"seg_{i:02d}.mp4"
        total = LEAD_IN + d + TAIL
        fade_out_st = max(0.0, total - 0.22)
        vf = ["-vf", f"fade=t=in:st=0:d=0.22,fade=t=out:st={fade_out_st:.3f}:d=0.22"]
        vid = ["-loop", "1", "-framerate", "30", "-i", str(BUILD / f"slide_{i:02d}.png")]
        if args.no_tts:
            aud = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono"]
            af = []
        else:
            aud = ["-i", str(wavs[i - 1])]
            af = ["-af", f"adelay={int(LEAD_IN * 1000)},apad=pad_dur={TAIL}"]
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *vid, *aud, *vf, *af, "-t", f"{total:.3f}",
                        "-c:v", "libx264", "-preset", "medium", "-tune", "stillimage", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "1", str(seg)], check=True)
        segs.append(seg)
        # subtitles: one cue per sentence, timed in proportion to its length
        sents = [x for x in re.split(r"(?<=[.?!])\s+", display_text(sl["say"]).strip()) if x]
        w = [len(x) for x in sents]
        t = t0 + LEAD_IN
        for x, n in zip(sents, w):
            dt = d * n / sum(w)
            srt += [str(k), f"{srt_time(t)} --> {srt_time(t + dt)}", x, ""]
            k += 1
            t += dt
        t0 += total
    lst = BUILD / "concat.txt"
    lst.write_text("".join(f"file '{s.as_posix()}'\n" for s in segs), encoding="utf-8")
    mp4 = OUT / "cascade_hunters.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(mp4)], check=True)
    (OUT / "cascade_hunters.srt").write_text("\n".join(srt), encoding="utf-8")
    print(f"video {mp4.relative_to(ROOT)}: {t0:.1f} s ({t0 / 60:.2f} min), {mp4.stat().st_size / 1e6:.1f} MB")
    for i, d in enumerate(durs, 1):
        print(f"  slide {i}: {LEAD_IN + d + TAIL:5.1f} s")
    if t0 > 180:
        print("WARNING: longer than 3 minutes (form limit)")


if __name__ == "__main__":
    main()
