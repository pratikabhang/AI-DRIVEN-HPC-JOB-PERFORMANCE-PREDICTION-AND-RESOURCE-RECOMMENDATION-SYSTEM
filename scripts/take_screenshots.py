#!/usr/bin/env python3
"""Render the dashboard pages to PNG (WeasyPrint -> PDF -> pdftoppm) for the documents. Uses a throw-away database, runs a few REAL jobs through SLURM
when the scheduler is available (otherwise 'local' mode), and never touches the real database.   python scripts/take_screenshots.py [outdir]"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hpcadvisor.config import detect_hardware, load_config  # noqa: E402
from hpcadvisor.database import Database  # noqa: E402
from hpcadvisor.jobs import JobService  # noqa: E402
from hpcadvisor.predict import Predictor  # noqa: E402
from hpcadvisor.scheduler import SlurmScheduler  # noqa: E402
from hpcadvisor.validation import validate_workload  # noqa: E402
from hpcadvisor.web.app import create_app  # noqa: E402

PAGES = {"01_dashboard": "/", "02_advisor": "/advisor", "03_cluster": "/cluster", "04_jobs": "/jobs", "05_compare": "/compare", "06_models": "/models",
         "07_downloads": "/downloads", "08_versions": "/versions", "09_how_to_run": "/help", "10_applications": "/apps", "11_green": "/green", "12_status": "/status"}

LIGHT = {"--bg": "#f3f5fb", "--surface": "#ffffff", "--surface2": "#f7f8fc", "--ink": "#0f172a", "--mut": "#64748b", "--line": "#e3e8f2", "--brand": "#4f46e5",
         "--brand2": "#06b6d4", "--ok": "#16a34a", "--warn": "#d97706", "--bad": "#dc2626", "--info": "#2563eb"}
SVG_RULES = {  # WeasyPrint ignores page CSS for inline SVG, so the chart classes are turned into presentation attributes (screenshots only)
    "tick": {"fill": LIGHT["--mut"], "font-size": "11"}, "axl": {"fill": LIGHT["--mut"], "font-size": "12"}, "gl": {"stroke": LIGHT["--line"], "stroke-width": "1"},
    "ideal": {"stroke": LIGHT["--mut"], "stroke-width": "1.4", "stroke-dasharray": "5 4"}, "link": {"stroke": LIGHT["--line"], "stroke-width": "2.5"},
    "bigt": {"fill": LIGHT["--ink"], "font-size": "30", "font-weight": "800"}, "nodet": {"fill": LIGHT["--ink"], "font-size": "14", "font-weight": "700"},
    "c-brand": {"fill": LIGHT["--brand"], "stroke": LIGHT["--brand"]}, "c-ok": {"fill": LIGHT["--ok"], "stroke": LIGHT["--ok"]},
    "c-warn": {"fill": LIGHT["--warn"], "stroke": LIGHT["--warn"]}, "c-bad": {"fill": LIGHT["--bad"], "stroke": LIGHT["--bad"]},
    "c-info": {"fill": LIGHT["--info"], "stroke": LIGHT["--info"]}, "c-mut": {"fill": LIGHT["--mut"], "stroke": LIGHT["--mut"]},
    "dot": {"fill-opacity": "0.65"}, "seg": {"fill": "none"},
    "node": {"fill": LIGHT["--surface2"], "stroke": LIGHT["--line"], "stroke-width": "1.5"}, "master": {"fill": "#e6e4fb", "stroke": LIGHT["--brand"], "stroke-width": "2.2"},
}


def prepare_for_print(html: str, css: str) -> str:
    css = re.sub(r"@media print\{.*?\}\s*(?=$|\n)", "", css, flags=re.S)
    for k, v in LIGHT.items():
        css = css.replace(f"var({k})", v)
    css = re.sub(r"@media \(prefers-color-scheme:dark\)\{.*?\}\}", "", css, flags=re.S)

    def svg_fix(m):
        svg = m.group(0)

        def el(e):
            tag, classes = e.group(1), e.group(2).split()
            attrs: dict[str, str] = {}
            for c in classes:
                attrs.update(SVG_RULES.get(c, {}))
            if "node" in classes and "ok" in classes:
                attrs.update({"stroke": LIGHT["--ok"], "stroke-width": "2.2"})
            if "node" in classes and "down" in classes:
                attrs.update({"stroke": LIGHT["--bad"], "stroke-width": "2.2"})
            return f'<{tag} class="{e.group(2)}"' + "".join(f' {k}="{v}"' for k, v in attrs.items())
        return re.sub(r'<(\w+) class="([^"]*)"', el, svg)
    html = re.sub(r"<svg.*?</svg>", svg_fix, html, flags=re.S)
    style = f"<style>{css}\n@page{{size:1640px 4200px;margin:0}} body{{background:{LIGHT['--bg']}}} .app{{min-height:0;background:linear-gradient(to right,#0b1220 252px,{LIGHT['--bg']} 252px)}} .sidebar{{height:auto;position:static}} .topbar{{position:static}}</style>"
    html = re.sub(r'<link rel="stylesheet"[^>]*>', lambda _m: style, html)
    html = re.sub(r"<script[^>]*></script>", "", html)
    return re.sub(r'<i data-pct="([0-9.]+)"></i>', lambda m: f'<i style="width:{float(m.group(1)):.0f}%"></i>', html)


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "screenshots"
    out.mkdir(parents=True, exist_ok=True)
    try:
        import weasyprint
    except ImportError:
        print("pip install weasyprint first")
        return 2
    tmp = Path(tempfile.mkdtemp())
    mode = "slurm" if SlurmScheduler.available() else "local"
    cfg = load_config().override(scheduler={"mode": mode}, paths={"db": str(tmp / "shots.db"), "jobs_dir": str(tmp / "jobs")})
    hw = detect_hardware(cfg)
    db = Database(cfg.path("db"))
    db.init()
    js = JobService(cfg, hw, db, Predictor(cfg, hw))
    ids = []
    for app, n, cores in (("matmul_omp", 256, 1), ("matmul_seq", 384, 1), ("matmul_omp", 512, 1)):
        wl, _ = validate_workload({"application": app, "input_size": n, "cpu_cores": cores, "memory_gb": 0.25}, cfg, hw)
        ids.append(js.submit(wl)["job_id"])
    for _ in range(60):
        states = [js.refresh(i)["state"] for i in ids]
        if all(s in ("COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED") for s in states):
            break
        time.sleep(2)
    print("jobs", ids, "mode", mode)
    app = create_app(cfg, hw=hw, sync_local=True)
    client = app.test_client()
    css = (ROOT / "static/css/style.css").read_text()
    pages = dict(PAGES)
    pages["13_job_detail"] = f"/jobs/{ids[-1]}"
    with client.session_transaction() as sess:
        sess["csrf"] = "tok"
    pages["02b_advisor_result"] = ("POST", "/advisor", {"application": "matmul_omp", "input_size": "1024", "cpu_cores": "1", "memory_gb": "0.25",
                                                      "goal": "balanced", "auto_impl": "1", "csrf_token": "tok"})
    for name, spec in pages.items():
        if isinstance(spec, tuple):
            r = client.post(spec[1], data=spec[2])
            url = spec[1]
        else:
            url = spec
            r = client.get(url)
        if r.status_code != 200:
            print("skip", name, url, r.status_code)
            continue
        html = r.get_data(as_text=True)
        html = prepare_for_print(html, css)
        pdf = tmp / f"{name}.pdf"
        weasyprint.HTML(string=html, base_url=str(ROOT)).write_pdf(str(pdf))
        subprocess.run(["pdftoppm", "-png", "-r", "72", "-f", "1", "-l", "1", "-singlefile", str(pdf), str(out / name)], check=True)
        try:
            from PIL import Image, ImageChops
            im = Image.open(out / f"{name}.png").convert("RGB")
            bg = Image.new("RGB", im.size, im.getpixel((im.width - 2, im.height - 2)))
            box = ImageChops.difference(im, bg).getbbox()
            if box:
                im.crop((0, 0, im.width, min(im.height, box[3] + 24))).save(out / f"{name}.png", optimize=True)
        except ImportError:
            pass
        print("ok", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
