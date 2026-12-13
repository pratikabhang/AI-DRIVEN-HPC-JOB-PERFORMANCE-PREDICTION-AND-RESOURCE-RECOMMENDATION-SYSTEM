#!/usr/bin/env python3
"""Regenerate facts.json (measured numbers used by the document builders) from the project files.  Run from the project root with the venv active:
   PYTHONPATH=src python docs/build_scripts/make_facts.py /home/claude/build_docs/facts.json"""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

root = Path(".")
L = root / "legacy_1vcpu_results"
out_path = Path(sys.argv[1] if len(sys.argv) > 1 else "facts.json")
facts = {"overhead": json.load(open(L / "reports/overhead.json"))}
tests: dict[str, int] = {}
for ln in subprocess.run(["python", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"], capture_output=True, text=True).stdout.splitlines():
    m = re.match(r"tests/([A-Za-z0-9_]+\.py)::", ln)
    if m:
        tests[m.group(1)] = tests.get(m.group(1), 0) + 1
facts["tests"], facts["total_tests"] = tests, sum(tests.values())
raw = sorted((L / "data/raw").glob("runs_quick_*.csv"))[0]
rows = list(csv.DictReader(open(raw)))
facts["csv_head"] = [[r["run_id"], r["application"], r["input_size"], r["cpu_cores"], r["memory_gb"], r["time_limit_sec"], r["runtime_sec"], r["compute_sec"], r["max_rss_gb"], r["status"]] for r in rows[:8]]
perf = list(csv.DictReader(open(L / "reports/performance_table.csv")))
facts["perf"] = [[r["application"], r["input_size"], r["workers"], r["median"], f'{float(r["rel_spread_pct"]):.1f}',
                  f'{float(r["speedup_seq"]):.2f}' if r["speedup_seq"] else "-", f'{float(r["efficiency_seq"]):.2f}' if r["efficiency_seq"] else "-"]
                 for r in perf if r["input_size"] in ("1024", "2048") and r["workers"] in ("1", "2", "4")][:24]
facts["acceptance"] = (L / "reports/acceptance_report.md").read_text()


def lines(globs):
    return sum(len(f.read_text(errors="ignore").splitlines()) for g in globs for f in root.glob(g) if f.is_file() and ".venv" not in str(f))


facts["loc"] = {"C benchmarks (matmul)": lines(["benchmarks/*/*.c", "benchmarks/common/*.h"]), "Python source (src/hpcadvisor)": lines(["src/hpcadvisor/*.py", "src/hpcadvisor/*/*.py"]),
                "Python tests": lines(["tests/*.py"]), "HTML templates": lines(["templates/*.html"]), "CSS and JavaScript": lines(["static/css/*.css", "static/js/*.js"]),
                "SQL (schema and migrations)": lines(["database/migrations/*.sql"]), "Shell scripts": lines(["scripts/*.sh", "*.sh", "deploy/*.sh"]),
                "Documentation (Markdown)": lines(["docs/*.md", "README.md"])}
cli = subprocess.run(["python", "-m", "hpcadvisor.cli", "recommend", "--app", "matmul_omp", "--size", "1024", "--auto-impl"], capture_output=True, text=True)
facts["recommend_cli"] = cli.stdout or cli.stderr
out_path.write_text(json.dumps(facts, indent=1))
print("facts written:", out_path, "| tests:", facts["total_tests"])
