import json, re, subprocess, sys
pdf = sys.argv[1]; titles = json.load(open("titles.json"))
n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
texts = [subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", pdf, "-"], capture_output=True, text=True).stdout for i in range(1, n + 1)]
pages, start = {}, 0
for t in titles:
    for i in range(start, n):
        if any(re.fullmatch(r"\s*" + re.escape(t) + r"\s*", ln) for ln in texts[i].splitlines()):
            pages[t] = i + 1; start = i; break
missing = [t for t in titles if t not in pages]
json.dump(pages, open("pages.json", "w"), indent=1); print("found", len(pages), "missing", missing)
