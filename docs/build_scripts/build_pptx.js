const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");
const FIG = "/home/claude/hpc-ai-advisor/reports/figures/", SHOT = "/home/claude/hpc-ai-advisor/screenshots/";
const THEME = { name: "HPC Advisor", headFontFace: "Cambria", bodyFontFace: "Calibri", colors: { dk1: "0B2545", lt1: "FFFFFF", dk2: "13315C", lt2: "EAF4F4", accent1: "13A89E", accent2: "F2A541", accent3: "1F6FEB", accent4: "D1495B", accent5: "6C7A89", accent6: "8FD3C8", hlink: "1F6FEB", folHlink: "6C7A89" } };
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "AI-Driven HPC Job Performance Prediction and Resource Recommendation"; pres.author = "Project team";
const C = pres.SchemeColor;
const NAVY = "0B2545", TEAL = "13A89E", AMBER = "F2A541", RED = "D1495B", BLUE = "1F6FEB", ICE = "EAF4F4", SLATE = "6C7A89";

pres.defineSlideMaster({ title: "TITLE_SLIDE", background: { color: C.text1 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.2, w: 7.2, h: 1.7, fontSize: 34, bold: true, color: C.background1, fontFace: THEME.headFontFace, valign: "top", align: "left" }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.0, w: 7.2, h: 0.9, fontSize: 18, color: C.accent6 }, text: "" } }] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 }, slideNumber: { x: 9.2, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.accent5 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.25, w: 9, h: 0.75, fontSize: 26, bold: true, color: C.text1, fontFace: THEME.headFontFace, valign: "middle", align: "left" }, text: "" } },
  { text: { text: "HPC AI Advisor  |  C-DAC HPC + AI", options: { x: 0.5, y: 5.2, w: 5, h: 0.3, fontSize: 10, color: C.accent5, isTextBox: true, margin: 0 } } }] });
pres.defineSlideMaster({ title: "DARK_CLOSE", background: { color: C.text1 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.9, w: 8.4, h: 2.2, fontSize: 32, bold: true, italic: true, color: C.background1, fontFace: THEME.headFontFace, align: "center", valign: "middle" }, text: "" } }] });

const notes = {};
function slide(master, section) { return pres.addSlide({ masterName: master, sectionTitle: section }); }
function circleNum(s, n, x, y, d = 0.42, fill = C.accent1) {
  s.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: "badge " + n });
  s.addText(String(n), { x, y, w: d, h: d, align: "center", valign: "middle", fontSize: 14, bold: true, color: C.background1, margin: 0, isTextBox: true });
}
function card(s, x, y, w, h, head, body, n, fill = C.background2) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.1, objectName: "card " + head });
  if (n) circleNum(s, n, x + 0.18, y + 0.18);
  s.addText(head, { x: x + (n ? 0.7 : 0.2), y: y + 0.12, w: w - (n ? 0.85 : 0.4), h: 0.55, fontSize: 15, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  s.addText(body, { x: x + 0.2, y: y + 0.75, w: w - 0.4, h: h - 0.9, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
}
function stat(s, x, y, w, big, label, color = C.accent1) {
  s.addText(big, { x, y, w, h: 0.9, fontSize: 40, bold: true, color, fontFace: THEME.headFontFace, align: "center", margin: 0, isTextBox: true });
  s.addText(label, { x, y: y + 0.9, w, h: 0.55, fontSize: 12, color: C.accent5, align: "center", valign: "top", margin: 0, isTextBox: true });
}
const bullets = (arr, o = {}) => arr.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < arr.length - 1, paraSpaceAfter: 6, ...o } }));

// 1 title
pres.addSection({ title: "Problem and design" });
let s = slide("TITLE_SLIDE", "Problem and design");
s.addText("AI-Driven HPC Job Performance Prediction & Resource Recommendation", { placeholder: "title" });
s.addText("Predict \u2192 Run \u2192 Measure \u2192 Compare \u2192 Improve", { placeholder: "body" });
s.addShape(pres.ShapeType.ellipse, { x: 7.4, y: -0.8, w: 4.2, h: 4.2, fill: { color: C.accent1, transparency: 70 }, line: { color: C.accent1, transparency: 100 }, objectName: "motif circle 1" });
s.addShape(pres.ShapeType.ellipse, { x: 8.4, y: 2.4, w: 2.6, h: 2.6, fill: { color: C.accent2, transparency: 75 }, line: { color: C.accent2, transparency: 100 }, objectName: "motif circle 2" });
s.addText("Akanksha Jadhao \u00b7 Harshal Wasekar \u00b7 Kaveri Jarhad \u00b7 Pratik Abhang \u00b7 Shubhangi Khavle", { x: 0.6, y: 4.35, w: 8.8, h: 0.35, fontSize: 13, color: C.background1, margin: 0, isTextBox: true });
s.addText("Project guide: Dr. Siddhivinayak Kulkarni  |  C-DAC HPC + AI Programme", { x: 0.6, y: 4.75, w: 8.8, h: 0.3, fontSize: 11, color: C.accent6, margin: 0, isTextBox: true });
s.addNotes("Introduce the project: an AI-assisted advisor for HPC job requests. It predicts runtime and failure risk, recommends cores, memory and wall time, submits through SLURM and compares the prediction with the real run. All results were measured on one Ubuntu 24.04 machine with a single virtual CPU; I will say clearly what that does and does not allow us to claim.");

// 2 problem
s = slide("CONTENT", "Problem and design");
s.addText("Users must guess resources before the job runs", { placeholder: "title" });
card(s, 0.5, 1.2, 2.9, 2.35, "Over-request", "Ask for 32 cores, 128 GB, 4 hours \u201cto be safe\u201d \u2192 long queue wait, idle resources, other users delayed.", 1);
card(s, 3.55, 1.2, 2.9, 2.35, "Memory too low", "MPI keeps a copy of B on every rank: (p+4)\u00b7n\u00b2 doubles. A 2 GB request for n = 8000 dies with OUT_OF_MEMORY.", 2);
card(s, 6.6, 1.2, 2.9, 2.35, "Time too short", "Wall limit below the real runtime \u2192 TIMEOUT. The same compute is paid for twice.", 3);
s.addShape(pres.ShapeType.roundRect, { x: 0.5, y: 3.8, w: 9, h: 1.05, fill: { color: C.text1 }, line: { color: C.text1 }, rectRadius: 0.1, objectName: "problem statement" });
s.addText("No simple tool says in advance: \u201cfor this size, 8 cores and 16 GB are a good request, expect ~35 s, risk low\u201d \u2014 and then checks itself against the real run.", { x: 0.75, y: 3.85, w: 8.5, h: 0.95, fontSize: 15, color: C.background1, valign: "middle", margin: 0, isTextBox: true });
s.addNotes("Explain the three typical wrong requests. The scheduler trusts the request and cannot correct it. Research shows user estimates are unreliable and history-based prediction is better. Our tool predicts before submission and validates after.");

// 3 loop
s = slide("CONTENT", "Problem and design");
s.addText("A closed loop, not just another ML application", { placeholder: "title" });
const steps = ["Predict", "Recommend", "Submit\n(sbatch)", "Run", "Measure", "Compare", "Improve"];
steps.forEach((t, i) => {
  const x = 0.5 + i * 1.3;
  s.addShape(pres.ShapeType.roundRect, { x, y: 1.5, w: 1.15, h: 1.0, fill: { color: i < 2 || i === 6 ? C.accent1 : C.accent3 }, line: { color: C.background1 }, rectRadius: 0.1, objectName: "step " + t });
  s.addText(t, { x, y: 1.5, w: 1.15, h: 1.0, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  if (i < 6) s.addText("\u25B6", { x: x + 1.13, y: 1.85, w: 0.2, h: 0.3, fontSize: 10, color: C.accent5, margin: 0, align: "center", isTextBox: true });
});
s.addShape(pres.ShapeType.line, { x: 1.0, y: 2.85, w: 7.4, h: 0, line: { color: C.accent2, width: 2, dashType: "dash" }, objectName: "feedback line" });
s.addText("feedback: actual runtime and resource usage become new training data (gated retraining)", { x: 0.5, y: 2.9, w: 9, h: 0.3, fontSize: 12, italic: true, color: C.accent5, align: "center", margin: 0, isTextBox: true });
s.addText(bullets(["Data comes from **real runs** of OpenMP / MPI programs \u2014 never invented; measured, synthetic and mock data are labelled and kept apart.", "ML output **controls** the next HPC run: runtime, risk, cores, memory, wall time, ready SLURM script.", "Every prediction is stored (immutable) and compared with the actual result."].map((t) => t.replace(/\*\*/g, ""))), { x: 0.7, y: 3.4, w: 8.6, h: 1.6, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Walk the loop left to right. Stress that the strongest part is the feedback: every job produces a prediction error and, if valid, a new training row. Retraining is gated so a worse model cannot replace a better one.");

// 4 architecture
s = slide("CONTENT", "Problem and design");
s.addText("Architecture: six layers, one data loop", { placeholder: "title" });
s.addImage({ path: FIG + "diagram_architecture.png", x: 0.4, y: 1.1, w: 6.4, h: 6.4 * 840 / 1456, altText: "System architecture diagram" });
s.addText(bullets(["Flask API validates input (allow-lists, CSRF)", "Two scikit-learn models + heuristic fallback", "Constraint-based recommender with explanations", "SLURM layer: script, sbatch, squeue, scontrol/sacct, scancel", "SQLite history; predictions are immutable", "Modes: slurm (real) \u00b7 local \u00b7 mock (tests only)"]), { x: 7.0, y: 1.2, w: 2.6, h: 3.6, fontSize: 12.5, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Each block has one job. The three execution modes are never mixed: slurm means real sbatch, local means a direct run on this machine, mock is a simulated scheduler used only by automated tests and is never added to training data.");

// 5 benchmarks
pres.addSection({ title: "Implementation and results" });
s = slide("CONTENT", "Implementation and results");
s.addText("One workload, three verified implementations", { placeholder: "title" });
card(s, 0.5, 1.2, 2.9, 2.5, "Sequential (baseline)", "C, i\u2013k\u2013j loop, O3. Deterministic matrices, 24 sampled entries re-computed from the definition. Memory 3\u00b78n\u00b2 bytes.", 1);
card(s, 3.55, 1.2, 2.9, 2.5, "OpenMP", "Row-parallel loop, static schedule, first-touch init, OMP_PROC_BIND=close. No data race: each thread owns its rows.", 2);
card(s, 6.6, 1.2, 2.9, 2.5, "MPI", "Scatterv rows of A, Bcast B, Gatherv C; time = max over ranks. Any n works. Memory (p+4)\u00b78n\u00b2 bytes.", 3);
s.addText([{ text: "Result: ", options: { bold: true } }, { text: "checksums of sequential, OpenMP and MPI are identical (also when n is not divisible by the ranks). Invalid input exits with code 2; allocation failure is reported as OUT_OF_MEMORY.", options: {} }], { x: 0.5, y: 3.95, w: 9, h: 0.9, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Mention the optional CUDA source exists but was never compiled or run because no GPU was available; we do not claim any GPU result.");

// 6 dataset
s = slide("CONTENT", "Implementation and results");
s.addText("Dataset: 318 measured runs, failures included", { placeholder: "title" });
stat(s, 0.5, 1.15, 2.1, "318", "measured runs\n(442 incl. warm-ups)");
stat(s, 2.7, 1.15, 2.1, "241", "SUCCESS", C.accent3);
stat(s, 4.9, 1.15, 2.1, "41", "TIMEOUT", C.accent2);
stat(s, 7.1, 1.15, 2.4, "36", "OUT_OF_MEMORY", C.accent4);
s.addTable([[{ text: "Sweep", options: { bold: true, color: C.background1, fill: { color: C.text1 } } }, { text: "What varies", options: { bold: true, color: C.background1, fill: { color: C.text1 } } }, { text: "Rows", options: { bold: true, color: C.background1, fill: { color: C.text1 } } }],
  ["Runtime", "10 sizes (128\u20132048) \u00d7 seq/OpenMP/MPI \u00d7 1/2/4 workers \u00d7 3 reps", "210"], ["Memory risk", "limit = 0.5\u00d7, 0.9\u00d7, 1.5\u00d7 of estimated need (prlimit emulation)", "54"], ["Time risk", "wall limit = 0.4\u00d7, 0.8\u00d7, 1.5\u00d7 of measured median", "54"]],
  { x: 0.5, y: 3.0, w: 9, colW: [1.6, 6.4, 1.0], fontSize: 12, color: C.text1, border: { type: "solid", pt: 0.5, color: "B7C0CC" }, rowH: 0.36 });
s.addText("Plus 30 runs through real sbatch --wait (18 measured + 12 warm-up, each with its own job id). 174 rows are oversubscribed (1 physical core) and flagged.", { x: 0.5, y: 4.55, w: 9, h: 0.5, fontSize: 12, italic: true, color: C.accent5, margin: 0, isTextBox: true });
s.addNotes("The dataset is generated by the project itself. Failures are produced by real memory-limited and time-limited runs, not invented. Honest caveat: they are deliberate sweeps, so they are near-deterministic functions of the memory ratio and the time budget.");

// 7 runtime model
s = slide("CONTENT", "Implementation and results");
s.addText("Runtime model: log-linear regression wins", { placeholder: "title" });
s.addChart(pres.charts.BAR, [{ name: "Grouped CV", labels: ["Formula n\u00b3/p", "Linear (log)", "Random Forest"], values: [56.6, 12.8, 43.1] }, { name: "Fixed validation", labels: ["Formula n\u00b3/p", "Linear (log)", "Random Forest"], values: [62.3, 20.9, 84.1] }, { name: "Unseen sizes", labels: ["Formula n\u00b3/p", "Linear (log)", "Random Forest"], values: [45.1, 14.7, 79.8] }],
  { x: 0.4, y: 1.05, w: 5.6, h: 3.9, barDir: "col", chartColors: [TEAL, AMBER, BLUE], showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt", showTitle: true, title: "MAPE % (lower is better)", titleFontSize: 12, titleFontFace: "+mn-lt", showValue: true, dataLabelFontSize: 9, dataLabelFontFace: "+mn-lt", dataLabelPosition: "outEnd", catAxisLabelFontSize: 10, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontSize: 9, valAxisLabelFontFace: "+mn-lt", valGridLine: { color: "D9DEE5", size: 0.5 }, catGridLine: { style: "none" }, valAxisMaxVal: 100 });
s.addText(bullets(["Dummy baseline: MAPE 1629 % (off scale)", "Selected: MAE 0.17 s, R\u00b2 0.92 (CV)", "CV 12.8 % and unseen-size 14.7 % meet the 15 % target", "**Fixed-validation 20.9 % does not** \u2014 validation groups hold millisecond runs (MAE only 3 ms)", "Random Forest cannot extrapolate (79.8 %)"].map((t) => t.replace(/\*\*/g, ""))), { x: 6.2, y: 1.2, w: 3.4, h: 3.7, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Target is log runtime because time grows as n cubed. Grouped CV keeps repeated runs of a size together; the fixed validation groups are never used for fitting. We report the miss honestly: the 15 percent target is met in CV and in the unseen-size test but not on the fixed validation set, whose rows are mostly a few milliseconds long.");

// 8 risk model
s = slide("CONTENT", "Implementation and results");
s.addText("Risk model: predicts real job failures (not invented)", { placeholder: "title" });
stat(s, 0.5, 1.15, 1.9, "0.93", "recall of failure class");
stat(s, 2.5, 1.15, 1.9, "0.96", "precision", C.accent3);
stat(s, 4.5, 1.15, 1.9, "0.95", "F1 (grouped CV)", C.accent2);
s.addTable([[{ text: "", options: { fill: { color: C.background1 } } }, { text: "pred OK", options: { bold: true, fill: { color: C.background2 } } }, { text: "pred FAIL", options: { bold: true, fill: { color: C.background2 } } }], [{ text: "actual OK", options: { bold: true, fill: { color: C.background2 } } }, "173", "2"], [{ text: "actual FAIL", options: { bold: true, fill: { color: C.background2 } } }, "4", "52"]],
  { x: 6.7, y: 1.2, w: 2.8, colW: [1.0, 0.9, 0.9], fontSize: 12, align: "center", color: C.text1, border: { type: "solid", pt: 0.5, color: "B7C0CC" }, rowH: 0.4 });
s.addText("Target: job_failed = OOM, TIMEOUT or FAILED. Random Forest (balanced) beats logistic regression (F1 0.89) and the dummy.", { x: 6.7, y: 2.55, w: 2.8, h: 0.9, fontSize: 11, color: C.accent5, margin: 0, valign: "top", isTextBox: true });
s.addShape(pres.ShapeType.roundRect, { x: 0.5, y: 3.15, w: 5.9, h: 1.75, fill: { color: "FFF3DC" }, line: { color: C.accent2 }, rectRadius: 0.08, objectName: "caveat box" });
s.addText([{ text: "Honest caveats", options: { bold: true, breakLine: true } }, { text: "Failures come from deliberate sweeps, so they are near-deterministic \u2014 scores show the pipeline works, not that organic failures are this predictable.", options: { bullet: true, breakLine: true } }, { text: "Scores are not calibrated probabilities. Fewer than 15 failures \u2192 no model; labelled heuristic rules.", options: { bullet: true } }], { x: 0.7, y: 3.2, w: 5.5, h: 1.65, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addText("Fixed validation (87 rows): precision 0.91, recall 0.95, F1 0.93", { x: 6.7, y: 3.6, w: 2.8, h: 0.8, fontSize: 11, italic: true, color: C.accent5, margin: 0, isTextBox: true });
s.addNotes("Primary target is the real job outcome. Secondary labels (memory pressure, poor efficiency) exist but had zero rows here. If there were too few failures the classifier would refuse to train and the UI would show a clearly labelled heuristic.");

// 9 recommendation
s = slide("CONTENT", "Implementation and results");
s.addText("Recommendation: constrained search with reasons", { placeholder: "title" });
s.addText(bullets(["Hard constraints: cores \u2264 allocatable, memory \u2264 budget, no GPU unless available, no oversubscription, risk \u2264 0.30, deadline", "Memory = smallest tier \u2265 1.5\u00d7 estimated need", "Wall time = max(1.5\u00d7 prediction, upper estimate) + 30 s, rounded up to a minute", "Goals: balanced (efficiency \u2265 70 %), fastest, cheapest", "If nothing is valid: say so and why"]), { x: 0.5, y: 1.15, w: 4.3, h: 3.7, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
const hd = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 } } });
s.addTable([[hd("Candidate (n=1024)"), hd("t (s)"), hd("Decision")], ["sequential, 1 core", "0.473", "selected"], ["OpenMP, 1 core", "0.480", "valid"], ["MPI, 1 core", "0.537", "valid"], ["OpenMP, 2 cores", "0.497", "excluded: 2 workers > 1 core"], ["OpenMP, 8 cores", "0.625", "excluded: 8 workers > 1 core"]],
  { x: 5.0, y: 1.2, w: 4.5, colW: [1.7, 0.7, 2.1], fontSize: 11, color: C.text1, border: { type: "solid", pt: 0.5, color: "B7C0CC" }, rowH: 0.38 });
s.addText("Real output on the 1-core build machine: the advisor correctly refuses oversubscribed configurations. On an 8-core node the same code compares 1\u201364 workers.", { x: 5.0, y: 3.65, w: 4.5, h: 1.0, fontSize: 11, italic: true, color: C.accent5, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Explain that the engine returns reasons, not just numbers: each candidate shows why it was excluded. The comparison with request-the-maximum shows requested core-seconds.");

// 10 SLURM
s = slide("CONTENT", "Implementation and results");
s.addText("SLURM integration verified with real jobs", { placeholder: "title" });
s.addShape(pres.ShapeType.roundRect, { x: 0.5, y: 1.15, w: 4.9, h: 3.7, fill: { color: "0F1720" }, line: { color: "0F1720" }, rectRadius: 0.08, objectName: "script panel" });
s.addText("#!/bin/bash\n#SBATCH --job-name=hpcadv_matmul_omp\n#SBATCH --ntasks=1\n#SBATCH --cpus-per-task=1\n#SBATCH --mem=512M\n#SBATCH --time=00:01:00\n#SBATCH --output=jobs/%x_%j.out\nexport OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK\nexport OMP_PROC_BIND=close\nexport OMP_PLACES=cores\n$TIMECMD build/bin/matmul_omp 1024 42", { x: 0.65, y: 1.25, w: 4.6, h: 3.5, fontFace: "Courier New", fontSize: 11, color: "D6E2F0", margin: 0, valign: "top", isTextBox: true });
stat(s, 5.7, 1.1, 1.8, "0.480 s", "predicted", C.accent1);
stat(s, 7.7, 1.1, 1.8, "0.518 s", "actual (job 39)", C.accent3);
s.addText("Error 7.3 %", { x: 5.7, y: 2.6, w: 3.8, h: 0.5, fontSize: 22, bold: true, color: C.accent2, align: "center", margin: 0, isTextBox: true });
s.addText(bullets(["sbatch --parsable \u2192 squeue \u2192 scontrol/sacct \u2192 scancel", "No shell, allow-listed commands, numeric job ids", "sacct needs slurmdbd (documented); fallback = scontrol + program output + /usr/bin/time", "144 tests incl. real sbatch run and cancel"]), { x: 5.7, y: 3.2, w: 3.8, h: 1.7, fontSize: 11.5, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Real single-node SLURM 23.11.4 was installed and configured by our script. The job shown was submitted by the web API through sbatch, polled until COMPLETED, and the prediction error was computed from the stored prediction.");

// 11 dashboard
s = slide("CONTENT", "Implementation and results");
s.addText("Flask dashboard and REST API", { placeholder: "title" });
s.addImage({ path: "/home/claude/build_docs/adv_top.png", x: 0.5, y: 1.1, w: 4.6, h: 4.6 * 1250 / 1120, sizing: { type: "crop", x: 0, y: 0, w: 4.6, h: 3.9 }, altText: "Advisor page screenshot" });
s.addText(bullets(["10 pages: advisor, jobs, history, actual vs predicted, models, performance, status \u2026", "11 JSON endpoints: predict, recommend, submit, jobs, history, metrics, retrain", "Every prediction shows its source: trained model / baseline / fallback", "Risk shows trained or HEURISTIC", "CSRF, validation, CSP headers, localhost only"]), { x: 5.4, y: 1.2, w: 4.1, h: 3.7, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Show the Advisor page: prediction with source badge, risk with its source, the candidate table with excluded candidates in red, the explanation and the generated script. Then the job page and the actual versus predicted page.");

// 12 feedback
s = slide("CONTENT", "Implementation and results");
s.addText("Feedback loop with a promotion gate", { placeholder: "title" });
card(s, 0.5, 1.2, 2.9, 2.4, "Measure & compare", "Actual runtime from the program, peak memory from /usr/bin/time or sacct; error % = |actual \u2212 predicted| / actual.", 1);
card(s, 3.55, 1.2, 2.9, 2.4, "Extend the dataset", "Valid local/SLURM runs are appended to feedback_runs.csv. Mock jobs never enter the data.", 2);
card(s, 6.6, 1.2, 2.9, 2.4, "Gated retraining", "\u2265 20 new rows; candidate must not be worse than the active model on the same fixed validation groups.", 3);
s.addText("Old model files and all earlier predictions are always kept; a failed or worse candidate is registered as rejected/failed and the active model stays.", { x: 0.5, y: 3.9, w: 9, h: 0.9, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Tests cover: skipped without enough data, failure keeps the previous model, worse candidate rejected, better candidate promoted, and old predictions unchanged.");

// 13 scaling
s = slide("CONTENT", "Implementation and results");
s.addText("Scaling: measured honestly on one core", { placeholder: "title" });
s.addImage({ path: FIG + "speedup.png", x: 0.4, y: 1.1, w: 6.1, h: 6.1 * 520 / 1300, altText: "Speedup plot" });
s.addShape(pres.ShapeType.roundRect, { x: 6.7, y: 1.1, w: 2.9, h: 3.0, fill: { color: "FFF3DC" }, line: { color: C.accent2 }, rectRadius: 0.08, objectName: "scaling note" });
s.addText([{ text: "1 physical core", options: { bold: true, breakLine: true } }, { text: "2 or 4 workers are oversubscribed: speedup \u2248 1 or lower, Karp\u2013Flatt e \u2265 1 \u2014 expected, not an algorithm result.", options: { breakLine: true } }, { text: "MPI is slower than OpenMP (scatter/bcast/gather).", options: {} }], { x: 6.85, y: 1.2, w: 2.6, h: 2.8, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addText("For true 1/2/4/8 scaling run make dataset-full on \u2265 8 physical cores.", { x: 0.5, y: 3.7, w: 6.0, h: 0.5, fontSize: 13, italic: true, color: C.text1, margin: 0, isTextBox: true });
s.addText("Runtime still follows n\u00b3 (log-log slope \u2248 3).", { x: 0.5, y: 4.2, w: 6.0, h: 0.4, fontSize: 13, color: C.text1, margin: 0, isTextBox: true });
s.addNotes("Do not claim parallel speedup from this machine. Efficiency falls as 1/p on one core, exactly as theory predicts when no extra capacity exists. The ringed markers are oversubscribed runs.");

// ---- release 1.2 slides
pres.addSection({ title: "Merged release 1.2" });
s = slide("CONTENT", "Merged release 1.2");
s.addText("Release 1.2: what the merged system adds", { placeholder: "title" });
card(s, 0.5, 1.2, 2.9, 1.9, "Any application", "Describe your own program (JSON); real profiling runs, measured accuracy, predictions with intervals.", 1);
card(s, 3.55, 1.2, 2.9, 1.9, "Green computing", "Energy and carbon per job; a goal that picks the lowest-footprint valid configuration.", 2);
card(s, 6.6, 1.2, 2.9, 1.9, "Live cluster view", "SLURM ON/OFF and nodes connected on every page; node used by each job.", 3);
card(s, 0.5, 3.3, 2.9, 1.9, "Job diagnosis", "Why is my job stuck? Plain-language reasons and the action to take.", 4);
card(s, 3.55, 3.3, 2.9, 1.9, "Terminal tools", "hpcadv status, doctor, versions, wizard, watch.", 5);
card(s, 6.6, 3.3, 2.9, 1.9, "Same versions", "Identical compiler, MPI, SLURM and Python libraries on all nodes - synced and verified.", 6);
s.addNotes("Release 1.2 merges the cluster, any-application and green-computing line with the modern interface line. Sections 66 to 74 of the report describe it.");

s = slide("CONTENT", "Merged release 1.2");
s.addText("Master and worker nodes - live connection status", { placeholder: "title" });
s.addImage({ path: SHOT + "03_cluster.png", x: 0.4, y: 1.05, w: 5.3, h: 5.3 * 1171 / 1230, altText: "Cluster nodes page" });
s.addText(bullets(["masternode: slurmctld, dashboard, project, database, models", "worknode1-3: slurmd, munge, NFS mount, Open MPI - nothing to do by hand", "Connected = SLURM state usable AND slurmd port reachable", "Connectivity test runs one task on every node (srun)"]), { x: 5.9, y: 1.2, w: 3.7, h: 3.6, fontSize: 13, color: C.text1, valign: "top", margin: 0, isTextBox: true });
s.addNotes("Show the Cluster nodes page. Verified on one machine that emulates a controller and three workers; the physical machines are verified with hpcadv doctor --cluster.");

s = slide("CONTENT", "Merged release 1.2");
s.addText("Predict first, run, then see the actual", { placeholder: "title" });
s.addImage({ path: SHOT + "13_job_detail.png", x: 0.4, y: 1.05, w: 4.6, h: 4.6 * 1449 / 1230, sizing: { type: "crop", x: 0, y: 0, w: 4.6, h: 4.3 }, altText: "Job page" });
s.addText(bullets(["Advisor: predicted runtime, risk, recommendation, scaling chart", "One click: run the recommended job on SLURM", "Job page: node used, automatic diagnosis, predicted vs actual", "Downloads: CSV / JSON / ZIP, job script, output, report"]), { x: 5.2, y: 1.2, w: 4.4, h: 3.6, fontSize: 13, color: C.text1, valign: "top", margin: 0, isTextBox: true });
s.addNotes("Run the wizard in the terminal (hpcadv wizard) or the advisor in the browser: the prediction is stored before the run and compared with the measured runtime afterwards.");

s = slide("CONTENT", "Merged release 1.2");
s.addText("How to run, and on which node", { placeholder: "title" });
card(s, 0.5, 1.2, 4.4, 2.1, "On the masternode (once)", "./run_all.sh --subnet 192.168.1.0/24 --workers \"worknode1 worknode2 worknode3\" - installs, syncs versions, tests, checks, trains, starts the dashboard.", 1);
card(s, 5.1, 1.2, 4.4, 2.1, "On the masternode (daily)", "hpcadv status | hpcadv doctor --cluster | hpcadv wizard | make run; from your PC: ssh -L 5000:127.0.0.1:5000 user@masternode -> http://127.0.0.1:5000", 2);
card(s, 0.5, 3.5, 4.4, 1.7, "On worknode1-3", "Nothing during normal use. If red: sudo systemctl restart munge slurmd.", 3);
card(s, 5.1, 3.5, 4.4, 1.7, "Production / selling", "deploy/install.sh (systemd, TLS), backup script, docs 13-15, MIT licence.", 4);
s.addNotes("docs/13_HOW_TO_RUN.md has the complete step-by-step guide and troubleshooting.");

// 14 testing
pres.addSection({ title: "Validation and wrap-up" });
s = slide("CONTENT", "Validation and wrap-up");
s.addText("271 automated tests pass", { placeholder: "title" });
stat(s, 0.5, 1.1, 2.4, "271", "tests, all pass\n(SLURM tests skip without a controller; ~80 s on one vCPU)");
s.addText(bullets(["Benchmarks: identical checksums, OOM, TIMEOUT, bad input", "Security: injection strings, allow-lists, CSRF", "Database: immutability, FK, rollback", "Real SLURM: submit, poll, cancel, sbatch --test-only", "Full loop through the web app"]), { x: 0.5, y: 2.75, w: 3.7, h: 2.2, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
const ok = { text: "Met", options: { color: "1D7A46", bold: true } }, no = { text: "Not met", options: { color: RED, bold: true } };
s.addTable([[hd("Synopsis target"), hd("Obtained"), hd("")], ["\u2265 300 measured rows", "318", ok], ["Runtime MAPE \u2264 15 % (CV)", "12.8 %", ok], ["Runtime MAPE \u2264 15 % (fixed validation)", "20.9 %", no], ["Failure recall \u2265 0.90", "0.93", ok], ["Prediction < 1 s", "35 ms", ok], ["Repeat spread < 5 %", "median 8.1 %", no]],
  { x: 4.5, y: 1.15, w: 5.0, colW: [2.6, 1.5, 0.9], fontSize: 11.5, color: C.text1, border: { type: "solid", pt: 0.5, color: "B7C0CC" }, rowH: 0.4 });
s.addText("Misses are reported, not hidden (make acceptance).", { x: 4.5, y: 4.2, w: 5.0, h: 0.4, fontSize: 12, italic: true, color: C.accent5, margin: 0, isTextBox: true });
s.addNotes("The acceptance report lists every criterion with PASS or NOT MET. Two misses: fixed-validation MAPE and repeat spread, both explained by millisecond runs and a shared single-core virtual machine.");

// 15 limitations/future
s = slide("CONTENT", "Validation and wrap-up");
s.addText("Limitations and future scope", { placeholder: "title" });
card(s, 0.5, 1.2, 4.4, 3.5, "Limitations (stated openly)", "\u2022 One machine, one core, one application\n\u2022 No real scaling data (oversubscribed)\n\u2022 Risk labels from deliberate sweeps; memory limits emulated\n\u2022 sacct needs slurmdbd (fallback used)\n\u2022 CUDA source never run; OpenVINO not done\n\u2022 No queue-time prediction", null, C.background2);
card(s, 5.1, 1.2, 4.4, 3.5, "Future scope", "\u2022 Run the full matrix on \u2265 8 cores / a cluster and retrain\n\u2022 More applications and hardware features\n\u2022 Prediction intervals and calibrated risk\n\u2022 GPU path and energy prediction\n\u2022 Open OnDemand / job-submit plug-in\n\u2022 Containers, authentication", null, C.background2);
s.addNotes("Be upfront about limitations; examiners respect honesty. The path forward is concrete: the full benchmark matrix is already implemented.");

// 16 demo
s = slide("CONTENT", "Validation and wrap-up");
s.addText("Six-step live demo", { placeholder: "title" });
const demo = [["Enter", "workload form, validation errors"], ["Predict", "runtime, source badge, risk"], ["Recommend", "candidates, reasons, script"], ["Submit", "real sbatch (or local)"], ["Run", "squeue, job output"], ["Compare", "actual vs predicted, error %"]];
demo.forEach(([h, b], i) => {
  const x = 0.5 + (i % 3) * 3.05, y = 1.25 + Math.floor(i / 3) * 1.85;
  card(s, x, y, 2.9, 1.6, h, b, i + 1);
});
s.addText("\u201cThe model is useful only when we compare its prediction with the real HPC run.\u201d", { x: 0.5, y: 4.85, w: 9, h: 0.35, fontSize: 13, italic: true, color: C.text1, align: "center", margin: 0, isTextBox: true });
s.addNotes("Run the demo in this order. State which mode you use: slurm (real) or local. Keep a recorded run as a backup.");

// 17 close
s = slide("DARK_CLOSE", "Validation and wrap-up");
s.addText("\u201cThe model is useful only when we compare its prediction with the real HPC run.\u201d", { placeholder: "title" });
s.addText("Thank you \u2014 questions?", { x: 0.8, y: 3.4, w: 8.4, h: 0.5, fontSize: 20, color: C.accent6, align: "center", margin: 0, isTextBox: true });
s.addText("github.com/pratikabhang/CDAC-ACC-HPC-AI-PROJECT", { x: 0.8, y: 4.1, w: 8.4, h: 0.4, fontSize: 13, color: C.background1, align: "center", margin: 0, isTextBox: true });
s.addNotes("Close with the viva line. Invite questions on measurement methodology, leakage control, and why the speedup is flat on this machine.");

(async () => { await pres.writeFile({ fileName: "/home/claude/build_docs/out/HPC_AI_Advisor_Presentation.pptx" }); await applyTheme("/home/claude/build_docs/out/HPC_AI_Advisor_Presentation.pptx", THEME); console.log("pptx ok"); })();
