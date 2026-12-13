const fs = require("fs");
const L = require("./lib");
const { D, p, tbl, gap, pb, tocLine, styles, numbering, FONT } = L;
const { Document, Packer, Paragraph, TextRun, Header, Footer, PageNumber, AlignmentType, BorderStyle } = D;
const F = JSON.parse(fs.readFileSync("/home/claude/build_docs/facts.json"));
const pages = fs.existsSync("/home/claude/build_docs/pages.json") ? JSON.parse(fs.readFileSync("/home/claude/build_docs/pages.json")) : {};
const titles = [];
const H1 = (t) => { titles.push(t); return L.h1(t); };
const body = [...require("./content1")(H1, F), ...require("./content2")(H1, F), ...require("./content3")(H1, F)];

const team = [["1", "Akanksha Jadhao", "260740150004", "akankshajadhao98@gmail.com", "Team Member"], ["2", "Harshal Wasekar", "260740150011", "harshalwasekar98849@gmail.com", "Team Member"],
  ["3", "Kaveri Jarhad", "260740150012", "kaverijarhad2004@gmail.com", "Team Member"], ["4", "Pratik Abhang", "260740150018", "pratiksunilabhang@gmail.com", "Team Member"],
  ["5", "Shubhangi Khavle", "260740150025", "shubhangikhavle13@gmail.com", "Team Member"]];
const center = (t, size, bold, color, after = 120) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after }, children: [new TextRun({ text: t, font: FONT, size, bold, color })] });
const cover = [
  center("C-DAC  |  HPC + AI PROGRAMME", 22, true, "2E5597", 300), center("ACADEMIC PROJECT REPORT", 26, true, "1F3864", 500),
  center("AI-Driven HPC Job Performance Prediction and Resource Recommendation System", 44, true, "1F3864", 240),
  center("Predict \u2192 Run \u2192 Measure \u2192 Compare \u2192 Improve", 26, false, "444444", 200),
  center("OpenMP \u00b7 MPI \u00b7 SLURM \u00b7 Machine Learning \u00b7 Flask \u00b7 SQL", 22, false, "444444", 500),
  center("Project Synopsis and Final Implementation Report  -  Release 1.2 (merged system)", 24, true, "000000", 400),
  tbl(["Sr", "Member name", "PRN No.", "E-mail address", "Role"], team, [500, 2000, 1500, 3526, 1500], { size: 17 }), gap(240),
  tbl(["Item", "Details"], [["Project guide", "Dr. Siddhivinayak Kulkarni"], ["Training centre", "C-DAC (centre name to be added)"], ["Batch", "to be added"], ["Date of submission", "October 2026"],
    ["Source code repository", "https://github.com/pratikabhang/CDAC-ACC-HPC-AI-PROJECT"], ["Environment of all results", "Ubuntu 24.04.4 LTS, 1 vCPU Intel Xeon (virtual), GCC 13.3, Open MPI 4.1.6, SLURM 23.11.4, Python 3.12"]], [2600, 6426], { size: 18 }),
  pb()];
const toc = [center("Table of Contents", 32, true, "1F3864", 200), ...titles.map((t) => tocLine(t, pages[t] ?? "00")), pb()];

const doc = new Document({
  creator: "Project team", title: "AI-Driven HPC Job Performance Prediction and Resource Recommendation System", styles, numbering,
  sections: [{
    properties: { titlePage: true, page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1200, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "B7C0CC", space: 2 } }, children: [new TextRun({ text: "AI-Driven HPC Job Performance Prediction and Resource Recommendation System", font: FONT, size: 16, color: "555555" })] })] }), first: new Header({ children: [new Paragraph({ children: [] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Page ", font: FONT, size: 16, color: "555555" }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "555555" })] })] }), first: new Footer({ children: [new Paragraph({ children: [] })] }) },
    children: [...cover, ...toc, ...body],
  }],
});
Packer.toBuffer(doc).then((b) => { fs.mkdirSync("/home/claude/build_docs/out", { recursive: true }); fs.writeFileSync("/home/claude/build_docs/out/HPC_AI_Advisor_Final_Report.docx", b); fs.writeFileSync("/home/claude/build_docs/titles.json", JSON.stringify(titles)); console.log("docx written", b.length, "bytes;", titles.length, "headings"); });
