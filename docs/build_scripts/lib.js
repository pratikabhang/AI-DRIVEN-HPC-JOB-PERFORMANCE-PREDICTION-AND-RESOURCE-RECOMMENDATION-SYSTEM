const fs = require("fs");
const D = require("docx");
const { Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle, AlignmentType, HeadingLevel,
  ImageRun, PositionalTab, PositionalTabAlignment, PositionalTabRelativeTo, PositionalTabLeader } = D;
const W = 9026; // A4 content width (DXA) with 1" margins
const FONT = "Arial";

function runs(text, base = {}) {
  const out = [];
  String(text).split("**").forEach((seg, i) => {
    seg.split("`").forEach((t, j) => {
      if (t === "") return;
      const mono = j % 2 === 1;
      out.push(new TextRun({ text: t, bold: i % 2 === 1 || base.bold, font: mono ? "Courier New" : FONT, size: mono ? (base.size || 21) - 2 : (base.size || 21), color: base.color, italics: base.italics }));
    });
  });
  return out;
}
const p = (text, o = {}) => new Paragraph({ children: runs(text, o), spacing: { after: o.after ?? 120, line: 276 }, alignment: o.align || AlignmentType.LEFT, keepNext: o.keepNext, indent: o.indent });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })], pageBreakBefore: false, keepNext: true });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })], keepNext: true });
const h3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })], keepNext: true });
const bl = (items) => items.map((t) => new Paragraph({ numbering: { reference: "bul", level: 0 }, children: runs(t), spacing: { after: 60, line: 264 } }));
let nlCount = 0;
const nl = (items) => { const inst = nlCount++; return items.map((t) => new Paragraph({ numbering: { reference: "num", level: 0, instance: inst }, children: runs(t), spacing: { after: 60, line: 264 } })); };
const border = { style: BorderStyle.SINGLE, size: 4, color: "B7C0CC" };
const borders = { top: border, bottom: border, left: border, right: border };
function tbl(headers, rows, widths, o = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const fs = o.size || 17;
  const cell = (t, w, head, shade) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: head ? { fill: "1F3864", type: ShadingType.CLEAR, color: "auto" } : shade ? { fill: shade, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: String(t).split("\n").map((line) => new Paragraph({ children: runs(line, { size: fs, bold: head, color: head ? "FFFFFF" : undefined }), spacing: { after: 0, line: 240 } })),
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => cell(h, widths[i], true)) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], false, ri % 2 ? "F2F5F9" : undefined)) }))],
  });
}
const gap = (n = 120) => new Paragraph({ children: [], spacing: { after: n } });
function img(path, widthPx, caption) {
  const b = fs.readFileSync(path);
  const w = b.readUInt32BE(16), h = b.readUInt32BE(20);
  const wp = Math.min(widthPx, 600), hp = Math.round(wp * h / w);
  const out = [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 40 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: b, transformation: { width: wp, height: hp }, altText: { title: caption || "figure", description: caption || "figure", name: "fig" } })] })];
  if (caption) out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 }, children: [new TextRun({ text: caption, italics: true, size: 18, font: FONT, color: "444444" })] }));
  return out;
}
function code(text) {
  const lines = [];
  text.split("\n").forEach((l) => { if (l.length <= 92) lines.push(l); else for (let i = 0; i < l.length; i += 92) lines.push((i ? "    " : "") + l.slice(i, i + (i ? 88 : 92))); });
  return lines.join("\n").split("\n").map((line, i, a) => new Paragraph({
    shading: { fill: "EEF1F5", type: ShadingType.CLEAR, color: "auto" }, spacing: { after: i === a.length - 1 ? 140 : 0, line: 228 },
    children: [new TextRun({ text: line === "" ? " " : line, font: "Courier New", size: 16 })] }));
}
const callout = (text, fill = "E8F1FB") => new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [W], rows: [new TableRow({ children: [new TableCell({
  width: { size: W, type: WidthType.DXA }, borders, shading: { fill, type: ShadingType.CLEAR, color: "auto" }, margins: { top: 100, bottom: 100, left: 140, right: 140 },
  children: String(text).split("\n").map((l) => new Paragraph({ children: runs(l, { size: 19 }), spacing: { after: 40 } })) })] })] });
const pb = () => new Paragraph({ children: [new D.PageBreak()] });
function tocLine(title, page) {
  return new Paragraph({ spacing: { after: 30 }, tabStops: [{ type: D.TabStopType.RIGHT, position: 9000, leader: D.LeaderType.DOT }],
    children: [new TextRun({ text: title, font: FONT, size: 19 }), new TextRun({ children: [new D.Tab(), String(page ?? "")], font: FONT, size: 19 })] });
}
const styles = {
  default: { document: { run: { font: FONT, size: 21 } } },
  paragraphStyles: [
    { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 30, bold: true, font: FONT, color: "1F3864" }, paragraph: { spacing: { before: 320, after: 140 }, outlineLevel: 0 } },
    { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 25, bold: true, font: FONT, color: "2E5597" }, paragraph: { spacing: { before: 220, after: 100 }, outlineLevel: 1 } },
    { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 22, bold: true, font: FONT, color: "2E5597" }, paragraph: { spacing: { before: 160, after: 80 }, outlineLevel: 2 } },
  ],
};
const numbering = { config: [
  { reference: "bul", levels: [{ level: 0, format: D.LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
  { reference: "num", levels: [{ level: 0, format: D.LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
] };
module.exports = { D, W, FONT, p, h1, h2, h3, bl, nl, tbl, gap, img, code, callout, pb, tocLine, styles, numbering, runs };
