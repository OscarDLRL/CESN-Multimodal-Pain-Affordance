// CESN pain affordance: CESN-Vision (single cleaver) and CESN-MM (three objects, two modalities)
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");
const DIMS = require("./dims.json");
const { applyTheme } = require(process.env.SKILL_DIR + "/scripts/apply_theme.js");

const THEME = {
  name: "CESN Pain Affordance",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2A36", lt1: "FFFFFF", dk2: "4A5868", lt2: "EEF2F5",
    accent1: "E4572E", // PAIN
    accent2: "2A9D8F", // SAFE
    accent3: "F2A541", // vision
    accent4: "5B6C8F", // proprioception
    accent5: "9AA5B1", // neutral / deployed
    accent6: "1D5C63", // fused / main result
    hlink: "2A9D8F", folHlink: "5B6C8F",
  },
};
const HX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.title = "Anticipating pain before contact with contextual echo state networks";
pres.author = "Oscar de la Rosa";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9, fontSize: 40, bold: true,
      color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.15, w: 11.7, h: 1.6, fontSize: 20,
      color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.6, w: 11.7, h: 1.2, fontSize: 40, bold: true,
      color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.4, fontSize: 20,
      color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: C.background2, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.6, w: 11.7, h: 1.0, fontSize: 36, bold: true,
      color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 1.9, w: 11.7, h: 4.8, fontSize: 20,
      color: C.background2, valign: "top", align: "left", margin: 0, paraSpaceAfter: 14 }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: C.background2, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 12.1, h: 0.9, fontSize: 30, bold: true,
      color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "CESN pain affordance  ·  O. de la Rosa  ·  The University of Osaka", options: {
      x: 0.6, y: 6.98, w: 8, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: 12.1, y: 6.98, w: 0.6, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});

// ---------------------------------------------------------------- helpers
const IMG = (n) => path.join(__dirname, "img", n);
function image(slide, name, x, y, w, maxH, align = "left") {
  const [pw, ph] = DIMS[name];
  let iw = w, ih = (w * ph) / pw;
  if (ih > maxH) { ih = maxH; iw = (maxH * pw) / ph; }
  const ix = align === "center" ? x + (w - iw) / 2 : x;
  slide.addImage({ path: IMG(name), x: ix, y, w: iw, h: ih, objectName: name, altText: name });
  return { x: ix, y, w: iw, h: ih };
}
function card(slide, x, y, w, h, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.12 });
}
function stat(slide, x, y, w, h, big, label, color) {
  card(slide, x, y, w, h);
  const tall = h >= 2, bigH = tall ? 0.9 : 0.62;
  const bigSize = (tall ? 44 : 34) - (big.length > 6 ? 8 : 0);
  slide.addText(big, { x: x + 0.25, y: y + 0.15, w: w - 0.5, h: bigH, fontSize: bigSize, bold: true, color, margin: 0,
    valign: "bottom", isTextBox: true });
  slide.addText(label, { x: x + 0.25, y: y + 0.25 + bigH, w: w - 0.5, h: h - bigH - 0.35, fontSize: tall ? 15 : 14,
    color: C.text1, margin: 0, valign: "top", isTextBox: true });
}
function bullets(slide, items, x, y, w, h, size = 16) {
  slide.addText(items.map((t, i) => {
    const runs = Array.isArray(t) ? t : [{ text: t }];
    return runs.map((r, j) => ({ text: r.text, options: { bold: !!r.bold, color: r.color || C.text1,
      bullet: j === 0 ? { indent: 18 } : undefined, breakLine: j === runs.length - 1 && i < items.length - 1,
      paraSpaceAfter: 8 } }));
  }).flat(), { x, y, w, h, fontSize: size, valign: "top", margin: 0, isTextBox: true });
}
function badge(slide, x, y, n, color) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color }, line: { color } });
  slide.addText(String(n), { x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center",
    valign: "middle", margin: 0, isTextBox: true });
}
function numbered(slide, items, x, y, w, rowH, color) {
  items.forEach(([head, body], i) => {
    const yy = y + i * rowH;
    badge(slide, x, yy, i + 1, color);
    slide.addText([{ text: head, options: { bold: true, breakLine: true, fontSize: 17 } },
                   { text: body, options: { fontSize: 15, color: C.text2 } }],
      { x: x + 0.7, y: yy - 0.05, w: w - 0.7, h: rowH - 0.1, valign: "top", margin: 0, color: C.text1, isTextBox: true });
  });
}
function box(slide, x, y, w, h, text, fill, color = C.background1, size = 15) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.1 });
  slide.addText(text, { x, y, w, h, fontSize: size, bold: true, color, align: "center", valign: "middle", margin: 4, isTextBox: true });
}
function arrow(slide, x1, y1, x2, y2, color = HX.dk2) {
  slide.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001,
    h: Math.abs(y2 - y1) || 0.001, flipH: x2 < x1, flipV: y2 < y1, line: { color, width: 2, endArrowType: "triangle" } });
}
function caption(slide, text, x, y, w) {
  slide.addText(text, { x, y, w, h: 0.35, fontSize: 11, italic: true, color: C.text2, margin: 0, isTextBox: true });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelColor: HX.dk2, valAxisLabelColor: HX.dk2,
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, legendFontSize: 12, legendColor: HX.dk1,
  valGridLine: { color: "DDE3E8", size: 0.75 }, catGridLine: { style: "none" } };
function archSlide(section, title, note, notes) {
  const sl = slideOf("CONTENT", section);
  sl.addText(title, { placeholder: "title" });
  sl.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.4, w: 12.13, h: 5.3, fill: { color: HX.lt2 },
    line: { color: HX.accent5, width: 1.5, dashType: "dash" }, rectRadius: 0.12, objectName: "architecture placeholder" });
  sl.addText([{ text: "Architecture drawing", options: { bold: true, fontSize: 20, breakLine: true } },
              { text: note, options: { fontSize: 14, color: C.text2 } }],
    { x: 0.6, y: 3.45, w: 12.13, h: 1.2, align: "center", valign: "middle", color: C.text1, margin: 0, isTextBox: true,
      objectName: "architecture placeholder text" });
  sl.addNotes(notes);
  return sl;
}
function sec(title) { pres.addSection({ title }); return title; }
function slideOf(master, section) { return pres.addSlide({ masterName: master, sectionTitle: section }); }

// ================================================================ 1. title
let S = sec("Opening");
let s = slideOf("TITLE_DARK", S);
s.addText("Anticipating Pain Before Contact", { placeholder: "title" });
s.addText([
  { text: "Context inversion with Contextual Echo State Networks", options: { breakLine: true } },
  { text: "CESN-Vision (one cleaver, vision)  →  CESN-MM (three objects, vision + proprioception, approach speed)", options: { breakLine: true, fontSize: 16 } },
  { text: "Oscar de la Rosa  ·  The University of Osaka  ·  November 2026", options: { fontSize: 16 } },
], { placeholder: "body" });
s.addNotes("Two studies, one idea: a robot learns the expected course of an interaction under each possible outcome and, while it moves, infers which outcome is unfolding. If it is a painful one, it stops before contact. The first study (CESN-Vision) uses one cleaver and vision; the second (CESN-MM) generalises to three objects, two modalities and approach speed.");

// ================================================================ background (user order: CESN, context, forward, inverse, timing)
S = sec("Background");
// B1. what a CESN is
s = slideOf("CONTENT", S);
s.addText("A CESN is an echo state network driven by a context", { placeholder: "title" });
box(s, 0.6, 1.6, 2.3, 1.0, "Context c\nfixed per episode", HX.accent4);
box(s, 3.5, 1.45, 2.6, 1.3, "Reservoir r_t\nrandom, never trained", HX.dk1, C.background1, 14);
box(s, 6.7, 1.6, 2.2, 1.0, "Readout\none ridge solve", HX.accent6, C.background1, 14);
box(s, 9.5, 1.6, 2.4, 1.0, "Prediction ŷ_t", HX.accent2);
arrow(s, 2.9, 2.1, 3.5, 2.1); arrow(s, 6.1, 2.1, 6.7, 2.1); arrow(s, 8.9, 2.1, 9.5, 2.1);
s.addShape(pres.shapes.LINE, { x: 10.7, y: 2.6, w: 0.001, h: 0.75, line: { color: HX.accent1, width: 2 } });
s.addShape(pres.shapes.LINE, { x: 4.8, y: 3.35, w: 5.9, h: 0.001, line: { color: HX.accent1, width: 2 } });
arrow(s, 4.8, 3.35, 4.8, 2.75, HX.accent1);
s.addText("feedback y_(t−1): the observation when there is one, otherwise its own prediction", { x: 5.0, y: 3.4, w: 6.9, h: 0.35,
  fontSize: 13, italic: true, color: C.accent1, margin: 0, isTextBox: true });
card(s, 0.6, 4.15, 5.7, 2.55);
s.addText([
  { text: "State update", options: { bold: true, breakLine: true, fontSize: 16 } },
  { text: "r_t = (1 − a) r_(t−1) + a tanh(W_in c + W r_(t−1) + W_fb y_(t−1) + b)", options: { fontFace: "Cambria", breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Readout", options: { bold: true, breakLine: true, fontSize: 16 } },
  { text: "ŷ_t = W_out [1, c_out, r_t]", options: { fontFace: "Cambria", breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Only W_out is learned; W, W_in, W_fb are random", options: { color: C.text2 } },
], { x: 0.85, y: 4.3, w: 5.3, h: 2.3, fontSize: 15, color: C.text1, valign: "top", margin: 0, isTextBox: true });
numbered(s, [
  ["Learn", "teacher forcing: true observation fed back every step, one ridge regression"],
  ["Predict", "the state only exists by running the recursion from r = 0 over every step seen so far"],
  ["Generate", "no observation (between frames, a missing sensor, the future): feed back its own prediction"],
], 6.6, 4.2, 6.13, 0.88, HX.accent6);
s.addNotes("An echo state network is a recurrent network whose recurrent and input weights are random and fixed; only a linear readout is trained, with one ridge regression. Contextual means a context vector c enters the reservoir at every step. The prediction is fed back, so when there is no observation the network keeps running on its own outputs: that is what makes it a generator.");

// B2. the context
s = slideOf("CONTENT", S);
s.addText("The context decides which behaviour the same network produces", { placeholder: "title" });
const ctx = [
  ["Hypothesis", "CESN-Vision: SAFE or PAIN grasp. CESN-MM: target object × approach speed. The only part that is inferred", HX.accent1],
  ["Scene", "z_s = E_s(I₀): the static latent of the first frame, what the table looks like before the motion", HX.accent4],
  ["Where", "goal (Vision) or object XY (MM), measured by perception on I₀", HX.accent6],
];
ctx.forEach(([h, b, col], i) => {
  const y = 1.45 + i * 1.25;
  card(s, 0.6, y, 5.6, 1.1);
  s.addShape(pres.shapes.OVAL, { x: 0.8, y: y + 0.3, w: 0.5, h: 0.5, fill: { color: col }, line: { color: col } });
  s.addText([{ text: h, options: { bold: true, breakLine: true, fontSize: 17 } }, { text: b, options: { fontSize: 13, color: C.text2 } }],
    { x: 1.5, y: y + 0.08, w: 4.55, h: 0.95, valign: "middle", margin: 0, color: C.text1, isTextBox: true });
});
s.addText("c enters every step through W_in c: a constant input that moves the reservoir to a different operating point, so each context unrolls its own sequence of states. The readout also sees the hypothesis and XY.",
  { x: 0.6, y: 5.3, w: 5.6, h: 1.4, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
image(s, "v_context_swap.png", 6.5, 1.55, 6.23, 2.4);
caption(s, "Held-out scene, step 150. Columns: real | CESN with the camera every 5 steps | free run after 23 observed steps under PAIN | the same under SAFE", 6.5, 3.6, 6.23);
card(s, 6.5, 4.4, 6.23, 2.3);
s.addText([
  { text: "Same scene, same 23 observed steps, only the hypothesis changes", options: { bold: true, breakLine: true, fontSize: 16 } },
  { text: "Under PAIN it generates the grasp across the blade the robot is making; under SAFE it generates the other grasp. Latent forecast error 0.24 vs 1.31.", options: { color: C.text2 } },
], { x: 6.75, y: 4.55, w: 5.75, h: 2.0, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
s.addNotes("The context has three parts. The hypothesis is the only one we infer. The scene latent and the object position come from the first image. Because the context is a constant input at every step, it shifts the reservoir dynamics: one trained network contains one behaviour per context. The figure shows it on a held-out scene: same observations, only the hypothesis changed, and the network generates two different grasps.");

// B3. forward
s = slideOf("CONTENT", S);
s.addText("Forward: given a context, the CESN generates the whole interaction", { placeholder: "title" });
const regimes = [
  ["Training (teacher forcing)", "true observation fed back at every step", (t) => true],
  ["Inference (camera at 4 Hz)", "camera frame every 5 steps, own prediction in between", (t) => t % 5 === 0],
  ["Forecast (free run)", "observe the first n steps, then only its own predictions", (t) => t < 8 && t % 5 === 0],
];
regimes.forEach(([h, b, obs], i) => {
  const y = 1.5 + i * 1.3;
  s.addText([{ text: h, options: { bold: true, breakLine: true, fontSize: 16 } }, { text: b, options: { fontSize: 13, color: C.text2 } }],
    { x: 0.6, y, w: 4.0, h: 1.0, valign: "middle", margin: 0, color: C.text1, isTextBox: true });
  for (let t = 0; t < 16; t++) {
    const col = obs(t) ? HX.accent3 : HX.accent5;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.8 + t * 0.48, y: y + 0.28, w: 0.4, h: 0.44, fill: { color: col }, line: { color: col }, rectRadius: 0.06 });
  }
});
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.8, y: 5.55, w: 0.4, h: 0.3, fill: { color: HX.accent3 }, line: { color: HX.accent3 }, rectRadius: 0.05 });
s.addText("observation fed back", { x: 5.3, y: 5.5, w: 2.4, h: 0.4, fontSize: 13, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.8, y: 5.55, w: 0.4, h: 0.3, fill: { color: HX.accent5 }, line: { color: HX.accent5 }, rectRadius: 0.05 });
s.addText("own prediction fed back", { x: 8.3, y: 5.5, w: 2.6, h: 0.4, fontSize: 13, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
s.addText("control steps (20 Hz) →", { x: 4.8, y: 6.0, w: 4, h: 0.35, fontSize: 12, italic: true, color: C.text2, margin: 0, isTextBox: true });
s.addNotes("Running forward means fixing a context and letting the network produce observations. The same recursion runs in three regimes that differ only in what is fed back: in training always the truth, at inference a camera frame every five control steps and the network's own prediction in between, and in a forecast nothing after the observed prefix. The forecast is what the classifiers cannot do.");

// B4. inverse
s = slideOf("CONTENT", S);
s.addText("Inverse: which context explains what the robot is observing?", { placeholder: "title" });
const hyps = [["cleaver · slow", 1], ["cleaver · fast", 1], ["brick · slow", 0], ["brick · fast", 1], ["cube · slow", 0], ["cube · fast", 0]];
box(s, 0.6, 3.0, 2.2, 1.3, "Observed prefix\n(camera, joints)", HX.dk2);
hyps.forEach(([t, pain], i) => {
  const y = 1.45 + i * 0.85;
  arrow(s, 2.8, 3.65, 3.6, y + 0.32, HX.accent5);
  box(s, 3.6, y, 2.6, 0.65, t, pain ? HX.accent1 : HX.accent2, C.background1, 14);
  box(s, 6.45, y, 1.55, 0.65, "loss L_h(n)", HX.lt2, C.text1, 13);
});
box(s, 8.4, 2.9, 1.7, 1.5, "argmin\nhypothesis", HX.accent6);
arrow(s, 8.0, 3.65, 8.4, 3.65);
card(s, 10.4, 1.45, 2.33, 4.85);
s.addText([
  { text: "Loss", options: { bold: true, breakLine: true } },
  { text: "mean error between prediction and observation over the steps seen", options: { color: C.text2, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Pain = rule(h)", options: { bold: true, breakLine: true } },
  { text: "change the rule, keep the model", options: { color: C.text2, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Stop", options: { bold: true, breakLine: true } },
  { text: "pain score > τ for K decisions in a row; τ, K by cross-validation", options: { color: C.text2 } },
], { x: 10.6, y: 1.6, w: 1.95, h: 4.6, fontSize: 13, color: C.text1, valign: "top", margin: 0, isTextBox: true });
s.addText("CESN-Vision: 2 hypotheses. CESN-MM: 6, or 25 speeds when speed is continuous.",
  { x: 0.6, y: 6.55, w: 9.6, h: 0.35, fontSize: 12, italic: true, color: C.text2, margin: 0, isTextBox: true });
s.addNotes("Inference runs the forward model backwards. Every hypothesis runs in parallel with its own context and its own reservoir state and predicts what should be observed. The hypothesis whose predictions match the observations best is the answer, and pain follows from a declared rule. The detector stops the robot after K consecutive confident decisions.");

// B5. timing
s = slideOf("CONTENT", S);
s.addText("Every hypothesis runs in step with the observations, from the same start", { placeholder: "title" });
for (let t = 0; t < 21; t++) {
  const cam = t % 5 === 0, col = cam ? HX.accent3 : HX.accent5;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6 + t * 0.58, y: 1.75, w: 0.5, h: 0.55, fill: { color: col }, line: { color: col }, rectRadius: 0.06 });
  if (cam) s.addText(`t=${t}`, { x: 0.6 + t * 0.58 - 0.1, y: 2.35, w: 0.7, h: 0.3, fontSize: 11, color: C.text2, align: "center", margin: 0, isTextBox: true });
}
s.addText("r₀ = 0 at frame 1 (I₀)", { x: 0.6, y: 1.35, w: 3.5, h: 0.35, fontSize: 13, bold: true, color: C.text1, margin: 0, isTextBox: true });
s.addText("orange: camera frame, every 5 steps · grey: its own prediction", { x: 4.2, y: 1.35, w: 8.5, h: 0.35, fontSize: 13, color: C.text2, margin: 0, isTextBox: true });
numbered(s, [
  ["Same start for every hypothesis", "the state is 0 at frame 1, the reference image I₀; step t counts from the start of the motion, so prediction t is compared with observation t"],
  ["No gap between camera frames", "the reservoir keeps stepping at the control rate on its own predictions, so it is at step t when frame t arrives"],
  ["Incremental", "a new frame costs one reservoir update per hypothesis, not a rerun from the start (4.6 ms per decision in CESN-Vision)"],
], 0.6, 3.0, 7.6, 1.15, HX.accent6);
card(s, 8.6, 3.0, 4.13, 3.7);
s.addText([
  { text: "No warm-up", options: { bold: true, breakLine: true, fontSize: 17 } },
  { text: "We do not run the reservoir ahead before the motion. In CESN-MM, holding the first observation for 10–60 steps before t = 0 was tried and hurt: joint accuracy at 10 steps fell from 75% to 59% (cross-validation).", options: { color: C.text2, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Training is plain teacher forcing; the gaps are filled with predictions only at run time.", options: { color: C.text2 } },
], { x: 8.85, y: 3.15, w: 3.7, h: 3.4, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
s.addNotes("A detail that matters for inversion: every hypothesis starts from a zero state at the reference frame and advances one step per control step. Camera frames arrive every five steps; in between the network feeds back its own prediction, so its clock never drifts from the camera's and each prediction is compared with the observation of the same step. We do not warm the reservoir up: in the multimodal study a warm-up was tried and reduced early accuracy.");

// ================================================================ 5. CESN-Vision section
S = sec("CESN-Vision");
s = slideOf("SECTION_DARK", S);
s.addText("Part A · CESN-Vision", { placeholder: "title" });
s.addText("One cleaver, camera only, SAFE vs. PAIN grasp", { placeholder: "body" });

// 6. task
s = slideOf("CONTENT", S);
s.addText("Task: grasp a cleaver safely or across the blade", { placeholder: "title" });
image(s, "v_dataset_safe.gif", 0.6, 1.5, 3.6, 3.6);
image(s, "v_dataset_pain.gif", 4.35, 1.5, 3.6, 3.6);
s.addText("SAFE grasp (handle)", { x: 0.6, y: 5.2, w: 3.6, h: 0.4, fontSize: 16, bold: true, color: C.accent2, margin: 0, isTextBox: true });
s.addText("PAIN grasp (on the blade)", { x: 4.35, y: 5.2, w: 3.6, h: 0.4, fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true });
caption(s, "Dataset episodes (256 × 256 camera). Both start identically; they differ only in where the hand goes.", 0.6, 5.7, 7.35);
card(s, 8.3, 1.4, 4.43, 5.3);
bullets(s, [
  "Franka Panda in ManiSkill, 20 Hz joint control",
  "9 object positions × 9 robot starts = 81 pairs; each pair: SAFE grasp vs. PAIN (blade-edge contact)",
  "162 trajectories, 222 RGB frames of 256 × 256",
  "Test: 2 unseen grid positions (36 trajectories) + off-grid set (48)",
  "Nothing tuned on either test set",
], 8.55, 1.6, 3.95, 5.0, 16);
s.addNotes("The first study: a single cleaver. The two clips are dataset episodes: each configuration has a SAFE and a PAIN grasp that start identically. Splits by object position; the test positions were never seen.");

s = slideOf("CONTENT", S);
s.addText("CESN-Vision architecture", { placeholder: "title" });
image(s, "v_architecture.png", 0.6, 1.4, 12.13, 5.0, "center");
caption(s, "The decoder is used only to train the autoencoder; at run time the CESN receives z_s (context) and z_d(t) (feedback).", 0.6, 6.5, 12.13);
s.addNotes("Simplified architecture. The autoencoder encodes the first image I0 into a static latent and each later frame as its difference from I0 into a dynamic latent. The static latent joins the context (SAFE or PAIN plus the goal XY) to form the 132-dimensional input of the reservoir. The dynamic latent is what the CESN predicts and what it receives as feedback when a camera frame is available; otherwise it feeds back its own prediction.");
// 7. vision pipeline
s = slideOf("CONTENT", S);
s.addText("The autoencoder rebuilds a frame as I₀ + mask × change", { placeholder: "title" });
image(s, "ae_mask_pain.png", 0.6, 1.4, 7.9, 4.5);
caption(s, "Held-out PAIN episode, steps 40 / 100 / 160 (rows). Grey = no change in the Δ panels.", 0.6, 5.85, 7.9);
numbered(s, [
  ["Static encoder", "z_s = E_s(I₀): the scene; goes into the context"],
  ["Dynamic encoder", "z_d(t) = E_d(I_t − I₀): what changed; the CESN predicts it"],
  ["Motion mask m", "where the arm moved; elsewhere I₀ is copied as is"],
  ["Change Δ", "how the moved pixels look; only m × Δ is added to I₀"],
], 8.75, 1.45, 3.98, 1.3, HX.accent6);
s.addNotes("This is how the autoencoder that feeds the CESN works. The reference image I0 is encoded once, statically, and goes into the context. Each later frame is encoded only as its difference from I0. The decoder produces two maps: a motion mask that says where the image changed, essentially the arm, and a candidate change. The reconstruction is the reference plus the mask times the change, so the static background is copied exactly and the latent only has to describe the arm. The SAFE version of this figure is in img/ae_mask_safe.png.");

// Vision: decoded CESN predictions
s = slideOf("CONTENT", S);
s.addText("Decoded, the CESN's predictions show the grasp it expects", { placeholder: "title" });
image(s, "cesn_pain.gif", 0.6, 1.4, 8.2, 2.6);
image(s, "cesn_safe.gif", 0.6, 4.15, 8.2, 2.6);
card(s, 9.05, 1.4, 3.68, 5.3);
s.addText([
  { text: "Columns", options: { bold: true, breakLine: true, fontSize: 16 } },
  { text: "real camera", options: { bullet: true, breakLine: true } },
  { text: "CESN fed the camera every 5 steps (inference)", options: { bullet: true, breakLine: true } },
  { text: "free run after 23 observed steps, true hypothesis", options: { bullet: true, breakLine: true } },
  { text: "free run, wrong hypothesis", options: { bullet: true, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Latent error, free run (true / wrong)", options: { bold: true, breakLine: true, fontSize: 16 } },
  { text: "PAIN 0.24 / 1.31   SAFE 0.40 / 1.49", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Held-out grid position, never seen by the CESN; every frame after step 23 is generated.", options: { color: C.text2 } },
], { x: 9.3, y: 1.55, w: 3.25, h: 5.0, fontSize: 14, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 4, isTextBox: true });
s.addNotes("To check that the CESN really works and not only its decision, we decode its predicted latents with the autoencoder. Top: a PAIN episode, bottom: its SAFE pair, at a test position. With the camera every five steps the prediction follows the real arm. In the free run the CESN saw only the first 23 steps and then generates the rest: under the true hypothesis it draws the grasp that actually happens, under the wrong one it draws the other grasp. That is the generative part that the classifiers do not have.");

// Vision E1+E2: counterfactual generation
s = slideOf("CONTENT", S);
s.addText("From a SAFE start, the CESN generates the painful grasp it never saw", { placeholder: "title" });
image(s, "v_counterfactual.png", 0.6, 1.35, 7.9, 4.85);
caption(s, "Held-out position. Rows: observed SAFE | real PAIN of the same pair | CESN under PAIN | nearest training PAIN (retrieval).", 0.6, 6.25, 7.9);
s.addTable([
  [{ text: "SAFE → PAIN, NRMSE", options: { bold: true } }, { text: "Grid", options: { bold: true } }, { text: "Off-grid", options: { bold: true } }],
  [{ text: "CESN generated", options: { bold: true, color: HX.accent6 } }, { text: "0.24", options: { bold: true, color: HX.accent6 } }, { text: "0.25", options: { bold: true, color: HX.accent6 } }],
  ["Nearest training PAIN", "0.26", "0.32"],
  ["Mean PAIN action", "0.56", "0.51"],
  ["No change (SAFE itself)", "1.43", "1.44"],
], { x: 8.8, y: 1.4, w: 3.93, colW: [2.13, 0.9, 0.9], fontSize: 13, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.42, margin: 0.05 });
card(s, 8.8, 3.75, 3.93, 2.95);
s.addText([
  { text: "Generated from the scene alone", options: { bold: true, breakLine: true } },
  { text: "0, 1 or 5 observed steps give the same result: z_s, goal XY and the PAIN context suffice", options: { color: C.text2, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 6 } },
  { text: "At the new position", options: { bold: true, breakLine: true } },
  { text: "closer to the real PAIN there than to any training position: 100% grid, 92% off-grid (error of the order of the spacing between positions)", options: { color: C.text2 } },
], { x: 9.0, y: 3.85, w: 3.55, h: 2.8, fontSize: 13, color: C.text1, valign: "top", margin: 0, isTextBox: true });
s.addNotes("The part only a generative model can do. We take a SAFE test episode at an unseen position, keep its scene latent and goal, and run the CESN under the PAIN context. It draws the grasp across the blade, which it never saw for this scene, closer to the real one than the nearest training example. The result does not depend on observing the SAFE motion: the action comes from the scene and the context. Specificity: in all grid cases and 92% off-grid, the generated action is closer to the real painful action at the new position than to the one at any training position; but its error is of the same order as the distance between neighbouring grid positions.");

// 8. results
s = slideOf("CONTENT", S);
s.addText("The CESN infers the outcome, but simple classifiers are faster here", { placeholder: "title" });
image(s, "v_methods.png", 0.6, 1.4, 12.13, 3.7, "center");
stat(s, 0.6, 5.25, 3.9, 1.55, "15 / 23", "steps to 100% CESN accuracy (every frame / every 5)", HX.accent6);
stat(s, 4.72, 5.25, 3.9, 1.55, "2 / 8", "steps for nearest neighbour / linear ridge", HX.accent1);
stat(s, 8.84, 5.25, 3.89, 1.55, "4.6 ms", "incremental decision (17 ms batch), < 50 ms period", HX.accent4);
s.addNotes("On the held-out positions the CESN reaches 100% after 15 steps with continuous observation and 23 when observing every five steps. But the paired trajectories diverge so early that a nearest neighbour gets it in two steps and a linear ridge in eight: classification alone does not favour the CESN in this dataset. Reusing the recurrent state makes a decision cost 4.6 ms.");

// 9. early cue + closed loop + forecasting
s = slideOf("CONTENT", S);
s.addText("Closed loop works; the baselines' first-frame edge is a rendering artifact", { placeholder: "title" });
card(s, 0.6, 1.4, 3.9, 5.3);
s.addText("Early-cue control", { x: 0.85, y: 1.55, w: 3.4, h: 0.4, fontSize: 18, bold: true, color: C.text1, margin: 0, isTextBox: true });
bullets(s, [
  "Nearest neighbour is 88.9% right from the first frame: I₀ already differs by ~86 aliased pixels",
  "With camera noise σ = 2 gray levels it falls to 58.3%; chance from σ = 5",
  "The CESN starts at chance and separates only once motion is seen",
], 0.85, 2.05, 3.4, 4.5, 15);
s.addTable([
  [{ text: "Closed loop", options: { bold: true } }, { text: "Grid", options: { bold: true } }, { text: "Off-grid", options: { bold: true } }],
  ["PAIN / SAFE", "18 / 18", "24 / 24"],
  ["Contacts avoided", "100%", "100%"],
  ["False stops", "0%", "0%"],
  ["Median lead", "111 steps", "101 steps"],
  ["Detector step", "0.39 ms", "0.40 ms"],
  [{ text: "5 seeds", options: { bold: true } }, "100 / 0%", "100 / 0%"],
], { x: 4.75, y: 1.4, w: 3.9, colW: [1.7, 1.1, 1.1], fontSize: 14, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  fill: { color: "FFFFFF" }, rowH: 0.42, margin: 0.06 });
card(s, 8.9, 1.4, 3.83, 5.3);
s.addText("Only the CESN forecasts", { x: 9.15, y: 1.55, w: 3.4, h: 0.4, fontSize: 18, bold: true, color: C.text1, margin: 0, isTextBox: true });
s.addTable([
  [{ text: "Forecast NRMSE, n = 23", options: { bold: true } }, ""],
  ["CESN, inferred outcome", { text: "0.34", options: { bold: true, color: HX.accent6 } }],
  ["Most similar scene", "0.41"],
  ["Outcome mean", "0.64"],
  ["CESN, wrong outcome", { text: "1.48", options: { color: HX.accent1 } }],
], { x: 9.15, y: 2.1, w: 3.35, colW: [2.55, 0.8], fontSize: 13, color: HX.dk1, border: { type: "none" }, rowH: 0.4, margin: 0.04 });
s.addText("Baselines used as stop rules also avoid every contact, and earlier: as a safety switch the CESN is not superior here.",
  { x: 4.75, y: 4.85, w: 3.9, h: 1.85, fontSize: 15, color: C.text2, valign: "top", margin: 0, isTextBox: true });
s.addNotes("Two honest findings. First, the baselines' near-perfect first-frame accuracy comes from a few pixels that differ because the reference frame is recorded after the first action; mild camera noise removes it, the CESN is unaffected. Second, in ManiSkill every hazardous grasp was stopped with no false stop, but the baselines do that too. What only the CESN gives is the forecast of the remaining interaction, four times better than under the wrong hypothesis.");

// Vision E3: generalisation by position
s = slideOf("CONTENT", S);
s.addText("By position: detection holds everywhere, generation interpolates but does not extrapolate", { placeholder: "title" });
image(s, "v_by_position.png", 0.6, 1.4, 12.13, 3.6, "center");
stat(s, 0.6, 5.2, 3.9, 1.5, "13 / 13", "held-out positions: all painful grasps stopped", HX.accent6);
stat(s, 4.72, 5.2, 3.9, 1.5, "8 / 8", "positions inside the hull: generated action beats retrieval", HX.accent2);
stat(s, 8.84, 5.2, 3.89, 1.5, "K3", "outside corner: generation no better than retrieval", HX.accent1);
s.addNotes("Each of the nine grid positions and the four off-grid ones held out in turn, five seeds. What matters is not the distance to the nearest fitting position but whether the held-out position lies inside their convex hull. Detection holds at all thirteen. Generation beats retrieval at every position inside the hull and degrades outside it: it interpolates, it does not extrapolate. Caveat: the autoencoder saw the images of K1, K3, K4, K7, K8 and K9; only K2, K5, K6 and the off-grid positions are also new to it.");

// 10. lessons
s = slideOf("CONTENT", S);
s.addText("What CESN-Vision left open", { placeholder: "title" });
const lessons = [
  ["One object per scene", "a single image already tells what will be touched", "Three objects in every scene: the target must be inferred from the motion"],
  ["Binary SAFE / PAIN", "the outcome is a label, not a property of the interaction", "Pain = rule(object, speed), backed by contact physics"],
  ["Early divergence", "paired trajectories let classifiers win", "Same start, same reach profile; only target and speed differ"],
  ["Test on the training grid", "two held-out grid positions", "Interpolation test: objects moved to positions never seen"],
];
lessons.forEach(([a, b, c], i) => {
  const y = 1.45 + i * 1.33;
  card(s, 0.6, y, 5.6, 1.15);
  s.addText([{ text: a, options: { bold: true, breakLine: true, fontSize: 17 } }, { text: b, options: { color: C.text2, fontSize: 14 } }],
    { x: 0.85, y: y + 0.1, w: 5.2, h: 0.95, valign: "middle", margin: 0, color: C.text1, isTextBox: true });
  arrow(s, 6.35, y + 0.57, 6.95, y + 0.57, HX.accent6);
  card(s, 7.1, y, 5.63, 1.15, HX.accent6);
  s.addText(c, { x: 7.35, y: y + 0.1, w: 5.2, h: 0.95, fontSize: 16, bold: true, color: C.background1, valign: "middle", margin: 0, isTextBox: true });
});
s.addNotes("The limitations of the first study define the second: several objects so a single image does not give the answer, an outcome that depends on what is touched and how, trajectories that do not diverge trivially, and a real interpolation test.");

// ---- results of the chosen MM model, read at build time (shared latent + joint change, AE seed 42)
const MMRES = "/home/oscar/Projects/CESN_Multimodal_Pain_Affordance/CLEAVER_MM/outputs/final";
const SHV = path.join(MMRES, "multimodal_dense_vel_shared_dense_a1.0_vel_single", "results");
function readCSV(f) {
  if (!fs.existsSync(f)) return null;
  const [h, ...rows] = fs.readFileSync(f, "utf8").trim().split(/\r?\n/);
  const k = h.split(",");
  return rows.map((r) => { const v = r.split(","); return Object.fromEntries(k.map((x, i) => [x, v[i]])); });
}
function online(f, mode) {
  const rows = readCSV(f);
  if (!rows) return null;
  const g = rows.filter((r) => r.split === "test" && r.mode === mode);
  const pain = g.filter((r) => r.pain === "1"), safe = g.filter((r) => r.pain === "0");
  const leads = pain.filter((r) => r.stopped_before_contact === "1" && r.lead !== "").map((r) => +r.lead);
  return { stopped: 100 * pain.filter((r) => r.stopped_before_contact === "1").length / pain.length,
           fa: 100 * safe.filter((r) => r.alarm !== "").length / safe.length, lead: leads.length ? Math.min(...leads) : null };
}
const f1 = (v) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : (Math.abs(v - Math.round(v)) < 0.05 ? `${Math.round(v)}` : v.toFixed(1));
const sf = (o) => o ? `${f1(o.stopped)} / ${f1(o.fa)}%` : "pending";

// ================================================================ CESN-MM
S = sec("CESN-MM");
s = slideOf("SECTION_DARK", S);
s.addText("Part B · CESN-MM", { placeholder: "title" });
s.addText("Three objects, vision + joints, approach speed, one shared latent for both. Q1: how we got a shared space. Q2: towards a real robot.", { placeholder: "body" });

// 12. task
s = slideOf("CONTENT", S);
s.addText("Whether a touch hurts depends on what is touched and how fast", { placeholder: "title" });
image(s, "m_scenes.jpg", 0.6, 1.35, 12.13, 2.2, "center");
s.addTable([
  [{ text: "Object", options: { bold: true } }, { text: "Size", options: { bold: true } }, { text: "Slow", options: { bold: true } }, { text: "Fast", options: { bold: true } }],
  ["Cleaver (edge up)", "18 cm blade, largest", { text: "PAIN", options: { color: HX.accent1, bold: true } }, { text: "PAIN", options: { color: HX.accent1, bold: true } }],
  ["Brick (foam × 1.5)", "8 × 12 × 8 cm", { text: "SAFE", options: { color: HX.accent2, bold: true } }, { text: "PAIN", options: { color: HX.accent1, bold: true } }],
  ["Rubik's cube", "6 cm, smallest", { text: "SAFE", options: { color: HX.accent2, bold: true } }, { text: "SAFE", options: { color: HX.accent2, bold: true } }],
], { x: 0.6, y: 3.85, w: 6.4, colW: [2.2, 2.2, 1.0, 1.0], fontSize: 15, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.5, margin: 0.06 });
card(s, 7.3, 3.85, 5.43, 2.85);
bullets(s, [
  "All three objects visible in every episode: one image cannot say which will be touched",
  "One reach profile, contact at cruise speed: a fast touch hits 2–3 × harder",
  "216 training episodes over 36 random layouts; test: 108 episodes with one object moved to an unseen position",
], 7.55, 4.0, 5.0, 2.6, 15);
s.addNotes("Three objects are always on the table. The cleaver always hurts, the brick only when touched fast, the cube never. The rule is declared but backed by physics: the reach does not stop before contact, so fast touches produce two to three times the impact impulse. The test moves one object 8 to 12 cm away from any training position.");

// MM dataset clip
s = slideOf("CONTENT", S);
s.addText("One scene, three possible touches: the motion tells which", { placeholder: "title" });
image(s, "m_dataset_three.gif", 0.6, 1.4, 8.4, 3.3);
caption(s, "Dataset: the same layout and robot start, fast reach to each object. Same reach profile; only the target differs.", 0.6, 4.65, 8.4);
card(s, 9.3, 1.4, 3.43, 5.3);
bullets(s, [
  "Every episode shows all three objects",
  "The first image cannot say which one will be touched",
  "Speed also matters: the brick hurts only when touched fast",
  "Inputs per step: camera latent (every 5 steps) and the 7 joint angles + their change",
], 9.55, 1.6, 3.0, 5.0, 15);
image(s, "m_scenes.jpg", 0.6, 5.2, 8.4, 1.5);
s.addNotes("A dataset clip: one layout and one robot start, and the fast reach to each of the three objects. The reach profile is the same, so the target can only be inferred from where the arm is heading, and for the brick the speed decides whether the touch hurts. Bottom: more layouts from the training set.");

s = slideOf("CONTENT", S);
s.addText("CESN-MM architecture", { placeholder: "title" });
image(s, "m_architecture.png", 0.6, 1.35, 12.13, 5.1, "center");
caption(s, "The image and joint decoders train the autoencoder; at run time the CESN receives the context and the shared latent (or its own prediction ẑ) as feedback.", 0.6, 6.5, 12.13);
s.addNotes("The architecture of CESN-MM. The autoencoder encodes the first image into a static latent, each later frame's difference into a dynamic latent, and the joint readings into a joint latent; the two dynamic latents are blended into one 128-dimensional shared latent, trained so that both encodings of the same instant coincide. The CESN receives the context, object, speed and object position plus the static latent, and the shared latent as feedback; its prediction is decoded into an image and into joint angles.");
// MM model: one shared latent
s = slideOf("CONTENT", S);
s.addText("One CESN on one shared latent vector for camera and joints", { placeholder: "title" });
box(s, 0.6, 1.45, 2.3, 0.85, "Camera I_t − I₀\nevery 5 steps (4 Hz)", HX.accent3, C.text1, 13);
box(s, 0.6, 2.55, 2.3, 0.85, "Joints θ, Δθ\nevery step", HX.accent4, C.background1, 13);
box(s, 3.2, 1.45, 1.3, 0.85, "E_v → z_v", HX.lt2, C.text1, 13);
box(s, 3.2, 2.55, 1.3, 0.85, "E_p → z_p", HX.lt2, C.text1, 13);
arrow(s, 2.9, 1.87, 3.2, 1.87); arrow(s, 2.9, 2.97, 3.2, 2.97);
box(s, 4.85, 1.75, 1.75, 1.35, "one z (128)\nboth: ½(z_v + z_p)\none: that one", HX.accent6, C.background1, 12);
arrow(s, 4.5, 1.87, 4.85, 2.2); arrow(s, 4.5, 2.97, 4.85, 2.65);
box(s, 6.95, 1.75, 1.75, 1.35, "Reservoir\n3000 units\none channel", HX.dk1, C.background1, 13);
arrow(s, 6.6, 2.42, 6.95, 2.42);
box(s, 6.95, 3.5, 1.75, 0.75, "Context: object, speed, z_s, XY", HX.dk2, C.background1, 11);
arrow(s, 7.82, 3.5, 7.82, 3.1);
box(s, 9.05, 1.45, 1.55, 0.85, "ẑ → image", HX.lt2, C.text1, 13);
box(s, 9.05, 2.55, 1.55, 0.85, "ẑ → joints", HX.lt2, C.text1, 13);
arrow(s, 8.7, 2.2, 9.05, 1.87); arrow(s, 8.7, 2.65, 9.05, 2.97);
card(s, 10.9, 1.45, 1.83, 2.8);
s.addText([
  { text: "Inferred", options: { bold: true, breakLine: true } }, { text: "object + speed", options: { color: C.text2, breakLine: true } },
  { text: "Measured", options: { bold: true, breakLine: true } }, { text: "XY, z_s", options: { color: C.text2, breakLine: true } },
  { text: "Deduced", options: { bold: true, breakLine: true } }, { text: "pain = rule", options: { color: C.text2 } },
], { x: 11.05, y: 1.55, w: 1.6, h: 2.6, fontSize: 12, color: C.text1, valign: "top", margin: 0, isTextBox: true });
card(s, 0.6, 4.6, 12.13, 2.1);
bullets(s, [
  [{ text: "Autoencoder: ", bold: true }, { text: "DMBN-style random blending of z_v and z_p, plus a term that makes z_v = z_p for the same instant; trained once, frozen" }],
  [{ text: "Missing sensor: ", bold: true }, { text: "between camera frames, or a failed sensor, the CESN feeds back its own ẑ: one mechanism for everything" }],
  [{ text: "Selection: ", bold: true }, { text: "nothing chosen on test. Leak and gain on validation; τ, K and the fusion weight by cross-validation over layouts" }],
], 0.85, 4.75, 11.7, 1.85, 14);
s.addNotes("The model of this study. Camera frames and joint readings are encoded into the same 128-dimensional latent vector; when both are present the two encodings are averaged, when only one is present it is used alone. The reservoir has one feedback channel for that vector, and its prediction is decoded into an image and into joint angles. The context is the same as before: the hypothesis on object and speed, which is inferred, and the scene and object positions, which are measured.");

// MM accuracy (chosen model)
s = slideOf("CONTENT", S);
s.addText("Target and speed are known by step 20 and certain by step 45, even from the camera alone", { placeholder: "title" });
s.addChart(pres.charts.LINE, [
  { name: "Vision", labels: ["3", "5", "10", "20", "45", "90"], values: [17, 17, 53, 93, 100, 100] },
  { name: "Joints", labels: ["3", "5", "10", "20", "45", "90"], values: [24, 54, 74, 91, 100, 100] },
  { name: "Vision + joints", labels: ["3", "5", "10", "20", "45", "90"], values: [35, 52, 73, 92, 100, 100] },
], { x: 0.6, y: 1.4, w: 7.6, h: 5.3, ...chartText, chartColors: [HX.accent3, HX.accent4, HX.accent6], lineSize: 3, lineDataSymbolSize: 8,
  showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25,
  showTitle: true, title: "Target AND speed correct (%) vs. observed steps, test", titleFontSize: 14, titleColor: HX.dk1,
  showCatAxisTitle: true, catAxisTitle: "observed steps", catAxisTitleFontSize: 12, catAxisTitleColor: HX.dk2 });
stat(s, 8.5, 1.4, 4.23, 1.6, "100%", "after 45 steps in all three modes, targets moved to unseen positions included", HX.accent6);
stat(s, 8.5, 3.25, 4.23, 1.6, "85% → 100%", "camera alone at 45 steps: starting-point CESN → shared latent", HX.accent3);
card(s, 8.5, 5.1, 4.23, 1.6);
s.addText("A nearest neighbour on the raw joints is faster (100% from step 3): reaches are very regular. The CESN's value is generative, cross-modal and closed-loop.",
  { x: 8.7, y: 5.2, w: 3.85, h: 1.4, fontSize: 13, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
s.addNotes("Accuracy of the inferred target and speed on the interpolation test, AE seed 42. All three observation modes reach 100% at 45 steps, also when the target was moved to a position never seen; with the camera alone the starting-point CESN stayed at 85%. A nearest neighbour on the raw joints is faster at classification, because the reaches are very regular.");

// MM: frames needed (chosen model)
s = slideOf("CONTENT", S);
s.addText("How many camera frames until the answer is right and stays right", { placeholder: "title" });
s.addTable([
  [{ text: "Test, 3 AE seeds (frame = 0.25 s)", options: { bold: true } }, { text: "Fast reaches", options: { bold: true } },
   { text: "Slow reaches", options: { bold: true } }, { text: "Never stable", options: { bold: true } }],
  [{ text: "Vision + joints", options: { bold: true } }, { text: "median 1–2, all by 2–3", options: { bold: true, color: HX.accent6 } }, { text: "median 3, all by 6–9", options: { bold: true, color: HX.accent6 } }, "0 (3 in one seed)"],
  ["Joints only", "median 1, all by 2–4", "median 3–4, all by 7–10", "0"],
  ["Vision only", "median 2–3, all by 4", "median 3–3.5, all by 8–16", { text: "0", options: { bold: true, color: HX.accent6 } }],
  [{ text: "Starting point, vision + joints", options: { color: C.text2 } }, { text: "all by 1", options: { color: C.text2 } }, { text: "all by 11", options: { color: C.text2 } }, { text: "0", options: { color: C.text2 } }],
  [{ text: "Starting point, vision only", options: { color: C.text2 } }, { text: "90% by 3", options: { color: C.text2 } }, { text: "up to 27", options: { color: C.text2 } }, { text: "17 of 108", options: { color: HX.accent1 } }],
], { x: 0.6, y: 1.4, w: 12.13, colW: [3.6, 3.3, 3.3, 1.93], fontSize: 14, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.45, margin: 0.05 });
stat(s, 0.6, 4.75, 3.9, 1.95, "2–3 frames", "every fast reach, with joints", HX.accent6);
stat(s, 4.72, 4.75, 3.9, 1.95, "6–9 frames", "every test episode right from then on (vision + joints)", HX.accent4);
stat(s, 8.84, 4.75, 3.89, 1.95, "3–4 frames", "CESN-Vision, SAFE vs PAIN (5 seeds), ~13% of the approach", HX.accent3);
s.addNotes("For every test episode, the first camera frame from which the inferred target and speed are correct and never change again. With joints, fast reaches are resolved in two to three frames and every episode within six to nine; the starting-point CESN resolved fast reaches one frame earlier but needed eleven for all. With the camera alone, every episode stabilises, where the starting point left 17 unstable. In CESN-Vision three to four frames suffice.");

// MM: online detector (chosen model)
s = slideOf("CONTENT", S);
s.addText("The detector stops every painful reach from either sensor alone", { placeholder: "title" });
s.addTable([
  [{ text: "Test, 3 AE seeds", options: { bold: true } }, { text: "Stopped / false", options: { bold: true } }, { text: "Min. lead (steps)", options: { bold: true } }, { text: "Alarm, fast pain", options: { bold: true } }],
  [{ text: "Vision + joints", options: { bold: true } }, { text: "100 / 0–1.9%", options: { bold: true, color: HX.accent6 } }, "36–40", "step 8–10"],
  ["Joints only", { text: "100 / 0%", options: { bold: true, color: HX.accent6 } }, "38–42", "step 9–10"],
  ["Vision only", { text: "100 / 0–1.9%", options: { bold: true, color: HX.accent6 } }, "27", "step 20"],
  [{ text: "Starting point, vision + joints", options: { color: C.text2 } }, { text: "100 / 0%", options: { color: C.text2 } }, { text: "48", options: { color: C.text2 } }, { text: "step 7", options: { color: C.text2 } }],
  [{ text: "Starting point, vision only", options: { color: C.text2 } }, { text: "70.4 / 7.4%", options: { color: HX.accent1 } }, { text: "22", options: { color: C.text2 } }, { text: "step 25", options: { color: C.text2 } }],
], { x: 0.6, y: 1.45, w: 8.4, colW: [3.0, 1.9, 1.75, 1.75], fontSize: 14, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.55, margin: 0.06 });
card(s, 9.3, 1.45, 3.43, 5.25);
s.addText([
  { text: "The trade-off", options: { bold: true, breakLine: true } },
  { text: "With joints, the alarm on a fast painful reach comes 1–3 steps (50–150 ms) later than with the starting-point CESN; a minimum lead of 29–40 steps (1.5–2 s) remains across seeds", options: { color: C.text2, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "In exchange", options: { bold: true, breakLine: true } },
  { text: "the camera alone becomes a full detector, and the same model generates the motion the robot can follow (replanning, Q2)", options: { color: C.text2 } },
], { x: 9.5, y: 1.6, w: 3.05, h: 5.0, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
s.addNotes("The frozen detector, chosen by cross-validation over layouts, applied once to the test set. Every painful episode is stopped in every mode and every autoencoder seed, with at most one false alarm in 54 safe episodes. The cost against the starting point: with joints the alarm comes one to three control steps later; the minimum lead is still 36 steps, almost two seconds.");

S = sec("CESN-MM · Q1");
s = slideOf("SECTION_DARK", S);
s.addText("Q1 · How the space became shared", { placeholder: "title" });
s.addText("From a two-channel reservoir trained by teacher forcing, to modality dropout, to one shared latent vector", { placeholder: "body" });

// 18. shared state
s = slideOf("CONTENT", S);
s.addText("The state is shared, but only joints shape it", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Both observed", labels: ["Vision prediction", "Joint prediction"], values: [0.046, 0.075] },
  { name: "Joints only", labels: ["Vision prediction", "Joint prediction"], values: [0.051, 0.076] },
  { name: "Vision only", labels: ["Vision prediction", "Joint prediction"], values: [0.079, 0.263] },
  { name: "Nothing observed", labels: ["Vision prediction", "Joint prediction"], values: [0.087, 0.260] },
], { x: 0.6, y: 1.4, w: 7.4, h: 5.3, barDir: "col", barGrouping: "clustered", ...chartText,
  chartColors: [HX.accent6, HX.accent4, HX.accent3, HX.accent5], showLegend: true, legendPos: "b",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: HX.dk1, dataLabelFormatCode: "0.00",
  valAxisMinVal: 0, valAxisMaxVal: 0.3, valAxisLabelFormatCode: "0.0",
  showTitle: true, title: "Prediction error (NRMSE), first 30 steps, true hypothesis", titleFontSize: 14, titleColor: HX.dk1 });
stat(s, 8.3, 1.4, 4.43, 1.6, "99.9%", "of the state reached with both modalities is reproduced by joints alone", HX.accent4);
stat(s, 8.3, 3.2, 4.43, 1.6, "0.4%", "reproduced by vision alone: the camera barely moves the state", HX.accent3);
card(s, 8.3, 5.0, 4.43, 1.7);
s.addText("Like DMBN, any subset of modalities predicts all of them, but the sharing is one-sided: joints → vision works, vision → joints does not.",
  { x: 8.5, y: 5.1, w: 4.05, h: 1.5, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
s.addNotes("Is this true multimodality? We ran the CESN with both, one or no modality. From joints alone it predicts the camera latents almost as well as when it sees them, so information crosses through the shared state. From vision alone the joint prediction is no better than with nothing at all. The vision-only mode decides through its loss, not through feedback.");

// MM: generated arm motion
s = slideOf("CONTENT", S);
s.addText("Starting point (teacher forcing): the CESN generates the arm's motion under each hypothesis", { placeholder: "title" });
image(s, "m_pred_brick_fast.gif", 0.6, 1.4, 8.2, 2.65);
image(s, "m_pred_brick_slow.gif", 0.6, 4.15, 8.2, 2.65);
card(s, 9.05, 1.4, 3.68, 5.3);
s.addText([
  { text: "Columns", options: { bold: true, breakLine: true, fontSize: 16 } },
  { text: "real", options: { bullet: true, breakLine: true } },
  { text: "one-step: camera every 5 steps + joints every step", options: { bullet: true, breakLine: true } },
  { text: "free, true: observed 20 steps, then generating", options: { bullet: true, breakLine: true } },
  { text: "free, wrong: the same with the other speed", options: { bullet: true, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Top: brick, fast (PAIN). Bottom: brick, slow (SAFE). Same object; under the wrong speed the generated arm runs ahead of or behind the real one.", options: { color: C.text2 } },
], { x: 9.3, y: 1.55, w: 3.25, h: 5.0, fontSize: 14, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 4, isTextBox: true });
s.addNotes("Decoded predictions of the multimodal CESN on test episodes with the target at an unseen position. The one-step column follows the real arm. In the free runs the network saw 20 steps and generates the rest: with the true speed the arm arrives on time, with the wrong speed it arrives early or late. Other objects are in img/m_pred_cleaver_fast.gif and img/m_pred_cube_fast.gif; the joint-angle plots are in the paper's prediction figures.");

// MM: joint angles, one-step vs free run (deployed CESN)
s = slideOf("CONTENT", S);
s.addText("Starting point: joint angles after 20 observed steps, the free run drifts", { placeholder: "title" });
image(s, "m_joints_brick_fast.png", 0.6, 1.35, 8.3, 5.45);
card(s, 9.15, 1.4, 3.58, 5.3);
s.addText([
  { text: "Deployed CESN, test, brick fast (PAIN)", options: { bold: true, breakLine: true } },
  { text: "black: truth · blue: one-step (observed every step) · green: free run under the true hypothesis · red: wrong speed · grey: no observation", options: { color: C.text2, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Up to contact (step 57) the free run stays within a few degrees; after ~90 steps it drifts by up to 25°", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Free-run joint error after 20 steps: 15.3° teacher forcing → 2.3° modality dropout. Only a good free run can be followed by the robot (replanning, Q2).", options: { bold: true } },
], { x: 9.35, y: 1.55, w: 3.2, h: 5.0, fontSize: 13, color: C.text1, valign: "top", margin: 0, isTextBox: true });
s.addNotes("The seven joint angles of a test episode, plus the joint RMS error and the visual latent error. With an observation at every step the prediction is on top of the truth. Run freely after 20 observed steps, the teacher-forced CESN is right until the contact but drifts afterwards; under the wrong speed it diverges immediately, which is what the inversion exploits. The drift is why this model cannot be used to replan, while the modality-dropout and shared-latent CESNs can. Figures for the other objects and speeds are in the predictions folder.");

// Q1: modality dropout
s = slideOf("CONTENT", S);
s.addText("Withholding a modality in the readout fit makes the sharing more symmetric", { placeholder: "title" });
s.addTable([
  [{ text: "Test", options: { bold: true } }, { text: "Teacher forcing", options: { bold: true } }, { text: "Modality dropout", options: { bold: true } }],
  ["State recovered, vision only", "0.4%", { text: "23.1%", options: { bold: true, color: HX.accent6 } }],
  ["Vision → joints (nothing observed)", "0.263 (0.260)", "0.130 (0.134)"],
  ["Free run after 20 steps, joints", "15.3°", { text: "2.3°", options: { bold: true, color: HX.accent6 } }],
  ["Stopped / false, vision only", "70.4 / 7.4%", { text: "100 / 1.9%", options: { bold: true, color: HX.accent6 } }],
  ["Stopped / false, both", { text: "100 / 0%", options: { bold: true } }, "100 / 1.9%"],
  ["Stopped at 1 mrad joint noise", "0%", { text: "98.1%", options: { bold: true, color: HX.accent6 } }],
  ["Fit + validation pass", { text: "7.2 s", options: { bold: true } }, "13.0 s"],
], { x: 0.6, y: 1.45, w: 7.9, colW: [3.5, 2.2, 2.2], fontSize: 14, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.52, margin: 0.06 });
card(s, 8.8, 1.45, 3.93, 5.25);
s.addText([
  { text: "What changes", options: { bold: true, breakLine: true } },
  { text: "only the readout fit: every episode is re-run with one modality withheld (fed back from the CESN's own prediction). The reservoir analogue of DMBN's blending; chosen by a 240-variant search on validation", options: { color: C.text2, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Still missing", options: { bold: true, breakLine: true } },
  { text: "seeing the camera does not improve the joint prediction beyond the context (0.130 vs 0.134)", options: { color: C.text2 } },
], { x: 9.05, y: 1.6, w: 3.5, h: 5.0, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
s.addNotes("The first answer to one-sided sharing: change only how the readout is fitted. Each training episode is re-run with one modality withheld, as DMBN does with its blending. The camera's share of the state goes from 0.4 to 23 percent, vision alone now stops every painful episode, the free-running generator improves sevenfold, and the detector survives joint noise. The cost is one false alarm in 54 and twice the fitting time. But the camera still does not improve the joint prediction: the sharing is still not truly two-way.");

// Q1: single shared latent
s = slideOf("CONTENT", S);
s.addText("One shared latent vector for camera and joints makes the sharing two-way", { placeholder: "title" });
box(s, 0.6, 1.5, 1.9, 0.75, "Camera I_t − I₀", HX.accent3, C.text1, 13);
box(s, 0.6, 2.55, 1.9, 0.75, "Joint angles", HX.accent4, C.background1, 13);
box(s, 2.85, 1.5, 1.3, 0.75, "E_v → z_v", HX.lt2, C.text1, 13);
box(s, 2.85, 2.55, 1.3, 0.75, "E_p → z_p", HX.lt2, C.text1, 13);
arrow(s, 2.5, 1.87, 2.85, 1.87); arrow(s, 2.5, 2.92, 2.85, 2.92);
box(s, 4.55, 1.85, 1.6, 1.1, "one z (128)\nz_v ≈ z_p", HX.accent6, C.background1, 13);
arrow(s, 4.15, 1.87, 4.55, 2.2); arrow(s, 4.15, 2.92, 4.55, 2.6);
box(s, 6.55, 1.85, 1.75, 1.1, "CESN\none channel", HX.dk1, C.background1, 13);
arrow(s, 6.15, 2.4, 6.55, 2.4);
box(s, 8.7, 1.5, 1.95, 0.75, "image decoder", HX.lt2, C.text1, 13);
box(s, 8.7, 2.55, 1.95, 0.75, "joint decoder", HX.lt2, C.text1, 13);
arrow(s, 8.3, 2.2, 8.7, 1.87); arrow(s, 8.3, 2.6, 8.7, 2.92);
s.addText("Autoencoder trained as DMBN (random blending of z_v and z_p) plus a term that makes z_v = z_p for the same instant", { x: 10.9, y: 1.5, w: 1.85, h: 1.8, fontSize: 12, color: C.text2, valign: "top", margin: 0, isTextBox: true });
s.addTable([
  [{ text: "Test, 3 autoencoder seeds", options: { bold: true } }, { text: "Teacher forcing", options: { bold: true } }, { text: "Mod. dropout", options: { bold: true } }, { text: "Shared latent", options: { bold: true } }, { text: "Shared + Δθ", options: { bold: true } }],
  ["Gap z_v vs z_p, same instant", "–", "–", "0.13–0.15 (0.93 w/o term)", "0.14–0.18"],
  ["Stopped / false, vision only", "70.4 / 7.4%", "100 / 1.9%", { text: "98–100 / 0%", options: { bold: true, color: HX.accent6 } }, { text: "100 / 0–1.9%", options: { bold: true, color: HX.accent6 } }],
  ["Stopped / false, both", "100 / 0%", "100 / 1.9%", "100 / 0%", "100 / 0–1.9%"],
  ["Joint angles generated from vision", "no gain", "no gain", "0.31–0.44 (mean 0.76)", { text: "0.22–0.30", options: { bold: true, color: HX.accent6 } }],
  ["Alarm step, fast painful reach", { text: "7", options: { bold: true } }, "7", { text: "15–16", options: { color: HX.accent1 } }, "8–10"],
], { x: 0.6, y: 3.65, w: 12.13, colW: [3.3, 1.9, 1.9, 2.6, 2.43], fontSize: 13, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.46, margin: 0.05 });
caption(s, "Δθ: the joint encoder also gets the per-step change of each angle, as the deployed CESN does.", 0.6, 6.5, 12.13);
s.addNotes("The second answer: make the modality space shared before the reservoir. A DMBN-style autoencoder encodes the camera and the joints into one 128-dimensional vector, trained with random blending of the two encodings and an extra term that makes both encodings of the same instant coincide; without that term they ended up as far apart as the whole latent spread. The CESN then has one feedback channel. Vision alone now stops 98 to 100 percent with no false alarm, and the joint angles generated from the camera alone are far better than the mean. The price: with joints observed it decides later. Giving the joint encoder the per-step change of the angles, as the deployed CESN has, recovers most of it: 8 to 10 steps instead of 15 to 16, against 7 for the deployed model, and it also improves the joints generated from vision.");

// 20. CNP comparison
s = slideOf("CONTENT", S);
s.addText("Against a backprop generative model (CNMP), the CESN wins early detection and cost", { placeholder: "title" });
const G = { bold: true, color: HX.accent6 };
s.addTable([
  [{ text: "Vision + proprioception, test", options: { bold: true } }, { text: "CESN", options: { bold: true } }, { text: "CNMP (backprop)", options: { bold: true } }],
  ["Stopped, five seeds", { text: "99.3 ± 1.7%", options: G }, "44.8 ± 18.7%"],
  ["False alarms, five seeds", "1.1 ± 2.5%", "1.9 ± 2.3%"],
  ["Accuracy after 5 / 45 steps", { text: "68 / 99%", options: G }, "27 / 99%"],
  ["Alarm step, fast painful reach", { text: "7", options: G }, "50.5"],
  ["Vision → joints (none: 0.26 / 0.96)", "0.26", { text: "0.50", options: G }],
  ["One training: time / GPU energy", { text: "3.2 s / 0.6 kJ", options: G }, "28 s / 9.4 kJ"],
], { x: 0.6, y: 1.4, w: 7.9, colW: [3.9, 1.9, 2.1], fontSize: 15, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.55, margin: 0.06 });
card(s, 8.8, 1.4, 3.93, 5.3);
bullets(s, [
  "CNMP with DMBN blending, compared as DMBN compares: same inputs, splits, inversion, CV and 5 seeds",
  "Averaging encoded points loses their order: one-step joint error 0.46 vs 0.08",
  "Its blending gives symmetric sharing, which the CESN lacks",
  "MLP baseline: 37% stopped, 20% false alarms",
], 9.05, 1.6, 3.5, 5.0, 15);
s.addNotes("The MLP was only a generic baseline. The relevant competitor trained by backprop is a Conditional Neural Movement Primitive with the modality blending of DMBN, compared under the same protocol DMBN used for its own comparison: same data and inputs, and here also the same inversion, cross-validated detector and five seeds. It catches up once the motion is under way, but early on it is far behind: 45% of painful episodes stopped at step 50 against 99% at step 7. Its strength is symmetric sharing between modalities. One CESN training is nine times faster and uses one sixteenth of the energy.");

// Q1 answer
s = slideOf("CONTENT", S);
s.addText("Answer to Q1: a two-way shared space, if it is shared before the reservoir", { placeholder: "title" });
s.addTable([
  [{ text: "Test", options: { bold: true } }, { text: "CESN, teacher forcing", options: { bold: true } }, { text: "CESN, mod. dropout", options: { bold: true } },
   { text: "CESN, shared latent", options: { bold: true } }, { text: "CNMP (backprop)", options: { bold: true } }],
  ["(i) Vision alone drives the state", "no (0.4%)", "partly (23%)", { text: "yes (one channel)", options: { bold: true, color: HX.accent6 } }, "yes"],
  ["(ii) Vision → joints gain", "none", "none", { text: "yes*", options: { bold: true, color: HX.accent6 } }, "yes"],
  ["(iii) Symmetric", "no", "partly", { text: "yes", options: { bold: true, color: HX.accent6 } }, "yes"],
  ["Stopped / false, both", { text: "100 / 0%", options: { bold: true } }, "100 / 1.9%", "100 / 0–1.9%", "44.8 / 1.9%"],
  ["Alarm step, fast painful reach", { text: "7", options: { bold: true } }, { text: "7", options: { bold: true } }, { text: "8–10", options: { color: HX.accent1 } }, "50.5"],
  ["Training", { text: "3.2 s", options: { bold: true } }, "~6 s", "AE ~4 min + 3 s", "28 s"],
], { x: 0.6, y: 1.5, w: 12.13, colW: [3.33, 2.2, 2.2, 2.2, 2.2], fontSize: 14, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.55, margin: 0.06 });
caption(s, "Shared latent with Δθ, 3 AE seeds; CNMP: 5 seeds. * decoded joint angles over the whole episode (other columns: first-30-step NRMSE).", 0.6, 5.45, 12.13);
card(s, 0.6, 5.9, 12.13, 0.85);
s.addText([{ text: "Decision, rule fixed before the results: ", options: { bold: true } },
  { text: "the shared latent would replace the deployed detector only with alarm ≤ 8 steps and 0% false alarms in every seed. It reached 8–10: two models — teacher-forced CESN for deployment (Q2), shared latent for Q1 and for replanning." }],
  { x: 0.85, y: 5.95, w: 11.6, h: 0.75, fontSize: 13, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
s.addNotes("Putting the three generative models side by side. The reservoir trained by teacher forcing shares one way only. Withholding modalities in the readout makes it partly symmetric. Sharing the space before the reservoir, with an aligned DMBN-style autoencoder, gives all three properties that the CNMP has, while keeping the CESN's detection and cheap fit; the open cost is later decisions with joints.");

// E5 (run on CESN-Vision): observing another agent
s = slideOf("CONTENT", S);
s.addText("Observing another agent: the CESN learned its own body, not 'harm' in the abstract", { placeholder: "title" });
image(s, "m_observed_agents.png", 0.6, 1.4, 6.3, 3.6);
caption(s, "The same recorded PAIN action re-rendered for each observed agent (step 99). CESN-Vision model, its own autoencoder.", 0.6, 5.0, 6.3);
s.addTable([
  [{ text: "Observed", options: { bold: true } }, { text: "Zero-shot stopped / false", options: { bold: true } }, { text: "Readout refit", options: { bold: true } }],
  ["Own robot", "100 / 0%", "100 / 0%"],
  ["Camera +5° / +15°", "100 / 4% · 100 / 34%", "100 / 1% · 100 / 0%"],
  ["Hand only", "100 / 44%", "100 / 2%"],
  [{ text: "Recoloured Panda", options: { bold: true } }, { text: "100 / 84%", options: { bold: true, color: HX.accent1 } }, "100 / 1%"],
  ["Inspire hand", "77 / 46%", "100 / 2%"],
  ["Robotiq gripper", "79 / 62%", "100 / 2% (lead 6)"],
], { x: 7.2, y: 1.4, w: 5.53, colW: [1.75, 2.08, 1.7], fontSize: 13, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.45, margin: 0.05 });
card(s, 0.6, 5.5, 12.13, 1.2);
s.addText("Zero-shot transfer fails even for a recoloured copy of itself, in proportion to how far the observation moves the visual latent. Refitting only the readout restores detection, so the limit is the visual representation, not the reservoir. Next (running): CESN-MM observing a second Panda, DMBN's mirror setting.",
  { x: 0.85, y: 5.6, w: 11.6, h: 1.0, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
s.addNotes("This experiment was run on the CESN-Vision model, but it belongs here because it motivates the observation-of-others setting. The same motions are re-rendered as if another agent performed them, or seen from another angle. Without adaptation the detector fails, even for the same arm with other colours: what the CESN learned is the visual dynamics of its own body as its autoencoder encodes it. Refitting only the readout on labelled demonstrations of the other agent brings detection back to 100% with 0 to 2% false stops, so the reservoir can represent the other agent. Grid positions, five seeds, mean values.");

// Q1 extension: mirror case (three camera set-ups, read from the mirror_agent results)
{
  const mrow = (f, regime, observed) => { const r = readCSV(path.join(MMRES, f)); if (!r) return "pending";
    const x = r.find((y) => y.regime === regime && y.observed === observed && y.mode === "vision");
    return x ? `${f1(+x.stopped_in_time_pct)} / ${f1(+x.false_alarm_pct)}%` : "–"; };
  const sets = [
    ["Egocentric, other opposite", "image-only", "multimodal_dense_ego_vel_v6_dense_ego/results/mirror_agent_opposite/results.csv"],
    ["", "shared latent", "multimodal_dense_ego_vel_shared_dense_ego_a1.0_single/results/mirror_agent_opposite/results.csv"],
    ["(a) Side camera, other beside", "image-only", "multimodal_dense_vel/results/mirror_agent_beside/results.csv"],
    ["", "shared latent", "multimodal_dense_vel_shared_dense_a1.0_single/results/mirror_agent_beside/results.csv"],
    ["(b) Centred camera, opposite", "image-only", "multimodal_dense_center_vel_v6_dense_center/results/mirror_agent_center_opposite/results.csv"],
    ["", "shared latent", "multimodal_dense_center_vel_shared_dense_center_a1.0_single/results/mirror_agent_center_opposite/results.csv"],
  ];
  s = slideOf("CONTENT", S);
  s.addText("Observing another robot: recognised after a readout refit, in a symmetric view", { placeholder: "title" });
  image(s, "m_mirror_views.png", 0.6, 1.3, 12.13, 1.5, "center");
  const rows = [[{ text: "Set-up", options: { bold: true } }, { text: "Autoencoder", options: { bold: true } }, { text: "Own robot, vision", options: { bold: true } },
    { text: "Other robot, zero-shot", options: { bold: true } }, { text: "Other, readout refit", options: { bold: true } }, { text: "Other, fit on both robots", options: { bold: true } }]];
  sets.forEach(([n, ae, f]) => rows.push([n, ae, mrow(f, "zero_shot", "own robot"), mrow(f, "zero_shot", "other robot"), mrow(f, "adapt_other", "other robot"), mrow(f, "adapt_joint", "other robot")]));
  s.addTable(rows, { x: 0.6, y: 2.95, w: 12.13, colW: [2.75, 1.5, 1.85, 2.0, 1.95, 2.08], fontSize: 12, color: HX.dk1,
    border: { type: "solid", color: "DDE3E8", pt: 0.75 }, rowH: 0.38, margin: 0.04 });
  caption(s, "Stopped in time / false alarms, test, camera only. Object XY from the simulator. Zero-shot never transfers; with a readout refit, the shared latent recognises the other robot at 98% in the symmetric view (b).", 0.6, 6.4, 12.13);
  s.addNotes("DMBN's headline is the mirror response: seeing another robot act, the observer recognises the action in its own terms. We tested three camera set-ups. The egocentric one is a worst case: the own arm fills half the image and the other robot appears mirrored and at another scale. In (a) the other Panda stands beside the observer with the same orientation, seen by the original side camera, so its motion looks like the observer's own; in (b) a camera centred between two opposite robots sees both symmetrically. Result: in the egocentric view nothing transfers; beside the observer, where the other robot's motion looks like its own, the shared latent stops 61% zero-shot but with 24% false alarms, and fitting the readout on demonstrations of both robots reaches 80% with 3.7% while the own robot stays at 98% with none. As in CESN-Vision, the representation is of the robot's own body, and transfer grows with how much the other agent looks like it: with a camera that sees both robots symmetrically (b), refitting only the readout on the other robot recognises it at 98% with 1.9% false alarms, against 67% for the image-only autoencoder.");
}

S = sec("CESN-MM · Q2");
s = slideOf("SECTION_DARK", S);
s.addText("Q2 · Towards a real robot", { placeholder: "title" });
s.addText("Real-time decisions, closed loop, sensor noise, sensor failures, seeds, and what the robot does after the alarm", { placeholder: "body" });

// Q2: reservoir seeds (chosen model, read from files)
{
  const seeds = [["42", path.join(SHV, "online.csv")], ...[1, 2, 3, 4].map((k) => [`${k}`, path.join(SHV, "seeds", `seed${k}`, "online.csv")])];
  const rows = [[{ text: "Reservoir seed (AE 42)", options: { bold: true } }, { text: "Vision + joints", options: { bold: true } }, { text: "Joints only", options: { bold: true } },
    { text: "Vision only", options: { bold: true } }, { text: "Min. lead, both", options: { bold: true } }]];
  seeds.forEach(([k, f]) => {
    const b = online(f, "vision+proprio"), p = online(f, "proprio"), v = online(f, "vision");
    rows.push([k, sf(b), sf(p), sf(v), b ? f1(b.lead) : "pending"]);
  });
  s = slideOf("CONTENT", S);
  s.addText("Reservoir seeds: stopped in time / false alarms", { placeholder: "title" });
  s.addTable(rows, { x: 0.6, y: 1.5, w: 12.13, colW: [2.6, 2.5, 2.5, 2.5, 2.03], fontSize: 15, color: HX.dk1,
    border: { type: "solid", color: "DDE3E8", pt: 0.75 }, rowH: 0.55, margin: 0.06 });
  caption(s, "Each seed re-selects leak / gain on validation and τ, K by layout cross-validation; test used once. Starting point: 99.3 ± 1.7% stopped, 1.1 ± 2.5% false (5 seeds).", 0.6, 5.0, 12.13);
  s.addNotes("The reservoir's random weights are redrawn five times; for each draw the whole selection is repeated without the test set. The table shows how much the results depend on the draw.");
}

// Q2: joint-encoder noise (chosen model, read from files)
{
  const lv = [["0", path.join(SHV, "online.csv")], ...["0.1", "0.3", "1", "3"].map((x) => [x, path.join(SHV, "noise", `sigma${x}mrad`, "online.csv")])];
  const tf = { "0": "100 / 0%", "0.1": "98.1", "0.3": "22.2", "1": "0", "3": "0" };
  const tfr = { "0": "100", "0.1": "100", "0.3": "100", "1": "98.1", "3": "0" };
  const rows = [[{ text: "Joint noise σ (mrad), test", options: { bold: true } }, { text: "Shared latent, both", options: { bold: true } }, { text: "Shared latent, joints only", options: { bold: true } },
    { text: "Starting point, both", options: { bold: true } }, { text: "Starting point + noise training", options: { bold: true } }]];
  lv.forEach(([x, f]) => rows.push([x, sf(online(f, "vision+proprio")), sf(online(f, "proprio")), tf[x], tfr[x]]));
  s = slideOf("CONTENT", S);
  s.addText("Joint-encoder noise: stopped in time / false alarms", { placeholder: "title" });
  s.addTable(rows, { x: 0.6, y: 1.5, w: 12.13, colW: [2.6, 2.5, 2.5, 2.2, 2.33], fontSize: 15, color: HX.dk1,
    border: { type: "solid", color: "DDE3E8", pt: 0.75 }, rowH: 0.55, margin: 0.06 });
  caption(s, "Gaussian noise on the recorded joint angles of the test set, before the joint encoder; model and detector fitted on clean data. Starting-point columns: % stopped (paper).", 0.6, 5.0, 12.13);
  s.addNotes("Real joint encoders are noisy. Here noise is added to the joint angles of the test episodes before the joint encoder, while the model and the detector were fitted on clean data, the hardest case. The starting-point CESN collapsed at 0.3 milliradians because its joint-difference channel is swamped; the last column is that model after noise-range training.");
}

// Q2: sensor failures (chosen model, read from file)
{
  const fr = readCSV(path.join(SHV, "faults.csv"));
  const get = (fault, pol) => { if (!fr) return "pending"; const r = fr.find((x) => x.fault === fault && x.policy === pol); return r ? `${f1(+r.stopped_pct)} / ${f1(+r.false_alarm_pct)}%` : "–"; };
  const ref = { camera_frozen: "100 / 0%", camera_noise: "100 / 1.9%", joints_frozen: "98.1 / 1.9%", joints_noise: "98.1 / 1.9%" };
  const names = { camera_frozen: "Camera frozen", camera_noise: "Camera noise", joints_frozen: "Joints frozen", joints_noise: "Joints noise" };
  const rows = [[{ text: "Failure from step 5, both sensors", options: { bold: true } }, { text: "Fed as if it worked", options: { bold: true } },
    { text: "Switched to own prediction", options: { bold: true } }, { text: "Starting point (MD), switched", options: { bold: true } }]];
  Object.keys(names).forEach((k) => rows.push([names[k], get(k, "naive"), { text: get(k, "oracle"), options: { bold: true, color: HX.accent6 } }, ref[k]]));
  s = slideOf("CONTENT", S);
  s.addText("A failed sensor: switching it to the CESN's own prediction", { placeholder: "title" });
  s.addTable(rows, { x: 0.6, y: 1.5, w: 12.13, colW: [3.4, 2.8, 3.0, 2.93], fontSize: 15, color: HX.dk1,
    border: { type: "solid", color: "DDE3E8", pt: 0.75 }, rowH: 0.6, margin: 0.06 });
  caption(s, "Stopped in time / false alarms, test. The switch is applied at the failure (oracle); frozen joint readings look like an arm at rest and need the controller's encoder watchdog.", 0.6, 4.75, 12.13);
  card(s, 0.6, 5.3, 12.13, 1.4);
  s.addText("A classifier has nothing to put in place of a missing input; the CESN feeds back its own prediction of the shared latent, exactly as between camera frames.",
    { x: 0.85, y: 5.4, w: 11.6, h: 1.2, fontSize: 15, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes("One sensor fails from step five: the camera freezes or returns noise, or the joint readings freeze or become noise. Feeding the broken signal as if it worked is compared with switching that sensor off, so that the shared latent comes from the other sensor and the CESN's own prediction. The last column is the modality-dropout version of the starting-point model.");
}

// Q2: replanning after the alarm (results read from the closed-loop runs)
{
  const RES = "/home/oscar/Projects/CESN_Multimodal_Pain_Affordance/CLEAVER_MM/outputs/final";
  const J = (p) => { const f = path.join(RES, p, "summary.json"); return fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : null; };
  const runs = [
    ["Teacher-forced CESN (deployed)", "vision + joints", J("multimodal_dense_vel/results/replan/vision_proprio")],
    ["Modality-dropout CESN", "vision + joints", J("multimodal_dense_vel/results/replan/vision_proprio_md")],
    ["Shared latent, no Δθ", "vision only", J("multimodal_dense_vel_shared_dense_a1.0_single/results/replan/vision")],
    ["Shared latent + Δθ (chosen)", "vision + joints", J("multimodal_dense_vel_shared_dense_a1.0_vel_single/results/replan/vision_proprio")],
    ["Shared latent + Δθ (chosen)", "vision only", J("multimodal_dense_vel_shared_dense_a1.0_vel_single/results/replan/vision")],
  ];
  const pct = (v) => (v === null || v === undefined) ? "–" : `${Math.round(v)}%`;
  const mmv = (v) => (v === null || v === undefined) ? "–" : `${Math.round(v)} mm`;
  s = slideOf("CONTENT", S);
  s.addText("After the alarm: stop for the cleaver, slow down for the brick, from the camera alone", { placeholder: "title" });
  const gifs = [["m_replan_stop.gif", "cleaver: stop"], ["m_replan_brick.gif", "brick fast → slow touch (camera only)"]];
  gifs.forEach(([g, label], i) => {
    if (fs.existsSync(IMG(g)) && DIMS[g]) {
      image(s, g, 0.6 + i * 2.55, 1.45, 2.4, 2.8);
      s.addText(label, { x: 0.6 + i * 2.55, y: 4.3, w: 2.4, h: 0.3, fontSize: 12, bold: true, color: i ? C.accent2 : C.accent1, margin: 0, isTextBox: true });
    }
  });
  const rows = [[{ text: "Generator, observed", options: { bold: true } }, { text: "Brick fast: slow touch", options: { bold: true } },
    { text: "Closest to contact", options: { bold: true } }, { text: "Cleaver: contact", options: { bold: true } }, { text: "Safe disturbed", options: { bold: true } }]];
  runs.forEach(([name, obs, r]) => {
    if (!r) { rows.push([`${name}, ${obs}`, "pending", "", "", ""]); return; }
    const ok = r.brick_fast.safe_touch_pct;
    rows.push([`${name}, ${obs}`, { text: pct(ok), options: { bold: ok >= 80, color: ok >= 80 ? HX.accent6 : (ok < 50 ? HX.accent1 : HX.dk1) } },
      mmv(r.replan.closest_to_contact_point_mm_median), pct(r.cleaver.contact_pct), pct(r.safe_episodes_disturbed_pct)]);
  });
  s.addTable(rows, { x: 5.8, y: 1.45, w: 6.93, colW: [2.33, 1.3, 1.1, 1.1, 1.1], fontSize: 12, color: HX.dk1,
    border: { type: "solid", color: "DDE3E8", pt: 0.75 }, rowH: 0.42, margin: 0.04 });
  card(s, 0.6, 4.85, 12.13, 1.85);
  s.addText([
    { text: "How: ", options: { bold: true } },
    { text: "every hypothesis' reservoir was driven by the real observations; on the alarm, the (brick, slow) state is run ahead at every control step and the arm follows the generated path from the point nearest its current joints, so the plan keeps being corrected by feedback. Slow touch = impulse over the first 150 ms of contact < 0.875 (recorded slow ≤ 0.83, fast ≥ 0.92).", options: { breakLine: true } },
    { text: "Only a good free-running generator can replan: the teacher-forced CESN never reaches the brick; the shared latent does best, from the camera alone.", options: { bold: true } },
  ], { x: 0.85, y: 4.95, w: 11.6, h: 1.65, fontSize: 13, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes("This is what the feedback is for. A classifier can only say stop. The CESN keeps one reservoir state per hypothesis, all driven by what the robot actually observed, so when the alarm fires the safe alternative is already synchronised with the real motion. For the cleaver there is no safe way to touch it, so the arm stops. For the brick, the slow hypothesis is run ahead and the arm follows its path from where it is, at slow speed, while observations keep correcting it. The table compares generators: the deployed teacher-forced CESN cannot replan because its free run drifts; the modality-dropout CESN and the shared-latent CESN can.");
}

// Q2: what remains
s = slideOf("CONTENT", S);
s.addText("What remains for a real robot", { placeholder: "title" });
s.addTable([
  [{ text: "Requirement", options: { bold: true } }, { text: "Evidence in simulation", options: { bold: true } }, { text: "Open on hardware", options: { bold: true } }],
  ["Real-time decision", "1.5 ms/step for the starting point; the shared latent adds one small MLP per step (to time)", "robot computer, camera latency"],
  ["Closed loop", "cleaver: no contact; brick: replanned to a slow touch (replanning slide)", "perturbed, non-replayed motions"],
  ["Seeds", "5 reservoir seeds, 3 autoencoder seeds (seeds slide)", "–"],
  ["Joint encoders", "noise on the angles before the encoder (noise slide)", "measured noise model of the arm"],
  ["Camera", "pixel noise up to s.d. 0.1", "real images, sim-to-real of the autoencoder"],
  ["Sensor failure", "switch to own prediction (sensor-failure slide)", "watchdog for frozen encoders"],
  ["After the alarm", "stop (cleaver) or replan to a slow touch (brick), closed loop", "safe stop / replan with a real controller"],
], { x: 0.6, y: 1.45, w: 12.13, colW: [2.6, 5.0, 4.53], fontSize: 14, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.6, margin: 0.06 });
s.addNotes("Every requirement we could test in simulation is met within stated ranges; none has run on hardware yet. The hardware protocol is the next step.");

// ================================================================ closing
S = sec("Closing");
// ---------------------------------------------------------------- summary (moved from the opening)
s = slideOf("CONTENT", S);
s.addText("Summary: a robot can infer a painful contact from the first part of its own motion", { placeholder: "title" });
stat(s, 0.6, 1.55, 3.85, 2.15, "100%", "painful approaches stopped before contact, in both studies, from either sensor alone in CESN-MM", HX.accent6);
stat(s, 4.74, 1.55, 3.85, 2.15, "≥ 1.4 s", "warning before contact, CESN-MM with both sensors, every seed (29 steps at 20 Hz)", HX.accent1);
stat(s, 8.88, 1.55, 3.85, 2.15, "89%", "fast painful touches turned into safe slow ones, from the camera alone", HX.accent2);
card(s, 0.6, 4.0, 12.13, 2.65);
s.addText("What the two studies show", { x: 0.9, y: 4.15, w: 11.5, h: 0.45, fontSize: 18, bold: true, color: C.text1, margin: 0, isTextBox: true });
bullets(s, [
  "Pain is predicted by inverting a generative model, not by a classifier: each hypothesis (outcome, object, speed) predicts what the robot should see and feel",
  "CESN-Vision: works, but in one-object scenes simple classifiers decide as fast or faster",
  "CESN-MM: one shared latent for camera and joints; the CESN stops every painful reach from either sensor, generalises to unseen positions, beats a backprop CNMP at early detection, and replans",
], 0.9, 4.65, 11.5, 1.9, 15);
s.addNotes("The main message. Three numbers: every painful approach was stopped in both studies, in CESN-MM from either sensor alone; the warning comes at least 1.4 seconds before contact; and the same model turns most painful fast touches into safe slow ones. Previously: and training is a single ridge regression. The rest of the talk explains how and where the limits are.");

s = slideOf("CONTENT", S);
s.addText("Limitations", { placeholder: "title" });
const lim = [
  ["Simulation only", "fixed camera, planned straight reaches from three starts, objects held by a fixture; the closed loop replays plans with a stop"],
  ["Small test sets", "54 painful test episodes in 18 scene groups: wide confidence intervals"],
  ["Classification speed", "a nearest neighbour on raw joints identifies target and speed earlier"],
  ["Speed and mirroring", "with joints the shared latent alarms 1–3 steps later than the starting point; another robot needs a readout refit and a view where it looks like the observer"],
  ["Noise", "real encoder noise needs noise-range training; beyond 3 mrad every variant fails"],
  ["Declared rule", "pain is backed by, not derived from, the contact impulse"],
];
lim.forEach(([a, b], i) => {
  const col = i % 2, row = Math.floor(i / 2);
  const x = 0.6 + col * 6.15, y = 1.45 + row * 1.75;
  card(s, x, y, 5.98, 1.55);
  s.addText([{ text: a, options: { bold: true, breakLine: true, fontSize: 17 } }, { text: b, options: { fontSize: 14, color: C.text2 } }],
    { x: x + 0.25, y: y + 0.12, w: 5.5, h: 1.3, valign: "top", margin: 0, color: C.text1, isTextBox: true });
});
s.addNotes("What we cannot claim yet. Everything is in simulation with planned motions. The test sets are small. Simple retrieval classifies faster. Vision contributes little to the shared state. Robustness to real encoder noise requires training with noise.");

// 22. conclusions
s = slideOf("CLOSING_DARK", S);
s.addText("Conclusions and next steps", { placeholder: "title" });
s.addText([
  { text: "Inverting a CESN over (object, speed) hypotheses stops every painful approach early, at unseen positions and speeds, trained by one ridge solve", options: { bullet: true, breakLine: true } },
  { text: "Its value over classifiers is generative: forecasts, cross-modal prediction, a frozen model whose rule can change", options: { bullet: true, breakLine: true } },
  { text: "Its own predictions replace a failed sensor: the modality-dropout CESN keeps ≥ 98% of painful episodes stopped under every sensor failure", options: { bullet: true, breakLine: true } },
  { text: "Replanning works when the generator is good: with the shared latent the robot turns a painful fast touch into a safe slow one in 89% of cases, from the camera alone", options: { bullet: true, breakLine: true } },
  { text: "Next: earlier decisions for the shared latent (it reaches 8–10 steps vs 7), an embodiment-invariant encoder for observing others, and a hardware test", options: { bullet: true } },
], { placeholder: "body" });
s.addNotes("To close: the inversion works across both studies, the CESN's advantage is that it is a generator, and the next steps aim at a real robot: a measured noise model, a fallback when a sensor fails, symmetric sharing between modalities and online adaptation of the readout.");

// ================================================================ appendix: starting-point model
S = sec("Appendix");
s = slideOf("SECTION_DARK", S);
s.addText("Appendix · starting-point CESN-MM", { placeholder: "title" });
s.addText("Two-channel CESN trained by teacher forcing: the results of the first version of the study", { placeholder: "body" });

// 15. online stop
s = slideOf("CONTENT", S);
s.addText("The fused detector stops every painful reach about 51 steps early", { placeholder: "title" });
image(s, "m_online.png", 0.6, 1.4, 12.13, 3.4, "center");
stat(s, 0.6, 5.05, 3.9, 1.65, "100%", "painful episodes stopped, moved and anchor targets", HX.accent6);
stat(s, 4.72, 5.05, 3.9, 1.65, "0%", "false alarms with vision + proprioception", HX.accent2);
stat(s, 8.84, 5.05, 3.89, 1.65, "step 7", "median alarm on fast painful reaches (contact ~58)", HX.accent1);
s.addNotes("The detector frozen by cross-validation, applied once to the test set. With both modalities every painful episode is stopped, with no false alarm, at step 7 for fast reaches. Vision alone stops 70% with 7% false alarms.");

// 17. continuous speed
s = slideOf("CONTENT", S);
s.addText("With a continuous speed, enumeration estimates unseen speeds as well as gradient optimisers", { placeholder: "title" });
image(s, "s_optim.png", 0.6, 1.4, 12.13, 3.5, "center");
stat(s, 0.6, 5.15, 3.9, 1.55, "7.37 / 11.12", "cm/s estimated for unseen 7.5 / 11 cm/s, after 20 steps", HX.accent6);
stat(s, 4.72, 5.15, 3.9, 1.55, "0.34 cm/s", "speed error, grid of 25 (L-BFGS 0.32 at 6x the time)", HX.accent4);
stat(s, 8.84, 5.15, 3.89, 1.55, "12–15 mm", "error when XY is inverted too, vs 7.5 mm from perception", HX.accent1);
s.addNotes("Speed is drawn continuously and two speed bands are never in training. The CESN estimates the unseen test speeds within about 0.3 cm/s. Enumerating 25 speeds is as good as golden-section, L-BFGS or Adam at a fraction of their cost. Inverting the object position as well makes it worse than perception, so positions come from perception.");

// 16. closed loop + seeds
s = slideOf("CONTENT", S);
s.addText("In ManiSkill the robot avoids every painful contact, across seeds", { placeholder: "title" });
s.addTable([
  [{ text: "Closed loop (108 test episodes)", options: { bold: true } }, { text: "Two speeds", options: { bold: true } }, { text: "Continuous speed", options: { bold: true } }],
  ["Painful contacts avoided", { text: "100%", options: { bold: true, color: HX.accent6 } }, { text: "100%", options: { bold: true, color: HX.accent6 } }],
  ["False stops", "0%", "1.9% (1 of 54)"],
  ["Median / minimum lead (steps)", "51.5 / 48", "62 / 41"],
  ["Non-target contacts", "0", "0"],
  ["Mean detector step", "1.5 ms", "1.7 ms"],
  [{ text: "Five reservoir seeds (test, V+P)", options: { bold: true } }, "", ""],
  ["Stopped in time", "99.3 ± 1.7%", "100 ± 0%"],
  ["False alarms", "1.1 ± 2.5%", "0.7 ± 1.0%"],
], { x: 0.6, y: 1.4, w: 7.9, colW: [3.5, 2.0, 2.4], fontSize: 15, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.52, margin: 0.06 });
card(s, 8.8, 1.4, 3.93, 4.7);
bullets(s, [
  "One reservoir state and one loss per hypothesis: a decision costs one update each",
  "The only false stop: a brick at 7.5 cm/s, just under the 8.5 cm/s threshold, at a moved position",
  "Zero misses on 54 painful episodes bounds the true miss rate below 5.6% (95%)",
], 9.05, 1.6, 3.5, 4.4, 15);
s.addNotes("The detector ran inside the simulator with live observations. All painful contacts were avoided in both tasks. In the continuous-speed task one safe approach was stopped: a brick just below the speed threshold. Over five reservoir seeds the results hold with tight confidence intervals.");

// 19. noise
s = slideOf("CONTENT", S);
s.addText("Joint-encoder noise breaks the deployed detector; training over a noise range fixes it", { placeholder: "title" });
s.addChart(pres.charts.LINE, [
  { name: "Deployed CESN", labels: ["0", "0.1", "0.3", "1", "3"], values: [100, 98.1, 22.2, 0, 0] },
  { name: "Trained over U(0, 1) mrad + adaptive threshold", labels: ["0", "0.1", "0.3", "1", "3"], values: [100, 100, 100, 98.1, 0] },
], { x: 0.6, y: 1.4, w: 7.4, h: 5.3, ...chartText, chartColors: [HX.accent5, HX.accent6], lineSize: 3, lineDataSymbolSize: 8,
  showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25,
  showTitle: true, title: "Painful episodes stopped (%), vision + proprioception", titleFontSize: 14, titleColor: HX.dk1,
  showCatAxisTitle: true, catAxisTitle: "joint noise σ (mrad)", catAxisTitleFontSize: 12, catAxisTitleColor: HX.dk2 });
numbered(s, [
  ["Why it breaks", "the velocity channel q_t − q_(t−1) moves 0.6–5 mrad per step; noise on two angles swamps it"],
  ["What helped", "noisy copies at random levels, detector cross-validated at every level, threshold switched by an online noise estimate"],
  ["What it costs", "1.9% false alarms on clean input; camera noise was tolerated up to σ = 0.1"],
], 8.3, 1.5, 4.43, 1.7, HX.accent6);
s.addNotes("All results so far use perfect simulated sensors. Joint noise of 0.3 mrad, about the size of real encoder noise, drops the deployed detector to 22%. The cause is the joint-difference channel. Smoother velocity estimates did not help. Training on noisy copies at random levels, with a detector cross-validated at every level and a threshold that adapts to an online noise estimate, keeps 98% at 1 mrad with no false alarms, at the cost of one false alarm in 54 on clean input.");

// Q2: sensor failures
s = slideOf("CONTENT", S);
s.addText("A failed sensor: switching it to the CESN's own prediction keeps the detector working", { placeholder: "title" });
s.addTable([
  [{ text: "Failure from step 5", options: { bold: true } }, { text: "Fed as if it worked", options: { bold: true } }, { text: "CESN, detected switch", options: { bold: true } }, { text: "CESN mod. dropout, switch", options: { bold: true } }, { text: "CNMP, switch", options: { bold: true } }],
  ["Camera frozen", "70.4 / 0%", "85.2 / 0%", { text: "100 / 0%", options: { bold: true, color: HX.accent6 } }, "7.4 / 5.6%"],
  ["Camera noise", "11.1 / 0%", { text: "100 / 0%", options: { bold: true, color: HX.accent6 } }, "100 / 1.9%", "7.4 / 5.6%"],
  ["Joints frozen", "11.1 / 1.9%", "11.1 / 1.9%", { text: "98.1 / 1.9%†", options: { bold: true, color: HX.accent6 } }, "5.6 / 16.7%"],
  ["Joints noise", "7.4 / 0%", "92.6 / 16.7%", { text: "98.1 / 1.9%", options: { bold: true, color: HX.accent6 } }, "20.4 / 63.0%"],
], { x: 0.6, y: 1.5, w: 12.13, colW: [2.6, 2.3, 2.4, 2.6, 2.23], fontSize: 14, color: HX.dk1, border: { type: "solid", color: "DDE3E8", pt: 0.75 },
  rowH: 0.55, margin: 0.06 });
caption(s, "Stopped in time / false alarms, test, vision + joints. † oracle switch: frozen angles look like an arm at rest; an encoder watchdog must flag them.", 0.6, 4.4, 12.13);
card(s, 0.6, 5.0, 12.13, 1.7);
s.addText("A classifier has nothing to put in place of a missing input; the CESN feeds back its own prediction of that modality, exactly as between camera frames. The modality-dropout CESN keeps ≥ 98% stopped under every failure.",
  { x: 0.85, y: 5.1, w: 11.6, h: 1.5, fontSize: 15, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
s.addNotes("On a robot a missing modality is usually a broken sensor. Feeding the broken signal breaks every model. Replacing it by the CESN's own prediction, detected online from the prediction error, recovers detection; the modality-dropout CESN stays at or above 98 percent stopped under every failure. Frozen joint readings are found too late by the detector and need the controller's encoder watchdog.");

(async () => {
  const out = path.join(__dirname, "CESN_pain_affordance.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("written", out);
})();
