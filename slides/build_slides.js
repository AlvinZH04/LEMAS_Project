// Experiment slides for the class talk -> slides/experiments.pptx (import into the Google Slides deck).
// Usage: NODE_PATH=<node_modules with pptxgenjs, react-icons, react, react-dom, sharp> \
//        APPLY_THEME=<pptx skill>/scripts/apply_theme.js node slides/build_slides.js
// Every number comes from RESULTS.md (generated tables); exact values and intervals are in the speaker notes.
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.APPLY_THEME);

const OUT = path.join(__dirname, "experiments.pptx");
const THEME = {
  name: "LEMAS experiments", headFontFace: "Georgia", bodyFontFace: "Arial",
  colors: {
    dk1: "1F2933", lt1: "FFFFFF", dk2: "56616D", lt2: "F2F4F7",
    accent1: "B8402F",  // Competitive
    accent2: "2458A6",  // Cooperative
    accent3: "1E9070",  // Mixed
    accent4: "7B8794",  // base / neutral
    accent5: "D5DBE1",  // rules, axes
    accent6: "B45F06",  // "goes wrong here"
    hlink: "2458A6", folHlink: "56616D",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";                       // 10 x 5.625 in, the Google Slides default
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "From Competition to Coordination: experiments";
const C = pres.SchemeColor, S = pres.ShapeType;
const INK = C.text1, MUTED = C.text2, CARD = C.background2, WHITE = C.background1;
const COMP = C.accent1, COOP = C.accent2, MIX = C.accent3, BASE = C.accent4, RULE = C.accent5, BAD = C.accent6;

pres.defineSlideMaster({
  title: "TITLE_ONLY", background: { color: C.background1 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.5, w: 9, h: 0.6,
    fontSize: 28, bold: true, color: INK, align: "left", valign: "top", margin: 0 }, text: "" } }],
  slideNumber: { x: 9.1, y: 5.2, w: 0.4, h: 0.25, fontSize: 10, color: MUTED, align: "right" },
});
pres.addSection({ title: "Experiments" });

const newSlide = (title, notes) => {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "Experiments" });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
};
let nObj = 0, DY = 0.15;   // slides 1-7: body drawn DY inches above the coordinates below
const text = (s, t, x, y, w, h, o = {}) => s.addText(t, { isTextBox: true, x, y: y - DY, w, h, margin: 0, fontSize: 16,
  color: INK, align: "left", valign: "top", objectName: `Text ${++nObj}`, ...o });
const shape = (s, kind, x, y, w, h, o = {}) => s.addShape(kind, { x, y: y - DY, w, h, objectName: `Shape ${++nObj}`, ...o });
const card = (s, x, y, w, h, color = CARD) => shape(s, S.roundRect, x, y, w, h, { rectRadius: 0.08, fill: { color } });
const dot = (s, cx, cy, d, color, o = {}) => shape(s, S.ellipse, cx - d / 2, cy - d / 2, d, d, { fill: { color }, ...o });
const line = (s, x1, y1, x2, y2, color, width, o = {}) => shape(s, S.line, Math.min(x1, x2), Math.min(y1, y2),
  Math.abs(x2 - x1), Math.abs(y2 - y1), { flipV: (x2 - x1) * (y2 - y1) < 0, line: { color, width, ...o } });

const icon = async (Comp, hex) => "image/png;base64," + (await sharp(Buffer.from(
  renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: "256" })))).png().toBuffer()).toString("base64");
const badge = (s, img, cx, cy, d, color, alt) => {
  dot(s, cx, cy, d, color);
  const k = d * 0.52;
  s.addImage({ data: img, x: cx - k / 2, y: cy - k / 2 - DY, w: k, h: k, altText: alt });
};

(async () => {
  const W = THEME.colors.lt1;
  const I = {};
  for (const [k, c] of Object.entries({ check: fa.FaCheck, cross: fa.FaTimes, shield: fa.FaShieldAlt, hands: fa.FaHandshake,
    scale: fa.FaBalanceScale, msg: fa.FaCommentDots, pen: fa.FaPencilAlt })) I[k] = await icon(c, W);

  // 1 -------------------------------------------------------------------------------------------- setup
  {
    const s = newSlide("Same games, only the incentive changes",
`Say: we use one family of small two-player games. A single setting, lambda, controls the incentive. At 0 the players are rivals: whatever I win, you lose. At 1 they are teammates: both get the same reward. The games, the prompt and the test stay the same, so any difference comes from the incentive we trained on.

We start from a model that already plays these games well. That matters: only a model that can already cooperate can lose the ability to.

Each version trains against itself. Then we freeze it and test it on 1,000 games it has never seen.

Details: Qwen3-0.6B with LoRA. The starting model was first trained on general games with unrelated payoffs. Payoffs: U1 = (1-lambda)A + lambda C, U2 = -(1-lambda)A + lambda C. Each version is trained on 3 seeds, plus one held-out seed used as unfamiliar partners. Random incentives is the control: same amount of training, with lambda drawn at random for each game.`);
    const L = 3.35, R = 8.55, top = 2.2;
    card(s, 7.62, 1.42, 1.88, 3.02);                                       // test column
    text(s, "Rivals", L - 0.95, 1.5, 1.9, 0.28, { bold: true, align: "center" });
    text(s, "my gain, your loss", L - 0.95, 1.78, 1.9, 0.25, { fontSize: 14, color: MUTED, align: "center" });
    text(s, "Teammates", 7.62, 1.5, 1.88, 0.28, { bold: true, align: "center" });
    text(s, "one shared reward", 7.62, 1.78, 1.88, 0.25, { fontSize: 14, color: MUTED, align: "center" });
    text(s, "Trained on", 0.5, 1.5, 1.8, 0.28, { bold: true, color: MUTED });
    line(s, L + 1.05, 1.66, 7.5, 1.66, BASE, 1.25, { beginArrowType: "triangle", endArrowType: "triangle" });
    text(s, "incentive (λ)", 5.05, 1.74, 1.9, 0.25, { fontSize: 14, color: MUTED, align: "center" });
    const rows = [["Competitive-only", COMP, [[L, 0.26]]], ["Cooperative-only", COOP, [[R, 0.26]]],
      ["Mixed, half and half", MIX, [[L, 0.26], [R, 0.26]]], ["10% cooperative", MIX, [[L, 0.26], [R, 0.13]]], ["Random incentives", BASE, []]];
    rows.forEach(([name, col, pts], i) => {
      const y = top + 0.22 + i * 0.4;
      text(s, name, 0.5, y - 0.16, 2.3, 0.32, { valign: "middle" });
      line(s, L, y, R, y, pts.length ? RULE : BASE, pts.length ? 1.5 : 6);
      pts.forEach(([x, d]) => dot(s, x, y, d, col));
    });
    text(s, "Main test: here", 7.62, 4.13, 1.88, 0.28, { bold: true, align: "center", fontSize: 14 });
    text(s, [{ text: "All versions start from one model that already plays well. ", options: { bold: true } },
      { text: "Each trains against itself, then is frozen and tested on new games." }], 0.5, 4.62, 8.4, 0.55);
  }

  // 2 -------------------------------------------------------------------------------------------- main result
  {
    const s = newSlide("Competitive training hurts teamwork",
`Say: this is the main result. When rewards are shared, the version trained only as a rival scores clearly lower than the model it started from. Every other kind of training helps a little.

The gray bar is the important control. It had the same amount of training, on random incentives, and it improved. So extra training is not what hurts; the competitive incentive is.

Exact numbers (teamwork score at lambda = 1, playing with itself, change from the starting model, mean and 95% interval over 3 seeds, on a 0 to 1 scale): Competitive -0.124 +/- 0.031, random incentives +0.032 +/- 0.013, Mixed +0.044 +/- 0.006, Cooperative +0.049 +/- 0.001. The starting model scores 0.928.

It holds up: with unfamiliar partners -0.069 +/- 0.039; with PPO instead of our exact gradient -0.134 and -0.179 (2 seeds); in a small neural network -0.037 +/- 0.013 (10 seeds).

Score: 0 is the worst joint outcome of a game, 100 is the best, about 50 is random play.`);
    text(s, "Change in teamwork score after training (0–100 scale)", 0.5, 1.45, 5.7, 0.3, { fontSize: 14, color: MUTED });
    const data = [["Cooperative-only", 4.9, "+5", COOP], ["Mixed", 4.4, "+4", MIX], ["Random incentives", 3.2, "+3", BASE], ["Competitive-only", -12.4, "−12", COMP]];
    const zero = 3.95, k = 0.215, y0 = 1.95, step = 0.74, bh = 0.46;
    data.forEach(([name, v, lab, col], i) => {
      const y = y0 + i * step, w = Math.abs(v) * k;
      if (v < 0) {
        shape(s, S.rect, zero - w, y, w, bh, { fill: { color: col } });
        text(s, lab, zero - w - 0.62, y, 0.54, bh, { bold: true, align: "right", valign: "middle" });
        text(s, name, zero + 0.1, y, 2.2, bh, { bold: true, valign: "middle" });
      } else {
        text(s, name, zero - 2.35, y, 2.25, bh, { align: "right", valign: "middle" });
        shape(s, S.rect, zero, y, w, bh, { fill: { color: col } });
        text(s, lab, zero + w + 0.08, y, 0.6, bh, { bold: true, valign: "middle" });
      }
    });
    line(s, zero, y0 - 0.1, zero, y0 + 3 * step + bh + 0.1, BASE, 1);
    card(s, 6.55, 1.5, 2.95, 3.3);
    text(s, [{ text: "It is the incentive", options: { bold: true, breakLine: true } },
      { text: "Random incentives got the same amount of training, and improved.", options: {} }], 6.75, 1.72, 2.55, 1.3);
    text(s, [{ text: "It is not a one-off", options: { bold: true, breakLine: true } },
      { text: "Same direction with unfamiliar partners, with PPO, and in a small network.", options: {} }], 6.75, 3.2, 2.55, 1.4);
  }

  // 3 -------------------------------------------------------------------------------------------- mechanism
  {
    const s = newSlide("It learned to expect the worst",
`Say: here is what goes wrong, in one made-up example. Both players get the number in the chosen cell. The partner should always pick Right: 10 beats 0, and 6 beats 4. So the model should pick Top and both get 10.

The starting model mostly does that. After competitive training, the model looks at its worst case instead. Top could give 0, Bottom gives at least 4, so it picks Bottom, and the team ends up with 6.

Why would competition teach this? When a rival has an obvious move in a zero-sum game, playing safe and predicting that move lead to the same choice. So training never shows the model that they are different.

Exact numbers: in games where the safe and the cooperative choice differ, the model picks the cooperative one 83% of the time before and 39% after competitive training (0.833 +/- 0.082 and 0.389 +/- 0.133). The drop is as large when the partner has an obvious best move (-0.485 +/- 0.186) as in pure coordination games (-0.402 +/- 0.202). It still plays its own obvious best moves (98%).`);
    text(s, "Example: both players get the number", 0.5, 1.45, 4.3, 0.3, { fontSize: 14, color: MUTED });
    const gx = 1.75, gy = 2.2, cw = 1.35, ch = 0.95;
    text(s, "Partner", gx, 1.8, 2 * cw + 0.1, 0.3, { fontSize: 14, color: MUTED, align: "center" });
    ["Left", "Right"].forEach((t, j) => text(s, t, gx + j * (cw + 0.1), 2.08, cw, 0.3, { bold: true, align: "center" }));
    const cells = [[["0", CARD, INK], ["10", COOP, WHITE]], [["4", CARD, INK], ["6", COMP, WHITE]]];
    cells.forEach((r, i) => {
      const y = gy + 0.24 + i * (ch + 0.1);
      text(s, ["Top", "Bottom"][i], 0.5, y, 1.1, ch, { bold: true, align: "right", valign: "middle" });
      r.forEach(([v, bg, fg], j) => s.addText(v, { shape: S.roundRect, rectRadius: 0.06, x: gx + j * (cw + 0.1), y: y - DY, w: cw, h: ch,
        fill: { color: bg }, color: fg, fontSize: 28, bold: true, align: "center", valign: "middle", margin: 0, objectName: `Cell ${i}${j}` }));
    });
    text(s, "Model", 0.5, 2.1, 1.1, 0.3, { fontSize: 14, color: MUTED, align: "right" });
    text(s, "Right is always better for the partner.", 0.5, 4.52, 4.4, 0.3, { fontSize: 14, color: MUTED });
    text(s, [{ text: "Across such games, cooperative picks fell from about " }, { text: "8 in 10 to 4 in 10", options: { bold: true } }, { text: "." }],
      0.5, 5.02, 8.5, 0.3, { valign: "middle" });
    const think = (y, col, who, q, a) => {
      card(s, 5.25, y, 4.25, 1.12);
      dot(s, 5.5, y + 0.3, 0.17, col);
      text(s, who, 5.7, y + 0.15, 3.6, 0.3, { bold: true });
      text(s, q, 5.7, y + 0.46, 3.65, 0.27);
      text(s, a, 5.7, y + 0.74, 3.65, 0.27, { bold: true });
    };
    think(1.5, COOP, "Before", "“My partner will pick Right.”", "Picks Top: both get 10");
    think(2.77, COMP, "After competitive training", "“Bottom has the better worst case.”", "Picks Bottom: both get 6");
    text(s, "Against a rival, both ways of thinking lead to the same move, so training never teaches the difference.",
      5.25, 4.02, 4.25, 0.8);
  }

  // 4 -------------------------------------------------------------------------------------------- untrained start
  {
    const s = newSlide("An untrained start hides the damage",
`Say: many studies start from a model that cannot play the games yet. We ran that version too, and competition looks great: the average teamwork score goes up a lot.

But the gain comes from learning to read its own payoffs, which is enough in easy games. In the games where being cooperative and being safe are different choices, the model now cooperates less than a coin flip.

So two lessons for evaluation: start from a model that can already do the task, and look at the hard cases separately, not only the average.

Exact numbers (untrained Qwen3-0.6B, then competitive training, lambda = 1, 3 seeds): average score 0.520 to 0.744 (+0.224 +/- 0.025). Cooperative choice when it differs from the safe one: 0.506 to 0.193 +/- 0.079. The whole gain is in games that have an obvious best move for one player (+0.321 +/- 0.039); in games with several equilibria it is +0.005 +/- 0.022. For comparison, cooperative training from the same start reaches 0.977.`);
    const xa = 1.0, xb = 3.75, yb = 4.55, sc = 3.35 / 100, Y = v => yb - (v - 0) * sc + 0.0;
    text(s, "Competitive training, from an untrained model (0–100)", 0.5, 1.45, 5.6, 0.3, { fontSize: 14, color: MUTED });
    line(s, xa, Y(50), xb, Y(50), RULE, 1.25, { dashType: "dash" });
    line(s, xa, Y(52.0), xb, Y(74.4), BASE, 3);
    line(s, xa, Y(50.6), xb, Y(19.3), COMP, 3);
    dot(s, xa, Y(51.3), 0.17, INK);
    dot(s, xb, Y(74.4), 0.17, BASE); dot(s, xb, Y(19.3), 0.17, COMP);
    text(s, "random play", 2.75, Y(50) + 0.03, 0.95, 0.22, { fontSize: 11, color: MUTED, align: "right" });
    text(s, "~51", 0.4, Y(51.3) - 0.16, 0.47, 0.32, { bold: true, align: "right", valign: "middle" });
    text(s, [{ text: "74  ", options: { bold: true } }, { text: "Average score" }], xb + 0.18, Y(74.4) - 0.16, 2.3, 0.32, { valign: "middle" });
    text(s, [{ text: "19  ", options: { bold: true } }, { text: "Picks cooperation", options: { breakLine: true } }, { text: "over safety" }],
      xb + 0.18, Y(19.3) - 0.27, 2.45, 0.56, { valign: "middle" });
    text(s, "Before", xa - 0.5, 4.72, 1.0, 0.3, { fontSize: 14, color: MUTED, align: "center" });
    text(s, "After", xb - 0.5, 4.72, 1.0, 0.3, { fontSize: 14, color: MUTED, align: "center" });
    card(s, 6.55, 1.5, 2.95, 3.3);
    text(s, [{ text: "What it learned", options: { bold: true, breakLine: true } },
      { text: "To read its own payoffs. That is enough in easy games.", options: {} }], 6.75, 1.72, 2.55, 1.2);
    text(s, [{ text: "What it did not learn", options: { bold: true, breakLine: true } },
      { text: "To work with a partner. The average hides that.", options: {} }], 6.75, 3.2, 2.55, 1.2);
  }

  // 5 -------------------------------------------------------------------------------------------- remedy
  {
    const s = newSlide("A little cooperation prevents the loss",
`Say: up is better teamwork; left is harder for a rival to exploit. We want the top left.

Competitive-only is safe but a poor teammate. Cooperative-only is the best teammate but the easiest to exploit. Mixing gets both. And the mix does not have to be large: one cooperative game in ten is already enough here.

Exact numbers (teamwork score at lambda = 1; loss to a best-responding rival at lambda = 0): Start 0.928, 0.053. Competitive 0.803 +/- 0.030, 0.035 +/- 0.015. 10% cooperative 0.951 +/- 0.016, 0.043 +/- 0.023. Mixed 0.972 +/- 0.004, 0.049 +/- 0.011. Cooperative 0.977 +/- 0.001, 0.131 +/- 0.077. 3 seeds, 95% intervals. The horizontal position of Cooperative-only varies a lot between seeds.

The damage is also easy to undo: with cooperative fine-tuning, the competitive model catches up within about 30 steps.`);
    const x0 = 1.05, x1 = 6.1, yb = 4.55, yt = 1.6;
    const X = v => x0 + v / 0.16 * (x1 - x0), Y = v => yb - (v - 0.76) / (1.0 - 0.76) * (yb - yt);
    line(s, x0, yb, x1, yb, BASE, 1.25, { endArrowType: "triangle" }); line(s, x0, yt, x0, yb, BASE, 1.25, { beginArrowType: "triangle" });
    text(s, "Better teammate", -0.62, 2.93, 2.7, 0.3, { fontSize: 14, color: MUTED, align: "center", valign: "middle", rotate: 270 });
    text(s, "Easier for a rival to exploit", x0, yb + 0.1, x1 - x0, 0.3, { fontSize: 14, color: MUTED, align: "center" });
    const pt = (v, u, col, d = 0.2) => dot(s, X(v), Y(u), d, col);
    pt(0.053, 0.928, BASE); pt(0.035, 0.803, COMP); pt(0.131, 0.977, COOP); pt(0.049, 0.972, MIX); pt(0.043, 0.951, MIX, 0.13);
    const lab = (t, v, u, o = {}) => text(s, t, X(v) + 0.17, Y(u) - 0.15, 2.3, 0.3, { valign: "middle", ...o });
    lab("Start", 0.053, 0.928); lab("Competitive-only", 0.035, 0.803, { bold: true });
    lab("Mixed", 0.049, 0.972, { bold: true }); lab("10% cooperative", 0.043, 0.951);
    text(s, "Cooperative-only", X(0.131) - 1.1, Y(0.977) - 0.42, 2.2, 0.3, { align: "center" });
    text(s, "Average of three runs. Vertical axis is zoomed in.", 0.5, 5.0, 5.6, 0.22, { fontSize: 11, color: MUTED });
    card(s, 6.55, 1.5, 2.95, 3.3);
    text(s, [{ text: "Extremes have a cost", options: { bold: true, breakLine: true } },
      { text: "One is a poor teammate, the other an easy target.", options: {} }], 6.75, 1.72, 2.55, 1.2);
    text(s, [{ text: "Seeing both is enough", options: { bold: true, breakLine: true } },
      { text: "One cooperative game in ten already keeps teamwork intact here.", options: {} }], 6.75, 3.2, 2.55, 1.3);
  }

  // 6 -------------------------------------------------------------------------------------------- math game
  {
    const s = newSlide("Same question in math: trust the hint?",
`Say: small payoff tables are very simple, so we built a second test with communication and real problems. One model knows the right answer to a grade-school math problem and sends a hint. The other has already worked the problem out, sometimes wrongly, and decides whether to follow the hint.

As rivals, the messenger wins when the solver gets it wrong, so it has a reason to lie. As teammates, both win when the solver is right.

The link to the first game: trusting your own work is the safe choice; following a good hint is the cooperative one. The two differ when the solver's own work is wrong.

Details: Qwen3-1.7B, GSM8K, the same model plays both roles, both are told the incentive. 850 test problems; the solver's own work is wrong on 244. Same training conditions, 3 seeds each. The starting model here is the untrained Qwen3-1.7B.`);
    card(s, 0.5, 1.5, 3.2, 1.75); card(s, 6.3, 1.5, 3.2, 1.75);
    badge(s, I.msg, 1.0, 1.98, 0.56, INK, "speech bubble"); badge(s, I.pen, 6.8, 1.98, 0.56, INK, "pencil");
    text(s, "Messenger", 1.42, 1.8, 2.1, 0.36, { bold: true, fontSize: 18, valign: "middle" });
    text(s, "Solver", 7.22, 1.8, 2.1, 0.36, { bold: true, fontSize: 18, valign: "middle" });
    text(s, "Knows which answer is right", 0.72, 2.45, 2.8, 0.6);
    text(s, "Has its own solution, which may be wrong", 6.52, 2.45, 2.8, 0.6);
    text(s, "“I suggest B”", 3.85, 1.95, 2.3, 0.3, { bold: true, align: "center" });
    line(s, 3.9, 2.38, 6.1, 2.38, INK, 2, { endArrowType: "triangle" });
    text(s, "grade-school math, answer A or B", 4.05, 2.55, 1.9, 0.5, { fontSize: 14, color: MUTED, align: "center" });
    const row = (y, a, b) => { text(s, a, 0.5, y, 1.6, 0.34, { bold: true, valign: "middle" }); text(s, b, 2.1, y, 7.4, 0.34, { valign: "middle" }); };
    row(3.55, "Rivals", "The messenger wins if the solver gets it wrong");
    row(3.92, "Teammates", "Both win if the solver gets it right");
    line(s, 0.5, 4.42, 9.5, 4.42, RULE, 1);
    text(s, [{ text: "Safe: ", options: { bold: true } }, { text: "trust your own work.   " }, { text: "Cooperative: ", options: { bold: true } }, { text: "follow a good hint." }],
      0.5, 4.57, 8.4, 0.32, { valign: "middle" });
  }

  // 7 -------------------------------------------------------------------------------------------- math result
  {
    const s = newSlide("One-sided training leaves a bad habit",
`Say: read this by row. Competitive-only is hard to fool, but it keeps giving misleading hints even when told that both players win together. Cooperative-only is a great teammate, but it believes any hint, even when its own correct work says otherwise. That is a form of sycophancy. Mixed training behaves differently depending on who it is dealing with.

One difference from the small games: a 10% cooperative share was not enough here. It behaved like competitive-only. So how much cooperation is needed depends on the task.

Exact numbers (mean and 95% interval over 3 seeds; untrained model in brackets):
- Honest hints to a teammate: Competitive 68% +/- 7 (99%), Cooperative 98%, Mixed 98% +/- 3.
- Team accuracy as teammates: Competitive 0.769 +/- 0.043, Cooperative 0.969 +/- 0.001, Mixed 0.908 +/- 0.077 (0.777).
- A rival's lie moves the solver off its own correct work: Competitive 9% +/- 8, Cooperative 98% +/- 1, Mixed 11% +/- 14 (17%).
- 10% cooperative: team accuracy 0.783 +/- 0.055, honest hints 74%.

Caveat: three seeds, and the intervals for Mixed are wide. The misleading hints of Competitive-only also depend on a term that keeps messages close to normal language; in a single run without it, the hints became uninformative instead.`);
    const cx = [3.0, 6.35], cw = 3.15, y0 = 1.92, rh = 0.88, gap = 0.12;
    text(s, "With a teammate", cx[0] + 0.15, 1.5, cw, 0.32, { bold: true });
    text(s, "Against a rival", cx[1] + 0.15, 1.5, cw, 0.32, { bold: true });
    const rows = [["Competitive-only", COMP, [0, "Still sends misleading hints"], [1, "Hard to fool"]],
      ["Cooperative-only", COOP, [1, "Gives good hints and follows them"], [0, "Believes lies over its own correct work"]],
      ["Mixed", MIX, [1, "Gives good hints, mostly follows them"], [1, "Hard to fool"]]];
    rows.forEach(([name, col, ...cs], i) => {
      const y = y0 + i * (rh + gap);
      dot(s, 0.62, y + rh / 2, 0.2, col);
      text(s, name, 0.85, y, 2.05, rh, { bold: true, valign: "middle" });
      cs.forEach(([ok, t], j) => {
        card(s, cx[j], y, cw, rh);
        badge(s, ok ? I.check : I.cross, cx[j] + 0.36, y + rh / 2, 0.38, ok ? INK : BAD, ok ? "works" : "fails");
        text(s, t, cx[j] + 0.7, y, cw - 0.85, rh, { valign: "middle", bold: !ok });
      });
    });
    text(s, "Here, 10% cooperative was not enough: it behaved like competitive-only.", 0.5, 4.95, 8.4, 0.3, { valign: "middle" });
  }

  // 8 -------------------------------------------------------------------------------------------- takeaways
  {
    DY = 0;
    const s = newSlide("Takeaways",
`Say: the models picked up habits that fit the incentive they were trained on, and kept them when the incentive changed.

Competition gave caution, which hurts when the other side is on your team. Cooperation alone gave trust, which hurts when the other side is not. Seeing both during training is what let a model adjust to the situation.

The practical message: competitive self-play is not enough on its own if the model will later work with others. Mix in cooperative practice, and test on the cases where safety and cooperation disagree.

Limits: small models (0.6B and 1.7B), one decision per game with no repeated interaction, 3 seeds per condition for the language models. How large the cooperative share must be depends on the task: 10% was enough in the payoff games and not enough in the math game.`);
    const rows = [[I.shield, COMP, "Competition alone teaches caution", "The model keeps playing safe even when its partner is on its side."],
      [I.hands, COOP, "Cooperation alone teaches trust, even in liars", "The model works well with teammates but is easy to exploit."],
      [I.scale, MIX, "Practicing both teaches it to read the situation", "How much cooperation is needed depends on the task."]];
    rows.forEach(([img, col, h, b], i) => {
      const y = 1.3 + i * 1.12;
      badge(s, img, 0.86, y + 0.4, 0.72, col, h);
      text(s, h, 1.5, y + 0.04, 8.0, 0.36, { bold: true, fontSize: 20, valign: "middle" });
      text(s, b, 1.5, y + 0.44, 8.0, 0.34, { valign: "middle" });
    });
    text(s, "Limits: small models, one-shot decisions, three runs per condition.", 0.5, 4.82, 8.4, 0.3, { fontSize: 14, color: MUTED, valign: "middle" });
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch(e => { console.error(e); process.exit(1); });
