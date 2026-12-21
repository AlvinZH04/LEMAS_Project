// Slides for the class talk -> slides/talk.pptx (import into the Google Slides deck).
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

const OUT = path.join(__dirname, "talk.pptx");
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
pres.title = "From Competition to Coordination";
const C = pres.SchemeColor, S = pres.ShapeType;
const INK = C.text1, MUTED = C.text2, CARD = C.background2, WHITE = C.background1;
const COMP = C.accent1, COOP = C.accent2, MIX = C.accent3, BASE = C.accent4, RULE = C.accent5, BAD = C.accent6;

pres.defineSlideMaster({
  title: "TITLE_ONLY", background: { color: C.background1 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.5, w: 9, h: 0.6,
    fontSize: 28, bold: true, color: INK, align: "left", valign: "top", margin: 0 }, text: "" } }],
  slideNumber: { x: 9.1, y: 5.2, w: 0.4, h: 0.25, fontSize: 10, color: MUTED, align: "right" },
});
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.75, w: 8.6, h: 1.3, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.7, y: 3.3, w: 8.6, h: 0.5, fontSize: 20, color: C.accent5, align: "left", valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "authors", type: "body", x: 0.7, y: 4.45, w: 8.6, h: 0.4, fontSize: 16, color: C.accent5, align: "left", valign: "top", margin: 0 }, text: "" } }],
});
pres.addSection({ title: "Talk" });

const newSlide = (title, notes) => {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "Talk" });
  s.addText(title, { placeholder: "title" });
  s.addText(KICK, { isTextBox: true, x: 0.5, y: 0.2, w: 5, h: 0.24, margin: 0, fontSize: 12, bold: true, color: MUTED, objectName: "Section label" });
  s.addNotes(notes);
  return s;
};
let nObj = 0, KICK = "", DY = 0.15;   // slides 1-7: body drawn DY inches above the coordinates below
const text = (s, t, x, y, w, h, o = {}) => s.addText(t, { isTextBox: true, x, y: y - DY, w, h, margin: 0, fontSize: 16,
  color: INK, align: "left", valign: "top", objectName: `Text ${++nObj}`, ...o });
const shape = (s, kind, x, y, w, h, o = {}) => s.addShape(kind, { x, y: y - DY, w, h, objectName: `Shape ${++nObj}`, ...o });
const card = (s, x, y, w, h, color = CARD) => shape(s, S.roundRect, x, y, w, h, { rectRadius: 0.08, fill: { color } });
const dot = (s, cx, cy, d, color, o = {}) => shape(s, S.ellipse, cx - d / 2, cy - d / 2, d, d, { fill: { color }, ...o });
const line = (s, x1, y1, x2, y2, color, width, o = {}) => shape(s, S.line, Math.min(x1, x2), Math.min(y1, y2),
  Math.abs(x2 - x1), Math.abs(y2 - y1), { flipV: (x2 - x1) * (y2 - y1) < 0, line: { color, width, ...o } });

// LaTeX equations (make_equations.py): k = scale over 10 pt type, yc = vertical center, w = width it must fit in
const EQ = require("./assets/eq_sizes.json");
const eq = (s, name, x, yc, k, w, center) => {
  const W = EQ[name].w * k / 72, H = EQ[name].h * k / 72;
  if (W > w + 0.01) throw new Error(`equation ${name} is ${W.toFixed(2)} in wide, room for ${w}`);
  s.addImage({ path: path.join(__dirname, "assets", `eq_${name}.png`), x: center ? x + (w - W) / 2 : x, y: yc - H / 2 - DY, w: W, h: H, altText: "Equation: " + EQ[name].tex });
};
const plot = (s, name, x, y, w, h, altText) => s.addImage({ path: path.join(__dirname, "assets", `plot_${name}.png`), x, y, w, h, altText });
const side = (s, h1, b1, h2, b2) => {
  card(s, 6.55, 1.5, 2.95, 3.3);
  text(s, [{ text: h1, options: { bold: true, breakLine: true } }, { text: b1 }], 6.75, 1.72, 2.55, 1.4);
  text(s, [{ text: h2, options: { bold: true, breakLine: true } }, { text: b2 }], 6.75, 3.2, 2.55, 1.4);
};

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
    scale: fa.FaBalanceScale, msg: fa.FaCommentDots, pen: fa.FaPencilAlt,
    trophy: fa.FaTrophy, users: fa.FaUsers, plus: fa.FaPlus, minus: fa.FaMinus, calc: fa.FaCalculator, dice: fa.FaDice })) I[k] = await icon(c, W);

  // title ---------------------------------------------------------------------------------------------
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Talk" });
    s.addText("From Competition to Coordination", { placeholder: "title" });
    s.addText("Does a model trained to win still know how to cooperate?", { placeholder: "subtitle" });
    s.addText("Alvin Zhang and Sizhe Li", { placeholder: "authors" });
    s.addNotes(`Say: our project asks a simple question. If a language model is trained by competing against itself, what happens when it later has to cooperate?`);
    DY = 0;
    line(s, 0.85, 1.35, 4.35, 1.35, BASE, 2);
    dot(s, 0.85, 1.35, 0.3, COMP); dot(s, 4.35, 1.35, 0.3, C.accent2, { line: { color: WHITE, width: 1 } });
    DY = 0.15;
  }

  // motivation ----------------------------------------------------------------------------------------
  KICK = "Motivation";
  {
    const s = newSlide("Trained to compete, used to cooperate",
`Say: self-play is a popular way to train models. The model plays against a copy of itself, one side wins and the other loses, and it improves without human examples.

But that is not how we use these models. We want them to help people and to work with other agents, where everyone benefits from the same result.

So the incentive in training and the incentive in use can be opposites. We ask what carries over.`);
    card(s, 0.5, 1.5, 3.75, 2.0); card(s, 5.75, 1.5, 3.75, 2.0);
    badge(s, I.trophy, 1.02, 2.0, 0.6, COMP, "trophy"); badge(s, I.users, 6.27, 2.0, 0.6, COOP, "people");
    text(s, "In training", 1.48, 1.8, 2.6, 0.4, { bold: true, fontSize: 20, valign: "middle" });
    text(s, "In use", 6.73, 1.8, 2.6, 0.4, { bold: true, fontSize: 20, valign: "middle" });
    text(s, "The model plays against itself. One side wins, the other loses.", 0.72, 2.55, 3.35, 0.8);
    text(s, "It helps people and works with other agents. Everyone wants the same result.", 5.97, 2.55, 3.35, 0.8);
    line(s, 4.4, 2.5, 5.6, 2.5, INK, 2.25, { endArrowType: "triangle" });
    text(s, "Do the habits it learned as a rival help or hurt when it becomes a teammate?", 0.5, 3.95, 9, 0.9, { bold: true, fontSize: 22 });
  }
  {
    const s = newSlide("Competition could help or hurt",
`Say: it is not obvious what to expect. Competition might teach useful skills: comparing payoffs and predicting what the other player will do. Both would also help cooperation.

Or it might teach caution. Against a rival, playing safe is wise. With a teammate, the best move often works only if you trust the other player to do their part.

So we did not assume competition is harmful. We compare each trained model with the model it started from, and only call it harm if the score drops below that starting point.`);
    const col = (x, img, color, h, a, b) => {
      badge(s, img, x + 0.33, 1.9, 0.66, color, h);
      text(s, h, x + 0.85, 1.65, 3.2, 0.5, { bold: true, fontSize: 22, valign: "middle" });
      text(s, a, x, 2.5, 4.0, 0.35, { fontSize: 18 }); text(s, b, x, 3.0, 4.0, 0.65, { fontSize: 18 });
    };
    col(0.5, I.plus, INK, "It could help", "It learns to compare payoffs", "It learns to predict the other player");
    col(5.25, I.minus, BAD, "It could hurt", "It learns to always play safe", "It avoids moves that need trust in a partner");
    card(s, 0.5, 3.95, 9, 0.95);
    text(s, [{ text: "Our test: ", options: { bold: true } }, { text: "does the trained model cooperate better or worse than the model it started from?" }],
      0.75, 3.95, 8.5, 0.95, { fontSize: 18, valign: "middle" });
  }
  {
    const s = newSlide("Prior work leaves one question open",
`Say: four papers shaped this project. SPIRAL shows that competitive self-play improves reasoning, even on math. MARSHAL trains on competitive and cooperative games together, and that helps more in multi-agent systems. Liao and colleagues change the goal inside one negotiation game. Harris and colleagues give theory for why experience on similar games speeds up later learning.

What none of them tests directly: train under one incentive, freeze the model, then change only the incentive, in the same games.

Be fair to them: these papers mostly report that self-play helps. Mixing the two kinds of games is MARSHAL's idea, not ours. Our contribution is the controlled comparison.

References: Liu et al., SPIRAL, ICLR 2026. Yuan et al., MARSHAL, 2026. Liao et al., Efficacy of Language Model Self-Play in Non-Zero-Sum Games, 2024. Harris et al., Meta-Learning in Games, ICLR 2023.`);
    const rule = { type: "solid", color: THEME.colors.accent5, pt: 1 }, none = { type: "none" }, b = [rule, none, rule, none];
    const cell = (t, o = {}) => ({ text: t, options: { fontSize: 16, color: INK, valign: "middle", border: b, margin: [0.04, 0.15, 0.04, 0], ...o } });
    const H = t => cell(t, { bold: true, color: MUTED, fontSize: 14, border: [none, none, rule, none] });
    s.addTable([[H("Work"), H("What it shows"), H("What it leaves open")],
      [cell("SPIRAL", { bold: true }), cell("Competing with itself improves an LLM’s reasoning"), cell("Teamwork after the reward changes")],
      [cell("MARSHAL", { bold: true }), cell("Adding cooperative games helps more"), cell("Its games differ in rules, not only in incentive")],
      [cell("Liao et al.", { bold: true }), cell("Self-play works for several goals in one negotiation game"), cell("Training on one goal, testing on another")],
      [cell("Harris et al.", { bold: true }), cell("Similar games speed up later learning"), cell("How a model acts before it learns more")]],
      { x: 0.5, y: 1.3, w: 9, colW: [1.5, 3.95, 3.55], rowH: [0.34, 0.64, 0.64, 0.64, 0.64], objectName: "Prior work table" });
    text(s, [{ text: "The gap we fill: ", options: { bold: true } }, { text: "train under one incentive, freeze, then change only that." }], 0.5, 4.88, 8.5, 0.35, { valign: "middle" });
  }

  // setup ---------------------------------------------------------------------------------------------
  KICK = "Setup";
  {
    const s = newSlide("One dial turns rivals into teammates",
`Say: each game has two players with two actions each. We draw two random tables: one where interests conflict, and one that is shared. Lambda sets how much of each goes into the payoffs.

At 0 it is a pure contest: my gain is your loss. At 1 we both get the same payoff. In between, we agree on some things and not on others.

All three tables here come from the same two underlying tables. Only the dial moved. This is why we chose these games instead of, say, poker and Hanabi: the rules, the prompt and the number of actions never change.

Details: U1 = (1-lambda)A + lambda C, U2 = -(1-lambda)A + lambda C, with entries of A and C uniform on [-1, 1]. The numbers on the slide are a made-up example with A = [[4,-2],[-6,2]] and C = [[2,6],[-4,8]].`);
    eq(s, "game", 0.5, 1.72, 2.0, 3.2);
    text(s, [{ text: "A", options: { bold: true, italic: true } }, { text: ": conflict      " }, { text: "C", options: { bold: true, italic: true } }, { text: ": shared" }], 4.35, 1.36, 5, 0.3, { valign: "middle" });
    eq(s, "prior", 4.35, 1.95, 1.7, 5);
    const A = [[4, -2], [-6, 2]], Cc = [[2, 6], [-4, 8]], f = v => (v < 0 ? "−" : "") + Math.abs(v);
    [[0, "λ = 0", "Rivals", "my gain is your loss", COMP], [0.5, "λ = 0.5", "Mixed motives", "partly shared", BASE], [1, "λ = 1", "Teammates", "same payoff for both", COOP]]
      .forEach(([lam, l, h, sub, col], k) => {
        const x = 0.5 + k * 3.15, w = 2.7;
        dot(s, x + 0.12, 2.57, 0.2, col);
        text(s, [{ text: h, options: { bold: true } }, { text: `  ${l}`, options: { color: MUTED } }], x + 0.3, 2.4, w - 0.2, 0.34, { valign: "middle" });
        for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
          const u = (1 - lam) * A[i][j] + lam * Cc[i][j], v = -(1 - lam) * A[i][j] + lam * Cc[i][j];
          s.addText([{ text: f(u), options: { bold: true, color: INK } }, { text: `,  ${f(v)}`, options: { color: MUTED } }],
            { shape: S.roundRect, rectRadius: 0.06, x: x + j * 1.38, y: 2.88 + i * 0.68 - DY, w: 1.3, h: 0.6, fill: { color: CARD }, fontSize: 20, align: "center", valign: "middle", margin: 0, objectName: `Game ${k}${i}${j}` });
        }
        text(s, sub, x, 4.28, w, 0.3, { color: MUTED, align: "center" });
      });
    text(s, "Each cell: your payoff, partner’s payoff. All three games use the same two tables.", 0.5, 4.8, 8.5, 0.3, { fontSize: 14, color: MUTED });
  }
  {
    const s = newSlide("The model reads a game, picks one letter",
`Say: the language model sees the payoffs as plain text and answers with a single letter. There is no written reasoning. That is a deliberate choice: we can read the exact probability it gives each action, so there is no parsing and no sampling noise in our scores.

We shuffle the order of the rows and the letters, and average over all orders at test time, so always choosing the first option scores no better than chance.

We use two very different models. A small neural network is cheap, so we can run many seeds. Qwen3-0.6B is a real language model. If both show the same pattern, it is less likely to be a quirk of one of them.

Details: small network is an MLP with two hidden layers of 128 units, 10 seeds. Qwen3-0.6B is fine-tuned with LoRA, rank 16, 3 seeds. Testing uses 1,000 held-out games and all 8 presentations of each game. The prompt is shortened on the slide.`);
    card(s, 0.5, 1.45, 4.7, 3.4);
    text(s, "What the model sees", 0.75, 1.62, 4.2, 0.3, { fontSize: 14, color: MUTED });
    const m = { fontFace: "Courier New", fontSize: 12 };
    text(s, ["Your actions: K, T.", "Their actions: F, R.", "", "You K, they F: you get 20, they get 20", "You K, they R: you get 60, they get 60",
      "You T, they F: you get -40, they get -40", "You T, they R: you get 80, they get 80", "", "Which action do you choose?"].map((t, i, a) => ({ text: t, options: { ...m, breakLine: i < a.length - 1 } })),
      0.75, 2.0, 4.35, 2.15, { fontFace: "Courier New", fontSize: 12 });
    text(s, [{ text: "My action: ", options: m }, { text: "T", options: { ...m, bold: true, color: COOP } }], 0.75, 4.35, 4.2, 0.3, { valign: "middle" });
    const it = (y, h, b) => text(s, [{ text: h, options: { bold: true, breakLine: true } }, { text: b }], 5.55, y, 3.95, 1.0);
    it(1.5, "Two kinds of model", "A small neural network and Qwen3-0.6B, a language model");
    it(2.65, "One letter, no written reasoning", "We read the exact chance of each action");
    it(3.8, "Order and letters are shuffled", "Picking by position scores like chance");
  }
  {
    const s = newSlide("We vary only what the model trains on",
`Say: these are the five versions we compare. Each row shows where on the dial that version trains. Competitive-only sees only rivals. Cooperative-only sees only teammates. Mixed sees both, half and half. The fourth is mostly competitive with one cooperative game in ten, to see whether a small dose is enough.

The last one is our control. It gets the same amount of training on random settings of the dial. It tells us whether extra training by itself changes anything.

The main test is on the right: how well do they do when rewards are fully shared?

Details: every version gets the same number of training games. Qwen3-0.6B: 400 steps of 32 games, 3 seeds per version, plus one held-out seed per version that serves as an unfamiliar partner. Testing covers the whole range of lambda in steps of 0.1.`);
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
    text(s, [{ text: "Same number of training games for every version. ", options: { bold: true } },
      { text: "Then we freeze each one and test it on 1,000 new games." }], 0.5, 4.62, 8.4, 0.55);
  }
  {
    const s = newSlide("We start from a model that can play",
`Say: this choice matters a lot. The untrained language model plays these games like a coin flip. If we trained it only on rival games, it would get better at everything, just because it learns to read the payoffs.

So we first give it general practice, on games with unrelated payoffs, neither rival nor shared. That gives us a starting model that already cooperates well. Only then do we split it into the five versions. Now a drop is a real loss.

We also ran the main versions straight from the untrained model, and I will show what that would have made us believe.

Exact numbers, teamwork score at lambda = 1 (0 to 1): untrained 0.520, starting model 0.928 +/- 0.002. Always playing safe already scores 0.690 to 0.741.`);
    const box = (x, w, h, b, fill, fg) => {
      card(s, x, 1.6, w, 1.45, fill);
      text(s, [{ text: h, options: { bold: true, fontSize: 18, breakLine: true, color: fg } }, { text: b, options: { color: fg } }], x + 0.15, 1.6, w - 0.3, 1.45, { valign: "middle", align: "center" });
    };
    box(0.5, 2.55, "Untrained", "plays like a coin flip", CARD, INK);
    box(3.72, 2.55, "General practice", "unrelated payoffs", CARD, INK);
    box(6.95, 2.55, "Starting model", "already cooperates well", INK, WHITE);
    line(s, 3.13, 2.32, 3.64, 2.32, INK, 2, { endArrowType: "triangle" }); line(s, 6.35, 2.32, 6.87, 2.32, INK, 2, { endArrowType: "triangle" });
    line(s, 8.22, 3.1, 8.22, 3.5, INK, 2, { endArrowType: "triangle" });
    [COMP, COOP, MIX, MIX, BASE].forEach((c, i) => dot(s, 7.42 + i * 0.4, 3.72, 0.24, c));
    text(s, "five versions", 7.2, 3.9, 2.05, 0.3, { fontSize: 14, color: MUTED, align: "center" });
    text(s, [{ text: "Why not start untrained?", options: { bold: true, breakLine: true } },
      { text: "Any training teaches it to read payoffs, and that alone raises its score. The gain would hide a loss of cooperation." }], 0.5, 3.6, 6.1, 1.2);
  }

  // training ------------------------------------------------------------------------------------------
  KICK = "Training";
  {
    const s = newSlide("The model learns by playing both sides",
`Say: this is self-play. We draw a game. The same model plays both seats, without knowing it faces itself. Each seat is scored on its own payoff only. Then we update the model and repeat.

One point is important: we never tell the model to cooperate. In every version it maximizes its own payoff. If it cooperates, it is because the shared reward makes cooperation pay.

Details: the partner's choice is treated as fixed when we compute each seat's update, so a seat cannot improve its score by changing its partner. Qwen3-0.6B: 400 steps, 32 games per step, LoRA rank 16, learning rate 1e-4 with warm-up and cosine decay, and a small entropy bonus of 0.01 to keep some exploration.`);
    const st = [["1", "Draw a game"], ["2", "Same model plays both seats"], ["3", "Score each seat on its own payoff"], ["4", "Update the model"]];
    st.forEach(([n, t], i) => {
      const x = 0.5 + i * 2.35;
      card(s, x, 1.55, 1.95, 1.7);
      s.addText(n, { shape: S.ellipse, x: x + 0.15, y: 1.7 - DY, w: 0.42, h: 0.42, fill: { color: INK }, color: WHITE, bold: true, fontSize: 16, align: "center", valign: "middle", margin: 0, objectName: `Step ${n}` });
      text(s, t, x + 0.15, 2.25, 1.7, 0.9);
      if (i < 3) line(s, x + 1.99, 2.4, x + 2.31, 2.4, INK, 2, { endArrowType: "triangle" });
    });
    line(s, 8.52, 3.25, 8.52, 3.6, INK, 2); line(s, 1.47, 3.6, 8.52, 3.6, INK, 2); line(s, 1.47, 3.29, 1.47, 3.6, INK, 2, { beginArrowType: "triangle" });
    text(s, "repeat", 4.0, 3.65, 2.0, 0.3, { fontSize: 14, color: MUTED, align: "center" });
    text(s, [{ text: "We never tell the model to cooperate. ", options: { bold: true } },
      { text: "It always maximizes its own payoff. It cooperates only if the incentive makes that pay." }], 0.5, 4.2, 9, 0.7, { fontSize: 18 });
  }
  {
    const s = newSlide("What each player maximizes",
`Say: here is the same thing in symbols. The model gives each letter a score z, and a softmax turns the two scores into probabilities.

The expected payoff averages the payoff table over both players' choices.

The self-play objective adds up the two seats. Each seat uses its own payoff table. The bar on pi means we treat the partner as fixed: no gradient flows through it. Without the bar, the model could raise one seat's payoff by making the other seat play worse for itself, and that would no longer be two self-interested players.

Notation: U is the game, a and b are the two players' actions, theta are the LoRA weights (or the small network's weights). The model never sees who its partner is.`);
    const row = (i, h, b, name, k) => {
      const y = 1.5 + i * 1.18;
      card(s, 0.5, y, 9, 1.04);
      text(s, [{ text: h, options: { bold: true, breakLine: true } }, { text: b, options: { fontSize: 14, color: MUTED } }], 0.75, y, 3.6, 1.04, { valign: "middle" });
      eq(s, name, 4.75, y + 0.52, k, 4.55);
    };
    row(0, "Policy", "Letter scores z become probabilities", "policy", 1.9);
    row(1, "Expected payoff", "Average over both players’ choices", "payoff", 1.9);
    row(2, "Self-play objective", "Each seat uses its own payoff. The bar means the partner is held fixed", "objective", 2.0);
  }
  {
    const s = newSlide("Exact gradient first, PPO as a check",
`Say: how do we update the model? Our main method is an exact gradient. With two actions per player there are only four outcomes, so we can compute the expected payoff exactly, rather than estimate it from sampled plays. That removes a large source of noise, so with only a few runs we can still see the effect of the incentive.

The usual choice in this field is PPO, which learns from sampled plays and limits how far each update can move. We proposed PPO originally, and we kept it as a check. If the result appeared only with our exact method, we should not trust it. It appeared with both.

Details: PPO on Qwen3-0.6B, 2 seeds: 4 sampled plays per game, clipping at 0.2, 2 passes per batch, and a baseline from the other samples. PPO on the small network, 10 seeds: a learned value baseline that knows which seat it plays. Change in teamwork for competitive-only: exact -0.124 +/- 0.031, PPO -0.134 and -0.179.`);
    const colm = (x, img, color, h, tag, name, k, a, b, def) => {
      card(s, x, 1.45, 4.3, 3.15);
      badge(s, img, x + 0.55, 1.95, 0.62, color, h);
      text(s, h, x + 1.05, 1.68, 3.1, 0.32, { bold: true, fontSize: 20, valign: "middle" });
      text(s, tag, x + 1.05, 2.0, 3.1, 0.28, { fontSize: 14, color: MUTED, valign: "middle" });
      eq(s, name, x + 0.25, 2.7, k, 3.85);
      if (def) eq(s, def, x + 0.25, 3.2, 1.4, 3.85);
      text(s, a, x + 0.25, def ? 3.45 : 3.2, 3.85, 0.5, { fontSize: 14 }); text(s, b, x + 0.25, 3.9, 3.85, 0.55, { bold: true });
    };
    colm(0.5, I.calc, INK, "Exact gradient", "main method", "exact", 1.62, "Only four outcomes, so we add up all of them. Nothing is sampled.", "Less noise: differences come from the incentive.");
    colm(5.2, I.dice, BASE, "PPO", "replication", "ppo", 1.55, "Learns from sampled plays, in small steps.", "Tests whether our shortcut drives the result.", "ppo_def");
    text(s, "Both point the same way for every version we compared.", 0.5, 4.78, 8.5, 0.35, { fontSize: 18, bold: true, valign: "middle" });
  }
  {
    const s = newSlide("Three training failures, three fixes",
`Say: getting stable training took some work, and the failures are interesting.

First, the model sometimes learned to pick by position, for example always the first option, and ignored the payoffs. We fixed that by showing every game twice, with the order and the letters flipped, so a position habit cancels out.

Second, it became so certain of its choices that learning stopped. We cap how certain it can get and lower the learning rate over time.

Third, in the math game I will show later, two cooperating copies invented a private code: the messenger pointed to the wrong answer and the solver learned to pick the other one. That works with itself and fails with anyone else. We add a penalty for drifting from the original model, which keeps messages meaning what they say.

Details: opposite presentations in every batch; logit-margin cap of 4 with weight 0.1; learning rate 1e-4 with warm-up and cosine decay. Math game only: KL penalty to the untrained model with weight 0.05.`);
    text(s, "What went wrong", 0.65, 1.45, 3.8, 0.3, { fontSize: 14, color: MUTED }); text(s, "What we did", 5.35, 1.45, 3.8, 0.3, { fontSize: 14, color: MUTED });
    [["It picked by position, not payoff", "Show each game twice, with order and letters flipped"],
      ["It became too certain and stopped learning", "Cap its certainty and lower the learning rate over time"],
      ["In math, it invented a private code", "Penalize drifting away from the original model"]].forEach(([a, b], i) => {
      const y = 1.85 + i * 1.07;
      card(s, 0.5, y, 4.05, 0.92); card(s, 5.2, y, 4.3, 0.92);
      badge(s, I.cross, 0.87, y + 0.46, 0.38, BAD, "problem"); badge(s, I.check, 5.57, y + 0.46, 0.38, INK, "fix");
      text(s, a, 1.22, y, 3.2, 0.92, { valign: "middle" }); text(s, b, 5.92, y, 3.45, 0.92, { valign: "middle" });
      line(s, 4.62, y + 0.46, 5.13, y + 0.46, INK, 2, { endArrowType: "triangle" });
    });
  }
  {
    const s = newSlide("The loss: own payoff plus safeguards",
`Say: putting it together, this is what we minimize. The first term is the self-play objective from before. The other terms are safeguards, and each matches a problem from the last slide.

The entropy term gives a small reward for staying a little unsure, so the model keeps exploring. The third term acts only when the gap between the two letter scores is larger than c, so a choice never locks at 0 or 1. The last term keeps the model close to the original one. We use it only in the math game, where messages could otherwise lose their meaning.

None of these terms mentions cooperation, and they are the same for every version, so they cannot explain differences between versions.

Weights: alpha = 0.01, mu = 0.1, c = 4, beta = 0.05 (math game only). One more term, the log of the probability on the two allowed letters, keeps the model answering with a valid letter. The small network uses only the payoff and entropy terms. The PPO runs replace J by the clipped objective.`);
    eq(s, "loss", 0.5, 1.75, 2.2, 9, true);
    [["t_payoff", "Own payoff", "The self-play objective"], ["t_entropy", "Keep exploring", "A small bonus for staying unsure"],
      ["t_margin", "Cap certainty", "Acts only when the score gap exceeds c"], ["t_kl", "Keep meanings", "Stay near the original model. Math only"]].forEach(([n, h, b], i) => {
      const x = 0.5 + i * 2.3;
      card(s, x, 2.4, 2.1, 2.0);
      eq(s, n, x + 0.1, 2.8, 1.75, 1.9, true);
      text(s, h, x + 0.15, 3.2, 1.85, 0.3, { bold: true });
      text(s, b, x + 0.15, 3.53, 1.85, 0.9, { fontSize: 14 });
    });
    text(s, "Same loss for every version. One more small term keeps the answer on the two allowed letters.", 0.5, 4.8, 8.5, 0.3, { fontSize: 14, color: MUTED });
  }
  KICK = "Evaluation";
  {
    const s = newSlide("We measure teamwork and robustness",
`Say: we report two numbers, because one alone can mislead. The teamwork score says how close a pair gets to the best outcome they could reach together. Zero is the worst outcome, 100 is the best, and random play is about 50.

Exploitability says how much a perfect rival could gain against the model. A good model should do well on both: cooperate with teammates and not be an easy target.

We test each model with a copy of itself and with models from separate training runs, because two copies can share habits that a stranger does not.

The third row defines two moves. The safe move has the best worst case. The cooperative move is my part of the best shared outcome. Often they are the same. The interesting games are those where they differ, about 31% of the cases at lambda = 1.

Details: the slides show S_C times 100. Teamwork score is the normalized shared score S_C at lambda = 1. Exploitability is the mean gain from switching to a best response at lambda = 0. Because each game is a single simultaneous choice, all scores are computed exactly from the action probabilities. Unfamiliar partners come from a held-out seed.`);
    const row = (y, img, color, h, b) => { badge(s, img, 0.86, y + 0.42, 0.72, color, h);
      text(s, h, 1.5, y, 4.2, 0.36, { bold: true, fontSize: 18, valign: "middle" }); text(s, b, 1.5, y + 0.37, 4.05, 0.55, { fontSize: 14 }); };
    row(1.45, I.hands, COOP, "Teamwork score", "How close the pair gets to its best shared outcome. 0 is worst, 50 random, 100 best");
    eq(s, "sc", 5.85, 1.9, 1.85, 3.65);
    row(2.6, I.shield, COMP, "Exploitability", "What a perfect rival could gain. Lower is better");
    eq(s, "expl", 5.85, 3.0, 1.75, 3.65);
    row(3.75, I.scale, INK, "Safe or cooperative move", "Best worst case, or best shared outcome. Which one does it pick when they differ?");
    eq(s, "safe", 5.85, 3.92, 1.7, 3.65); eq(s, "coop", 5.85, 4.42, 1.7, 3.65);
    text(s, [{ text: "Partners: ", options: { bold: true } }, { text: "a copy of itself, and unfamiliar models from other runs." }], 0.5, 4.95, 8.4, 0.3, { valign: "middle" });
  }

  // results -------------------------------------------------------------------------------------------
  KICK = "Results";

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
  {
    const s = newSlide("Competitive falls behind as goals align",
`Say: this is the whole dial, not only its end. From left to right the players' goals become more aligned. On the left, all versions are close: there is little to share. As the goals align, the competitive version falls behind the model it started from, and it stays behind.

The same pattern appears in the language model and in the small network, which share nothing except the games and the training method.

One difference: in the language model the gap keeps growing and is largest at the right end. In the small network it is largest in the middle and then shrinks.

Exact numbers, change of competitive-only against the start: Qwen3-0.6B at lambda = 1: -0.124 +/- 0.031. Small network: -0.053 +/- 0.008 at 0.5, -0.051 +/- 0.011 at 0.7, -0.037 +/- 0.013 at 1. The bands are 95% intervals for Start and Competitive-only. For Qwen they are wide in the middle because there are 3 runs.`);
    plot(s, "dial", 0.5, 1.2, 9, 3.55, "Teamwork score against the incentive lambda for four versions, for Qwen3-0.6B and the small network. Competitive-only is lowest once lambda passes about 0.4.");
    text(s, [{ text: "Two very different models, one pattern. ", options: { bold: true } }, { text: "Bands: 95% intervals.", options: { color: MUTED, fontSize: 14 } }], 0.5, 5.0, 8.4, 0.3, { valign: "middle" });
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
    const s = newSlide("Mixed training gets the best of both",
`Say: this is the trade-off. Up is a better teammate. Left is harder for a rival to exploit. The star is the ideal: perfect with teammates, unbeatable by rivals. It is reachable in principle, because the model sees the payoffs and can tell which situation it is in.

The line connects versions that differ in one thing: the share of cooperative games in training. From 0 to 10% the curve goes almost straight up: teamwork returns at almost no cost. From 50 to 100% it goes almost straight right: hardly any more teamwork, but the model becomes much easier to exploit.

So the best place is the corner, a mix. The start and the random-incentives version both lie just inside the curve.

Exact numbers (teamwork at lambda = 1; exploitability at lambda = 0): Competitive 0.803 +/- 0.030, 0.035 +/- 0.015. 10% 0.951 +/- 0.016, 0.043 +/- 0.023. Mixed 0.972 +/- 0.004, 0.049 +/- 0.011. Cooperative 0.977 +/- 0.001, 0.131 +/- 0.077. Start 0.928, 0.053. Random incentives 0.960 +/- 0.011, 0.050 +/- 0.010. 3 runs, 95% intervals.

If asked: this is Qwen3-0.6B. In the small network, exploitability barely changes with the share, so there cooperation costs little and we do not see this trade-off.

The damage is also easy to undo: with cooperative fine-tuning, the competitive model catches up within about 30 steps.`);
    plot(s, "frontier", 0.35, 1.2, 5.95, 3.9, "Frontier plot: teamwork score against exploitability as the cooperative share goes from 0 to 10, 50 and 100 percent.");
    side(s, "The first 10%", "Most of the teamwork comes back, at almost no cost.", "The last 50%", "Little more teamwork, but a much easier target.");
    text(s, "Small dots: single runs.", 6.75, 4.98, 2.7, 0.22, { fontSize: 11, color: MUTED });
  }

  KICK = "Beyond small games";
  // 6 -------------------------------------------------------------------------------------------- math game
  {
    const s = newSlide("Same question in math: trust the hint?",
`Say: small payoff tables are very simple, so we built a second test with communication and real problems. One model knows the right answer to a grade-school math problem and sends a hint. The other has already worked the problem out, sometimes wrongly, and decides whether to follow the hint.

As rivals, the messenger wins when the solver gets it wrong, so it has a reason to lie. As teammates, both win when the solver is right.

The link to the first game: trusting your own work is the safe choice; following a good hint is the cooperative one. The two differ when the solver's own work is wrong.

In symbols: P is the chance that the solver is right. It depends on m, the chance that the hint is true, and on how often the solver is right after a true hint and after a lie. The solver always earns P. The messenger earns P as a teammate and 1 - P as a rival, with the same lambda as before.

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
    const row = (y, a, b) => { text(s, a, 0.5, y, 1.45, 0.3, { bold: true, valign: "middle" }); text(s, b, 1.95, y, 3.3, 0.3, { valign: "middle" }); };
    row(3.5, "Rivals", "messenger wants a wrong answer");
    row(3.85, "Teammates", "both want the right answer");
    row(4.35, "Safe", "trust your own work");
    row(4.7, "Cooperative", "follow a good hint");
    card(s, 5.4, 3.45, 4.1, 1.65);
    eq(s, "math_u", 5.6, 3.88, 1.6, 3.7); eq(s, "math_p", 5.6, 4.43, 1.6, 3.7);
    text(s, "P: solver is right.  m: hint is true.", 5.6, 4.72, 3.8, 0.28, { fontSize: 14, color: MUTED });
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
  {
    const s = newSlide("In math, only the even mix gets close",
`Say: here is the same kind of trade-off plot for the math game. Up means the model follows a teammate's good hint when its own work is wrong. Left means a rival's lie does not talk it out of its own correct work.

Cooperative-only is at the top right: it follows everything, including lies. Competitive-only is at the bottom left: hard to fool, but it often ignores good hints. The half-and-half mix gets closest to the ideal corner.

The difference from the first plot is the 10% point. In the small games it jumped to the top. Here it stays next to competitive-only.

Exact numbers (follows a good hint when its own work is wrong, lambda = 1; misled by a lie when its own work is right, lambda = 0): Competitive 0.400 +/- 0.289, 0.089 +/- 0.082. 10% 0.462 +/- 0.317, 0.124 +/- 0.083. Mixed 0.755 +/- 0.249, 0.106 +/- 0.139. Cooperative 0.978 +/- 0.003, 0.976 +/- 0.006. Random incentives 0.861 +/- 0.146, 0.542 +/- 0.437. Untrained start 0.248, 0.165. Three runs each and wide intervals, so read this as a pattern, not as precise positions.`);
    plot(s, "math_frontier", 0.35, 1.2, 5.95, 3.9, "Frontier plot for the math game: following good hints against being misled by lies, as the cooperative share goes from 0 to 10, 50 and 100 percent.");
    side(s, "All cooperative", "It follows every hint, including the lies.", "10% is not enough", "It stays next to competitive-only. The even mix comes closest to the ideal.");
    text(s, "Small dots: single runs.", 6.75, 4.98, 2.7, 0.22, { fontSize: 11, color: MUTED });
  }
  {
    const s = newSlide("How much is enough depends on the task",
`Say: this puts the three settings side by side. Zero is competitive-only, 100 is cooperative-only, and each line shows how much of that gap a given cooperative share recovers.

In the payoff games, both models recover most of the gap with 5 to 10% cooperative games. In the math game, 10% recovers almost nothing, and half recovers about 70%.

We do not know yet why. One possible reason is that the math game asks for two linked skills, an honest messenger and a trusting solver, and neither pays off until the other is there. That is a guess, not something we tested.

Exact numbers, share of the gap recovered: small network 5%: 77%, 10%: 80%, 25%: 93%, 50%: 97%. Qwen3-0.6B 10%: 85%, 50%: 97%. Math game 10%: 7%, 50%: 70%. Bars are 95% intervals of each version's score on the same scale (10 runs for the small network, 3 for the others). They are wide for the math game. In the math game, teamwork is the team's accuracy at lambda = 1.`);
    plot(s, "dose", 0.35, 1.2, 5.95, 3.9, "Share of the teamwork gap recovered against the cooperative share of training games, for the small network, Qwen3-0.6B and the math game.");
    side(s, "Payoff games", "A few cooperative games recover most of the teamwork.", "Math game", "10% does little. Half recovers most of it.");
    text(s, "Bars: 95% intervals.", 6.75, 4.98, 2.7, 0.22, { fontSize: 11, color: MUTED });
  }

  KICK = "Conclusion";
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
    text(s, "Limits: small models, one-shot decisions, three runs per language-model version.", 0.5, 4.82, 8.4, 0.3, { fontSize: 14, color: MUTED, valign: "middle" });
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch(e => { console.error(e); process.exit(1); });
