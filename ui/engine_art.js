// ============================================================================
// Otto Bench engine art: detailed, animated cutaway drawings drawn on a canvas.
//
// Everything is drawn from the real engine dimensions (bore B, stroke S, rod
// length L, clearance height hc, all in mm) in a frame with the crankshaft
// centre at (0, 0) and the cylinder axis pointing up (-y). A scale s (px/mm)
// turns mm into pixels. Shared by the main dashboard and the lab views.
//
// Parts drawn (section view, cut faces hatched):
//   cylinder head with pent-roof chamber, intake + exhaust ports, coolant
//   jackets, two overhead camshafts with rotating lobes, bucket tappets,
//   valve springs that compress, poppet valves that open into the chamber,
//   spark plug (terminal, ceramic insulator, hex, threads, electrode),
//   head gasket, block with liner and water jackets, piston (crown, ring lands,
//   3 rings, skirt, pin bosses, wrist pin), I-beam connecting rod with
//   bushing, big-end bearing, cap and bolts, crankshaft (main journal, web,
//   counterweight, crank pin), main-bearing saddle, crankcase and oil pan.
// ============================================================================
const EngineArt = (() => {
  const COL = {
    cut: '#a8402a', cutHead: '#b54a30', hatch: 'rgba(255,190,160,0.22)', metal: '#3b4048', metalLight: '#59606b',
    liner: '#7f8792', alu: '#c7ccd4', aluDark: '#8f96a1', steel: '#8b94a1', steelDark: '#5d6570', crank: '#6c7480',
    coolant: 'rgba(60,170,215,0.75)', oil: 'rgba(196,150,40,0.85)', intake: '#5cc8e8', exhaust: '#ff9f1c',
    spring: '#7fd18f', ceramic: '#efeee8', gasket: '#1b1d21', valve: '#c9b48a', outline: 'rgba(0,0,0,0.55)',
  };
  let hatchPat = null;
  function hatch(ctx, base) {
    if (!hatchPat) {
      const c = document.createElement('canvas'); c.width = 8; c.height = 8;
      const g = c.getContext('2d'); g.strokeStyle = COL.hatch; g.lineWidth = 1;
      g.beginPath(); g.moveTo(0, 8); g.lineTo(8, 0); g.moveTo(-2, 2); g.lineTo(2, -2); g.moveTo(6, 10); g.lineTo(10, 6); g.stroke();
      hatchPat = ctx.createPattern(c, 'repeat');
    }
    return hatchPat;
  }
  function fillCut(ctx, path, base, lod) {
    ctx.fillStyle = base; ctx.fill(path);
    if (lod) { ctx.fillStyle = hatch(ctx); ctx.fill(path); }
    ctx.strokeStyle = COL.outline; ctx.lineWidth = 1; ctx.stroke(path);
  }
  function rect(x, y, w, h) { const p = new Path2D(); p.rect(x, y, w, h); return p; }
  function rrect(x, y, w, h, r) {
    const p = new Path2D(); r = Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2);
    p.moveTo(x + r, y); p.arcTo(x + w, y, x + w, y + h, r); p.arcTo(x + w, y + h, x, y + h, r);
    p.arcTo(x, y + h, x, y, r); p.arcTo(x, y, x + w, y, r); p.closePath(); return p;
  }
  function lin(ctx, x0, y0, x1, y1, stops) {
    const g = ctx.createLinearGradient(x0, y0, x1, y1); stops.forEach(([o, c]) => g.addColorStop(o, c)); return g;
  }

  function tempColor(T, alpha) { // 300 K blue -> 3000 K yellow-white
    const f = Math.min(Math.max((T - 280) / 2600, 0), 1);
    const stops = [[40, 90, 160], [120, 60, 170], [235, 90, 40], [255, 160, 30], [255, 240, 190]];
    const p = f * (stops.length - 1), i = Math.floor(p), w = p - i, j = Math.min(i + 1, stops.length - 1);
    const c = stops[i].map((v, k) => Math.round(v * (1 - w) + stops[j][k] * w));
    return `rgba(${c[0]},${c[1]},${c[2]},${alpha})`;
  }

  // ---------------------------------------------------------------- dimensions
  function dims(B, S, L, hc) {
    const a = S / 2;
    const P = { B, S, a, L, hc };
    P.pinOff = 0.36 * B;                       // compression height: pin centre to crown
    P.skirtBelowPin = 0.34 * B;
    P.wallT = 0.26 * B;                         // block wall incl. water jacket
    P.yDeck = -(P.pinOff + L + a);              // crown at TDC = block deck
    P.roofSide = 0.5 * hc;                      // pent roof: straight band ...
    P.roofRise = hc;                            // ... + triangle (same area as B x hc)
    P.yRoofPeak = P.yDeck - P.roofSide - P.roofRise;
    P.headH = 0.62 * B;                         // head casting above the roof peak
    P.yHeadTop = P.yRoofPeak - P.headH;
    P.coverH = 0.42 * B;
    P.yCoverTop = P.yHeadTop - P.coverH;
    P.tilt = Math.max(Math.atan2(P.roofRise, B / 2), 0.14);   // valve inclination = roof slope
    P.vD = 0.36 * B;                            // valve head diameter
    P.vLift = 0.11 * B;                         // max valve lift
    P.rb = 0.095 * B;                           // cam base circle
    P.portExt = 0.42 * B;
    P.crankR = 1.32 * a + 0.05 * B;             // counterweight radius
    P.rj = 0.2 * a + 0.07 * B;                  // main journal
    P.rp = 0.2 * a + 0.055 * B;                 // crank pin
    P.yLinerBot = P.yDeck + S + P.pinOff + P.skirtBelowPin * 0.55;
    P.halfW = B / 2 + P.wallT + P.portExt;
    P.up = -P.yCoverTop + 0.16 * B;             // crank centre to top of the plug
    P.down = P.crankR + 0.55 * B;               // crank centre to bottom of the pan
    return P;
  }

  // valve seat point (on the roof) and axis unit vector (pointing up/outward)
  function valveFrame(P, side) {
    const sg = side; // -1 intake (left), +1 exhaust (right)
    const xs = sg * 0.25 * P.B;
    const ys = P.yDeck - P.roofSide - P.roofRise * (1 - Math.abs(xs) / (P.B / 2));
    const ux = sg * Math.sin(P.tilt), uy = -Math.cos(P.tilt);
    return { xs, ys, ux, uy };
  }

  // normalised valve lift (0..1) and cam angle from the crank angle th (deg, -360..360)
  function valveLift(th, side) {
    const peak = side < 0 ? -270 : 270;
    let d = th - peak; if (d > 360) d -= 720; if (d < -360) d += 720;
    const c = Math.cos(d * Math.PI / 180);
    return { lift: Math.abs(d) < 90 ? Math.pow(Math.max(c, 0), 1.5) : 0, camAng: d / 2 };
  }

  // ---------------------------------------------------------------- crankcase + pan (unrotated)
  function drawCrankcase(ctx, s, P, o) {
    const lod = o.lod, B = P.B;
    const w = P.crankR + 0.2 * B, top = -0.25 * B, panTop = 0.32 * B, bot = P.down - 0.1 * B;
    // crankcase skirt (cut)
    const cc = new Path2D();
    cc.moveTo(-w * s, top * s); cc.lineTo(-w * s, panTop * s); cc.lineTo((-w + 0.12 * B) * s, panTop * s);
    cc.lineTo((-w + 0.12 * B) * s, (top + 0.05 * B) * s); cc.lineTo(-w * s, top * s);
    const cc2 = new Path2D(); cc2.addPath(cc, new DOMMatrix([-1, 0, 0, 1, 0, 0]));
    if (o.vee) { fillCut(ctx, cc, COL.cut, lod); fillCut(ctx, cc2, COL.cut, lod); }
    // oil pan (sheet metal) + oil
    const pan = new Path2D();
    pan.moveTo(-w * s, panTop * s); pan.lineTo(-(w - 0.08 * B) * s, bot * s); pan.lineTo((w - 0.08 * B) * s, bot * s); pan.lineTo(w * s, panTop * s);
    ctx.fillStyle = '#17191d'; ctx.fill(pan);
    const oilTop = bot - 0.22 * B;
    ctx.save(); ctx.clip(pan);
    ctx.fillStyle = COL.oil; ctx.beginPath(); ctx.moveTo(-w * s, bot * s);
    const t = o.phase || 0;
    for (let x = -w; x <= w + 1e-6; x += w / 12) ctx.lineTo(x * s, (oilTop + 0.012 * B * Math.sin(x / B * 9 + t / 40)) * s);
    ctx.lineTo(w * s, bot * s); ctx.closePath(); ctx.fill();
    ctx.restore();
    ctx.strokeStyle = COL.metalLight; ctx.lineWidth = Math.max(1.5, 0.02 * B * s); ctx.stroke(pan);
    // oil pickup
    if (lod) {
      ctx.strokeStyle = COL.steelDark; ctx.lineWidth = Math.max(1.5, 0.03 * B * s);
      ctx.beginPath(); ctx.moveTo((w - 0.25 * B) * s, panTop * s); ctx.lineTo((w - 0.25 * B) * s, (bot - 0.1 * B) * s);
      ctx.lineTo((w - 0.45 * B) * s, (bot - 0.1 * B) * s); ctx.stroke();
    }
  }

  // ---------------------------------------------------------------- one cylinder (rotated frame)
  function drawCylinder(ctx, s, P, st) {
    const B = P.B, lod = st.lod, hb = B / 2;
    ctx.save(); ctx.rotate((st.bank || 0) * Math.PI / 180);
    const yCrown = P.yDeck + st.x;
    // --- block: walls with water jacket, liner
    const wallTop = P.yDeck, wallBot = P.yLinerBot;
    [-1, 1].forEach(sg => {
      const x0 = sg < 0 ? -hb - P.wallT : hb;
      const wall = rect(x0 * s, wallTop * s, P.wallT * s, (wallBot - wallTop) * s);
      fillCut(ctx, wall, COL.cut, lod);
      // water jacket pocket
      const jx = sg < 0 ? -hb - P.wallT * 0.62 : hb + P.wallT * 0.22;
      const jacket = rrect(jx * s, (wallTop + 0.05 * B) * s, P.wallT * 0.4 * s, (P.S * 0.72) * s, 0.04 * B * s);
      ctx.fillStyle = COL.coolant; ctx.fill(jacket);
      if (lod && st.coolantHot) { ctx.fillStyle = 'rgba(255,255,255,0.35)'; for (let i = 0; i < 4; i++) { ctx.beginPath(); ctx.arc((jx + P.wallT * 0.2) * s, (wallTop + (0.15 + 0.12 * i) * B) * s, 0.015 * B * s + 1, 0, 6.3); ctx.fill(); } }
      // crankcase skirt below the liner, flaring out to the oil-pan rail
      const xo = sg * (P.crankR + 0.2 * P.B), yRail = 0.32 * P.B;
      const sk = new Path2D();
      sk.moveTo(x0 * s, wallBot * s); sk.lineTo((x0 + P.wallT) * s, wallBot * s);
      if (sg < 0) { sk.lineTo((xo + 0.12 * B) * s, (yRail - 0.25 * B) * s); sk.lineTo((xo + 0.12 * B) * s, yRail * s); sk.lineTo(xo * s, yRail * s); }
      else { sk.lineTo(xo * s, yRail * s); sk.lineTo((xo - 0.12 * B) * s, yRail * s); sk.lineTo((xo - 0.12 * B) * s, (yRail - 0.25 * B) * s); }
      sk.closePath();
      if (Math.abs(st.bank || 0) < 1) fillCut(ctx, sk, COL.cut, lod);
      // liner
      const lx = sg < 0 ? -hb - 0.035 * B : hb;
      ctx.fillStyle = lin(ctx, lx * s, 0, (lx + 0.035 * B) * s, 0, [[0, COL.liner], [1, '#a9b0ba']]);
      ctx.fillRect(lx * s, wallTop * s, 0.035 * B * s, (wallBot - wallTop - 0.05 * B) * s);
    });
    if (st.broken) {
      ctx.fillStyle = '#0d0e10'; ctx.beginPath();
      const yh = (P.yDeck + P.S + 0.35 * B) * s, xh = (hb + P.wallT) * s;
      ctx.moveTo(hb * s, yh - 16); ctx.lineTo(xh + 6, yh - 22); ctx.lineTo(xh + 2, yh + 6); ctx.lineTo(xh + 9, yh + 18); ctx.lineTo(hb * s, yh + 12);
      ctx.closePath(); ctx.fill();
    }
    // --- gas in the cylinder + chamber
    const gas = new Path2D();
    gas.moveTo(-hb * s, yCrown * s); gas.lineTo(-hb * s, (P.yDeck - P.roofSide) * s);
    gas.lineTo(0, P.yRoofPeak * s); gas.lineTo(hb * s, (P.yDeck - P.roofSide) * s); gas.lineTo(hb * s, yCrown * s); gas.closePath();
    let gasCol;
    if (st.stroke === 'INTAKE') gasCol = 'rgba(70,130,190,0.85)';
    else if (st.stroke === 'EXHAUST') gasCol = tempColor(Math.max(st.T, 700), 0.55);
    else gasCol = tempColor(st.T, 0.9);
    ctx.fillStyle = gasCol; ctx.fill(gas);
    // flame front from the spark plug (or pre-chamber jets)
    if (st.xb > 0.002 && st.xb < 0.999) {
      ctx.save(); ctx.clip(gas);
      const depth = yCrown - P.yRoofPeak, rmax = Math.hypot(hb, depth) * 1.05;
      const centres = st.jets ? jetPoints(P, st.jets) : [[0, P.yRoofPeak + 0.01 * B]];
      const rad = Math.sqrt(st.xb) * rmax / (st.jets ? 1.9 : 1.0);
      centres.forEach(([cx, cy]) => {
        const gr = ctx.createRadialGradient(cx * s, cy * s, 1, cx * s, cy * s, Math.max(rad * s, 2));
        gr.addColorStop(0, 'rgba(255,250,215,0.95)'); gr.addColorStop(0.75, 'rgba(255,175,45,0.8)'); gr.addColorStop(1, 'rgba(255,90,20,0)');
        ctx.fillStyle = gr; ctx.beginPath(); ctx.arc(cx * s, cy * s, Math.max(rad * s, 2), 0, 6.3); ctx.fill();
      });
      if (st.jets && st.xb < 0.35) { // hot jets from the pre-chamber
        centres.forEach(([cx, cy]) => {
          ctx.strokeStyle = 'rgba(255,230,140,0.9)'; ctx.lineWidth = Math.max(1.5, 0.025 * B * s);
          ctx.beginPath(); ctx.moveTo(0, (P.yRoofPeak + 0.02 * B) * s); ctx.lineTo(cx * s, cy * s); ctx.stroke();
        });
      }
      ctx.restore();
    }
    if (st.knockNow) { // end-gas auto-ignition pressure waves near the walls
      ctx.save(); ctx.clip(gas); ctx.strokeStyle = 'rgba(255,60,60,0.9)'; ctx.lineWidth = 2;
      [-1, 1].forEach(sg => { for (let i = 0; i < 3; i++) { ctx.beginPath(); ctx.arc(sg * hb * s, (P.yDeck - P.roofSide * 0.5) * s, (0.05 + 0.07 * i + 0.04 * Math.random()) * B * s, 0, 6.3); ctx.stroke(); } });
      ctx.restore();
    }
    // --- piston
    drawPiston(ctx, s, P, yCrown, lod);
    // --- head gasket
    ctx.fillStyle = COL.gasket; ctx.fillRect((-hb - P.wallT) * s, (P.yDeck - 0.015 * B) * s, (B + 2 * P.wallT) * s, Math.max(1.5, 0.018 * B * s));
    // --- head casting (cut) with chamber, ports, jackets
    const yH0 = P.yDeck - 0.015 * B;
    const head = new Path2D();
    head.moveTo((-hb - P.wallT) * s, yH0 * s); head.lineTo(-hb * s, yH0 * s); head.lineTo(-hb * s, (P.yDeck - P.roofSide) * s);
    head.lineTo(0, P.yRoofPeak * s); head.lineTo(hb * s, (P.yDeck - P.roofSide) * s); head.lineTo(hb * s, yH0 * s);
    head.lineTo((hb + P.wallT) * s, yH0 * s); head.lineTo((hb + P.wallT) * s, P.yHeadTop * s); head.lineTo((-hb - P.wallT) * s, P.yHeadTop * s); head.closePath();
    fillCut(ctx, head, COL.cutHead, lod);
    // head water jackets
    [-1, 1].forEach(sg => {
      const jx = sg < 0 ? -hb - P.wallT * 0.75 : hb + P.wallT * 0.3;
      ctx.fillStyle = COL.coolant;
      ctx.fill(rrect(jx * s, (P.yDeck - P.roofSide - 0.05 * B) * s, P.wallT * 0.45 * s, -0.17 * B * s, 0.03 * B * s));
    });
    ctx.fill(rrect(-0.09 * B * s, (P.yRoofPeak - 0.08 * B) * s, 0.18 * B * s, -0.1 * B * s, 0.03 * B * s));
    // ports + flow
    [-1, 1].forEach(side => drawPort(ctx, s, P, side, st));
    // cam carrier space under the cover (cut open)
    const cov = rrect((-hb - P.wallT) * s, P.yCoverTop * s, (B + 2 * P.wallT) * s, (P.coverH + 0.01 * B) * s, 0.08 * B * s);
    ctx.fillStyle = '#16181c'; ctx.fill(cov);
    // valves, springs, tappets, cams
    [-1, 1].forEach(side => drawValvetrain(ctx, s, P, side, st));
    // cover shell (section)
    ctx.strokeStyle = '#4a505a'; ctx.lineWidth = Math.max(2, 0.045 * B * s); ctx.stroke(cov);
    ctx.strokeStyle = COL.outline; ctx.lineWidth = 1; ctx.stroke(cov);
    // spark plug
    drawPlug(ctx, s, P, st);
    ctx.restore();
  }

  function jetPoints(P, n) {
    const pts = [], B = P.B;
    for (let i = 0; i < n; i++) {
      const f = n === 1 ? 0 : (i / (n - 1)) * 2 - 1;
      pts.push([f * 0.36 * B, P.yRoofPeak + (0.2 + 0.12 * (1 - Math.abs(f))) * B]);
    }
    return pts;
  }

  function drawPiston(ctx, s, P, yCrown, lod) {
    const B = P.B, hb = B / 2 - 0.006 * B, yPin = yCrown + P.pinOff, yBot = yPin + P.skirtBelowPin;
    const outer = new Path2D();
    outer.moveTo(-hb * s, yCrown * s); outer.lineTo(hb * s, yCrown * s); outer.lineTo(hb * s, (yCrown + 0.32 * B) * s);
    outer.lineTo((hb - 0.012 * B) * s, yBot * s); outer.lineTo((-hb + 0.012 * B) * s, yBot * s); outer.lineTo(-hb * s, (yCrown + 0.32 * B) * s); outer.closePath();
    ctx.fillStyle = lin(ctx, -hb * s, 0, hb * s, 0, [[0, COL.aluDark], [0.35, COL.alu], [0.7, '#e3e6ea'], [1, COL.aluDark]]);
    ctx.fill(outer);
    // section cut: hollow underside with pin bosses
    if (lod) {
      const inner = new Path2D(), t = 0.06 * B, crownT = 0.1 * B;
      inner.moveTo((-hb + t) * s, yBot * s); inner.lineTo((-hb + t) * s, (yCrown + crownT + 0.05 * B) * s);
      inner.quadraticCurveTo((-hb + t) * s, (yCrown + crownT) * s, (-hb + t + 0.05 * B) * s, (yCrown + crownT) * s);
      inner.lineTo((hb - t - 0.05 * B) * s, (yCrown + crownT) * s);
      inner.quadraticCurveTo((hb - t) * s, (yCrown + crownT) * s, (hb - t) * s, (yCrown + crownT + 0.05 * B) * s);
      inner.lineTo((hb - t) * s, yBot * s); inner.closePath();
      ctx.fillStyle = '#23262b'; ctx.fill(inner);
      // pin bosses
      [-1, 1].forEach(sg => {
        ctx.fillStyle = COL.aluDark; ctx.beginPath();
        ctx.ellipse(sg * 0.2 * B * s, yPin * s, 0.1 * B * s, 0.15 * B * s, 0, 0, 6.3); ctx.fill();
      });
    }
    // ring grooves with rings (seen in section at both edges)
    [0.07, 0.13, 0.19].forEach((f, i) => {
      const y = (yCrown + f * B) * s, hgt = Math.max(1.2, 0.03 * B * s), d = 0.075 * B * s;
      [-1, 1].forEach(sg => {
        const x0 = sg < 0 ? -hb * s : hb * s - d;
        ctx.fillStyle = '#1e2126'; ctx.fillRect(x0, y, d, hgt);
        ctx.fillStyle = i === 2 ? '#7c8591' : '#3a3f47';
        ctx.fillRect(sg < 0 ? x0 - 0.5 : x0 + d * 0.25 + 0.5, y + hgt * 0.12, d * 0.75, hgt * 0.76);
      });
      if (!lod) { ctx.fillStyle = 'rgba(30,33,38,0.6)'; ctx.fillRect(-hb * s, y, 2 * hb * s, Math.max(1, hgt * 0.5)); }
    });
    // crown highlight
    ctx.fillStyle = 'rgba(255,255,255,0.25)'; ctx.fillRect(-hb * s, yCrown * s, 2 * hb * s, Math.max(1, 0.015 * B * s));
    ctx.strokeStyle = COL.outline; ctx.lineWidth = 1; ctx.stroke(outer);
  }

  function drawPort(ctx, s, P, side, st) {
    const B = P.B, hb = B / 2, v = valveFrame(P, side);
    const throatX = v.xs + v.ux * 0.1 * B, throatY = v.ys + v.uy * 0.1 * B;
    const exX = side * (hb + P.wallT + 0.14 * B), exY = v.ys - 0.17 * B;
    const ctrlX = side * (hb + 0.02 * B), ctrlY = exY;
    const w = 0.2 * B;
    const path = new Path2D();
    path.moveTo(exX * s, (exY - w / 2) * s);
    path.quadraticCurveTo(ctrlX * s, (ctrlY - w / 2) * s, (throatX + side * 0.04 * B) * s, (throatY - 0.02 * B) * s);
    path.lineTo((v.xs + side * P.vD * 0.5) * s, v.ys * s); path.lineTo((v.xs - side * P.vD * 0.5) * s, v.ys * s);
    path.lineTo((throatX - side * 0.1 * B) * s, (throatY + 0.03 * B) * s);
    path.quadraticCurveTo((ctrlX - side * 0.08 * B) * s, (ctrlY + w / 2 + 0.02 * B) * s, exX * s, (exY + w / 2) * s);
    path.closePath();
    // manifold flange outside the head
    ctx.fillStyle = '#4a505a';
    ctx.fillRect((side < 0 ? exX - 0.0 * B : exX - 0.05 * B) * s, (exY - w / 2 - 0.05 * B) * s, 0.05 * B * s, (w + 0.1 * B) * s);
    const intake = side < 0;
    ctx.fillStyle = intake ? 'rgba(40,110,150,0.95)' : 'rgba(120,70,30,0.95)';
    ctx.fill(path);
    const vl = valveLift(st.th, side).lift;
    if (vl > 0.02 && st.flow && st.lod) { // gas particles flowing through the open valve
      ctx.save(); ctx.clip(path);
      ctx.fillStyle = intake ? 'rgba(200,240,255,0.9)' : 'rgba(255,200,120,0.9)';
      const n = 9;
      for (let i = 0; i < n; i++) {
        let f = ((st.th / 40 + i / n) % 1 + 1) % 1; if (!intake) f = 1 - f;
        const px = exX + (throatX - exX) * f, py = exY + (throatY - exY) * f * f + (ctrlY - exY) * 2 * f * (1 - f) * 0.6;
        ctx.beginPath(); ctx.arc(px * s, py * s, Math.max(1.2, 0.022 * B * s * vl), 0, 6.3); ctx.fill();
      }
      ctx.restore();
    }
    ctx.strokeStyle = COL.outline; ctx.lineWidth = 1; ctx.stroke(path);
  }

  function drawValvetrain(ctx, s, P, side, st) {
    const B = P.B, v = valveFrame(P, side), { lift, camAng } = valveLift(st.th, side);
    const L = lift * P.vLift;
    const ang = Math.atan2(v.uy, v.ux) + Math.PI / 2;   // rotation so local -y = valve axis up
    ctx.save(); ctx.translate(v.xs * s, v.ys * s); ctx.rotate(ang);
    // local frame: y negative = up along the valve axis; valve moves +y (down) when opening
    const stemL = 0.68 * B, stemW = Math.max(1.5, 0.05 * B * s);
    const yv = L * s;                                    // valve head position
    // guide (in head, cut)
    ctx.fillStyle = '#7b4d3a'; ctx.fillRect(-0.05 * B * s, -0.48 * B * s, 0.1 * B * s, 0.22 * B * s);
    // stem
    ctx.fillStyle = COL.valve; ctx.fillRect(-stemW / 2, yv - stemL * s, stemW, stemL * s);
    // tulip head
    ctx.beginPath(); ctx.moveTo(-stemW / 2, yv - 0.12 * B * s); ctx.quadraticCurveTo(-stemW / 2, yv - 0.02 * B * s, -P.vD / 2 * s, yv - 0.015 * B * s);
    ctx.lineTo(-P.vD / 2 * s, yv + 0.02 * B * s); ctx.lineTo(P.vD / 2 * s, yv + 0.02 * B * s); ctx.lineTo(P.vD / 2 * s, yv - 0.015 * B * s);
    ctx.quadraticCurveTo(stemW / 2, yv - 0.02 * B * s, stemW / 2, yv - 0.12 * B * s); ctx.closePath();
    ctx.fillStyle = side < 0 ? '#d9c79a' : '#c8a070'; ctx.fill(); ctx.strokeStyle = COL.outline; ctx.stroke();
    // spring between seat (fixed) and retainer (moves with valve)
    const ySeat = -0.3 * B * s, yRet = yv - 0.56 * B * s, sw = 0.12 * B * s;
    if (st.lod) {
      ctx.strokeStyle = COL.spring; ctx.lineWidth = Math.max(1.2, 0.022 * B * s); ctx.beginPath();
      const turns = 6;
      for (let i = 0; i <= turns * 2; i++) {
        const y = ySeat + (yRet - ySeat) * i / (turns * 2);
        ctx.lineTo((i % 2 ? sw : -sw), y);
      }
      ctx.stroke();
    } else {
      ctx.fillStyle = COL.spring; ctx.fillRect(-sw, yRet, 2 * sw, ySeat - yRet);
    }
    ctx.fillStyle = COL.steel; ctx.fillRect(-sw * 1.15, yRet - 0.025 * B * s, 2.3 * sw, 0.03 * B * s); // retainer
    // bucket tappet
    const yTap = yv - stemL * s;
    ctx.fillStyle = lin(ctx, -0.12 * B * s, 0, 0.12 * B * s, 0, [[0, COL.steelDark], [0.5, '#b3bac4'], [1, COL.steelDark]]);
    ctx.fillRect(-0.11 * B * s, yTap - 0.09 * B * s, 0.22 * B * s, 0.1 * B * s);
    // camshaft: base circle + lobe, rotating at half crank speed
    const camCy = -(stemL * s) - 0.09 * B * s - P.rb * s;     // fixed in the head (independent of lift)
    ctx.save(); ctx.translate(0, camCy); ctx.rotate(camAng * Math.PI / 180);
    ctx.beginPath();
    for (let k = 0; k <= 72; k++) {
      const phi = k / 72 * 2 * Math.PI - Math.PI;        // 0 = nose pointing down (+y)
      const d = Math.abs(phi), nose = d < Math.PI / 4 ? Math.pow(Math.cos(2 * phi), 1.5) : 0;
      const r = (P.rb + P.vLift * nose) * s;
      ctx.lineTo(r * Math.sin(-phi), r * Math.cos(phi));
    }
    ctx.closePath();
    ctx.fillStyle = lin(ctx, -P.rb * s, 0, P.rb * s, 0, [[0, '#5d6570'], [0.5, '#9ea6b1'], [1, '#5d6570']]); ctx.fill();
    ctx.strokeStyle = COL.outline; ctx.stroke();
    ctx.fillStyle = '#2a2e34'; ctx.beginPath(); ctx.arc(0, 0, 0.035 * B * s + 1, 0, 6.3); ctx.fill();
    ctx.restore();
    ctx.restore();
  }

  function drawPlug(ctx, s, P, st) {
    const B = P.B, x = 0;
    const tip = P.yRoofPeak + 0.005 * B, top = P.yCoverTop + 0.06 * B;
    // threads in the head
    const thrTop = P.yRoofPeak - 0.2 * B;
    ctx.fillStyle = '#9aa1ab'; ctx.fillRect((x - 0.05 * B) * s, thrTop * s, 0.1 * B * s, (tip - thrTop) * s);
    if (st.lod) { ctx.strokeStyle = '#5d6570'; ctx.lineWidth = 1; for (let y = thrTop + 0.02 * B; y < tip; y += 0.025 * B) { ctx.beginPath(); ctx.moveTo((x - 0.05 * B) * s, y * s); ctx.lineTo((x + 0.05 * B) * s, (y + 0.012 * B) * s); ctx.stroke(); } }
    // plug well tube
    ctx.fillStyle = '#2a2e34'; ctx.fillRect((x - 0.075 * B) * s, (P.yHeadTop - 0.02 * B) * s, 0.15 * B * s, (thrTop - P.yHeadTop + 0.02 * B) * s);
    // hex
    ctx.fillStyle = lin(ctx, (x - 0.09 * B) * s, 0, (x + 0.09 * B) * s, 0, [[0, '#6c7480'], [0.5, '#c9ced6'], [1, '#6c7480']]);
    ctx.fillRect((x - 0.07 * B) * s, (thrTop - 0.08 * B) * s, 0.14 * B * s, 0.08 * B * s);
    // ceramic insulator
    ctx.fillStyle = COL.ceramic; ctx.beginPath();
    ctx.moveTo((x - 0.045 * B) * s, (thrTop - 0.08 * B) * s); ctx.lineTo((x - 0.035 * B) * s, (top + 0.04 * B) * s);
    ctx.lineTo((x + 0.035 * B) * s, (top + 0.04 * B) * s); ctx.lineTo((x + 0.045 * B) * s, (thrTop - 0.08 * B) * s); ctx.closePath(); ctx.fill();
    if (st.lod) { ctx.strokeStyle = '#c9c6ba'; for (let i = 1; i < 4; i++) { const y = top + 0.04 * B + i * 0.035 * B; ctx.beginPath(); ctx.moveTo((x - 0.04 * B) * s, y * s); ctx.lineTo((x + 0.04 * B) * s, y * s); ctx.stroke(); } }
    // terminal + boot
    ctx.fillStyle = '#2c2f35'; ctx.fillRect((x - 0.05 * B) * s, (top - 0.02 * B) * s, 0.1 * B * s, 0.07 * B * s);
    ctx.fillStyle = '#c33'; ctx.fillRect((x - 0.02 * B) * s, (top - 0.08 * B) * s, 0.04 * B * s, 0.07 * B * s);
    // ground electrode
    ctx.strokeStyle = '#d0d0d0'; ctx.lineWidth = Math.max(1, 0.015 * B * s);
    ctx.beginPath(); ctx.moveTo((x + 0.04 * B) * s, tip * s); ctx.lineTo((x + 0.04 * B) * s, (tip + 0.03 * B) * s); ctx.lineTo(x * s, (tip + 0.03 * B) * s); ctx.stroke();
    if (st.prechamber) { // pre-chamber cap with nozzle holes
      ctx.fillStyle = '#8d96a3'; ctx.beginPath(); ctx.arc(x * s, (tip + 0.02 * B) * s, 0.06 * B * s, 0, Math.PI); ctx.fill();
    }
    if (st.spark) {
      ctx.fillStyle = '#ffd23f'; ctx.shadowColor = '#ffd23f'; ctx.shadowBlur = 12;
      ctx.beginPath(); ctx.arc(x * s, (tip + 0.02 * B) * s, (st.sparkSmall ? 0.025 : 0.05) * B * s + 2 + Math.random() * 3, 0, 6.3); ctx.fill();
      ctx.shadowBlur = 0;
    }
  }

  // ---------------------------------------------------------------- crankshaft (unrotated; thr = pin angle, rad)
  function drawCrank(ctx, s, P, thr, lod) {
    const B = P.B, a = P.a;
    const px = a * Math.sin(thr), py = -a * Math.cos(thr);
    // counterweight (opposite the pin)
    ctx.save(); ctx.rotate(thr);
    const cw = new Path2D();
    cw.moveTo(0, 0); cw.arc(0, 0, P.crankR * s, Math.PI / 2 - 1.05 + 0, Math.PI / 2 + 1.05); cw.closePath();
    ctx.fillStyle = lin(ctx, 0, 0, 0, P.crankR * s, [[0, '#4d545e'], [1, '#2c3037']]); ctx.fill(cw);
    ctx.strokeStyle = COL.outline; ctx.stroke(cw);
    // web from main journal to crank pin
    const web = new Path2D();
    web.moveTo(-(P.rj + 0.06 * B) * s, 0); web.lineTo(-(P.rp + 0.05 * B) * s, -a * s);
    web.arc(0, -a * s, (P.rp + 0.05 * B) * s, Math.PI, 0); web.lineTo((P.rj + 0.06 * B) * s, 0);
    web.arc(0, 0, (P.rj + 0.06 * B) * s, 0, Math.PI); web.closePath();
    ctx.fillStyle = lin(ctx, -P.rj * s, 0, P.rj * s, 0, [[0, '#59606b'], [0.5, '#8c949f'], [1, '#59606b']]); ctx.fill(web);
    ctx.strokeStyle = COL.outline; ctx.stroke(web);
    ctx.restore();
    // main bearing shell + journal
    ctx.fillStyle = '#c69b4a'; ctx.beginPath(); ctx.arc(0, 0, (P.rj + 0.018 * B) * s, 0, 6.3); ctx.fill();
    ctx.fillStyle = '#a7aeb8'; ctx.beginPath(); ctx.arc(0, 0, P.rj * s, 0, 6.3); ctx.fill();
    ctx.fillStyle = '#3b4048'; ctx.beginPath(); ctx.arc(0, 0, P.rj * 0.35 * s, 0, 6.3); ctx.fill();
    return { px, py };
  }

  // ---------------------------------------------------------------- connecting rod (rotated frame of its cylinder)
  function drawRod(ctx, s, P, st) {
    const B = P.B, a = P.a;
    ctx.save(); ctx.rotate((st.bank || 0) * Math.PI / 180);
    const pinY = P.yDeck + st.x + P.pinOff;
    const thr = st.th * Math.PI / 180;
    const cx = a * Math.sin(thr), cy = -a * Math.cos(thr);
    if (st.broken) {
      ctx.strokeStyle = '#ff4545'; ctx.lineWidth = Math.max(4, 0.14 * B * s); ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(cx * s, cy * s); ctx.lineTo((cx + 0.9 * B) * s, (cy - 0.5 * P.L) * s); ctx.stroke();
      ctx.restore(); return;
    }
    const dx = cx - 0, dy = cy - pinY, len = Math.hypot(dx, dy), ang = Math.atan2(dy, dx) - Math.PI / 2;
    ctx.save(); ctx.translate(0, pinY * s); ctx.rotate(ang);
    // local: small end at (0,0), big end at (0, len)
    const re = 0.13 * B, rb = P.rp + 0.07 * B, w0 = 0.09 * B, w1 = 0.16 * B;
    const body = new Path2D();
    body.moveTo(-w0 * s, 0); body.lineTo(-w1 * s, (len - rb * 0.8) * s); body.lineTo(w1 * s, (len - rb * 0.8) * s); body.lineTo(w0 * s, 0); body.closePath();
    ctx.fillStyle = lin(ctx, -w1 * s, 0, w1 * s, 0, [[0, COL.steelDark], [0.5, '#aeb6c1'], [1, COL.steelDark]]);
    ctx.fill(body); ctx.strokeStyle = COL.outline; ctx.stroke(body);
    if (st.lod) { // I-beam web channel
      ctx.fillStyle = 'rgba(40,44,50,0.55)';
      ctx.beginPath(); ctx.moveTo(-0.035 * B * s, (re + 0.03 * B) * s); ctx.lineTo(-0.07 * B * s, (len - rb - 0.02 * B) * s);
      ctx.lineTo(0.07 * B * s, (len - rb - 0.02 * B) * s); ctx.lineTo(0.035 * B * s, (re + 0.03 * B) * s); ctx.closePath(); ctx.fill();
    }
    // small end eye + bushing
    ctx.fillStyle = '#9aa3ae'; ctx.beginPath(); ctx.arc(0, 0, re * s, 0, 6.3); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#c69b4a'; ctx.beginPath(); ctx.arc(0, 0, 0.1 * B * s, 0, 6.3); ctx.fill();
    // big end + cap + bolts
    ctx.fillStyle = lin(ctx, -rb * s, 0, rb * s, 0, [[0, COL.steelDark], [0.5, '#a3abb6'], [1, COL.steelDark]]);
    ctx.beginPath(); ctx.arc(0, len * s, (rb + 0.04 * B) * s, 0, 6.3); ctx.fill(); ctx.stroke();
    ctx.strokeStyle = '#2a2e34'; ctx.lineWidth = Math.max(1, 0.012 * B * s);
    ctx.beginPath(); ctx.moveTo(-(rb + 0.04 * B) * s, len * s); ctx.lineTo((rb + 0.04 * B) * s, len * s); ctx.stroke();
    if (st.lod) {
      ctx.fillStyle = '#4b525c';
      [-1, 1].forEach(sg => ctx.fillRect((sg * (P.rp + 0.035 * B) - 0.018 * B) * s, (len - 0.1 * B) * s, 0.036 * B * s, 0.2 * B * s));
    }
    // bearing shell + crank pin
    ctx.fillStyle = '#c69b4a'; ctx.beginPath(); ctx.arc(0, len * s, (P.rp + 0.012 * B) * s, 0, 6.3); ctx.fill();
    ctx.fillStyle = '#b8bfc9'; ctx.beginPath(); ctx.arc(0, len * s, P.rp * s, 0, 6.3); ctx.fill();
    ctx.fillStyle = '#5d6570'; ctx.beginPath(); ctx.arc(0, len * s, P.rp * 0.3 * s, 0, 6.3); ctx.fill();
    // wrist pin on top
    ctx.fillStyle = '#d5d9df'; ctx.beginPath(); ctx.arc(0, 0, 0.085 * B * s, 0, 6.3); ctx.fill();
    ctx.fillStyle = '#4b525c'; ctx.beginPath(); ctx.arc(0, 0, 0.045 * B * s, 0, 6.3); ctx.fill();
    ctx.restore();
    ctx.restore();
  }

  // ---------------------------------------------------------------- whole single-bank engine helper
  // Draw one complete cylinder + crank at (ox, oy) = crank centre in px.
  function drawSingle(ctx, s, P, st, ox, oy, opts = {}) {
    ctx.save(); ctx.translate(ox, oy);
    drawCrankcase(ctx, s, P, { lod: st.lod, phase: st.th });
    drawCylinder(ctx, s, P, st);
    drawCrank(ctx, s, P, st.th * Math.PI / 180 + (st.bank || 0) * Math.PI / 180, st.lod);
    drawRod(ctx, s, P, st);
    ctx.restore();
  }

  return { COL, dims, tempColor, valveLift, valveFrame, drawCrankcase, drawCylinder, drawCrank, drawRod, drawSingle, drawPiston, fillCut, rect, rrect, lin, hatch };
})();
