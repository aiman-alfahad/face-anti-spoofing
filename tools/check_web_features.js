#!/usr/bin/env node
/* Check that the JavaScript in docs/index.html computes the same features and
   scores as the Python code, on the reference images written by
   tools/export_web_model.py.

       node tools/check_web_features.js

   - LBP histograms (354 values) must match EXACTLY;
   - FFT features (9 values) must match to 1e-9;
   - the SVM score from the embedded (9-significant-digit) weights must match
     the Python score to 1e-5.
   It also runs the JS synthetic generator and reports how the embedded model
   classifies those images (informative only; the JS generator is a simplified
   port, so these numbers are NOT the model's test metrics). */
"use strict";
const fs = require("fs");
const path = require("path");
const root = path.join(__dirname, "..");
const html = fs.readFileSync(path.join(root, "docs", "index.html"), "utf8");
function script(id) {
  const m = html.match(new RegExp('<script id="' + id + '">([\\s\\S]*?)</script>'));
  if (!m) throw new Error("script #" + id + " not found");
  return m[1];
}
const env = new Function(script("fas-data") + "\n" + script("fas-core") +
  "\nreturn {FAS: FAS, MODEL: FAS_MODEL, RESULTS: FAS_RESULTS};")();
const { FAS, MODEL } = env;
if (!MODEL || !env.RESULTS) { console.error("FAIL: model/results not embedded (run tools/export_web_model.py)"); process.exit(1); }

const ref = JSON.parse(fs.readFileSync(path.join(__dirname, "web_reference.json"), "utf8"));
let ok = true;
for (const r of ref.references) {
  const rgb = new Uint8Array(Buffer.from(r.rgb_base64, "base64"));
  const f = FAS.features(rgb);
  if (f.length !== r.features.length) { console.error(`FAIL ${r.kind}: length ${f.length} != ${r.features.length}`); ok = false; continue; }
  let lbpExact = 0, lbpMax = 0, fftMax = 0;
  for (let i = 0; i < f.length; i++) {
    const d = Math.abs(f[i] - r.features[i]);
    if (i < 354) { if (f[i] === r.features[i]) lbpExact++; lbpMax = Math.max(lbpMax, d); }
    else fftMax = Math.max(fftMax, d);
  }
  const s = FAS.score(f, MODEL), ds = Math.abs(s - r.score);
  const pass = lbpExact === 354 && fftMax < 1e-9 && ds < 1e-5;
  ok = ok && pass;
  console.log(`${pass ? "PASS" : "FAIL"} ${r.kind.padEnd(9)} LBP bins identical ${lbpExact}/354 (max |diff| ${lbpMax.toExponential(2)}), ` +
              `FFT max |diff| ${fftMax.toExponential(2)}, score JS ${s.toFixed(6)} vs Python ${r.score.toFixed(6)} (|diff| ${ds.toExponential(2)})`);
}

// informative: embedded model on JS-generated images
const strength = parseFloat(process.argv[2] || "1.2"), n = parseInt(process.argv[3] || "100", 10);
const acc = { bona_fide: 0, print: 0, replay: 0 };
for (let k = 0; k < n; k++) {
  const t = FAS.generateTriplet(1000 + k, strength);
  for (const kind of Object.keys(acc)) {
    const live = FAS.score(FAS.features(t[kind]), MODEL) >= MODEL.threshold;
    if ((kind === "bona_fide") === live) acc[kind]++;
  }
}
console.log(`info: JS generator, strength ${strength}, ${n} faces: correct bona fide ${acc.bona_fide}/${n}, ` +
            `print ${acc.print}/${n}, replay ${acc.replay}/${n}`);
console.log(ok ? "ALL REFERENCE CHECKS PASSED" : "REFERENCE CHECK FAILED");
process.exit(ok ? 0 : 1);
