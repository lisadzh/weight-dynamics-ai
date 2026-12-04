/** Data and visibility-rule checks; no browser or additional dependencies. */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
const require = createRequire(import.meta.url);
const directory = mkdtempSync(join(tmpdir(), "weight-ai-support-"));
let count = 0;
const check = (run) => { run(); count++; };
try {
  execFileSync(process.execPath, [require.resolve("typescript/lib/tsc.js"),
    fileURLToPath(new URL("../src/supportData.ts", import.meta.url)),
    "--target", "ES2022", "--module", "ESNext", "--moduleResolution", "Bundler",
    "--skipLibCheck", "--strict", "--outDir", directory,
  ], { stdio: "inherit", cwd: directory });
  writeFileSync(join(directory, "package.json"), '{"type":"module"}');
  const api = await import(pathToFileURL(join(directory, "supportData.js")).href);
  const card = {
    policy_version: "support_rules_v1", generated_at: "2026-11-11T12:00:00Z",
    preferences: { enabled: true, hidden_tip_ids: [], revision: 1, last_shown_at: null },
    status: "available", offer_token: "signed-test-offer", expires_at: "2026-11-11T12:05:00Z",
    tip: { id: "start_history", title: "Початок", body: "Текст", action_label: "Переглянути",
      action_section: "weight", why: "Доступних дат поки немає", evidence_role: "design_rationale_only",
      evidence: [{ id: "nahumshani2018", title: "Design principles", year: 2018,
        url: "https://pubmed.ncbi.nlm.nih.gov/27663578/", evidence_role: "design_rationale" }],
    },
  };
  check(() => assert(api.validSupportCard(card)));
  check(() => assert(!api.validSupportCard({ ...card, policy_version: "other" })));
  check(() => assert(!api.validSupportCard({ ...card, preferences: { ...card.preferences, enabled: false } })));
  check(() => assert(!api.validSupportCard({ ...card, offer_token: null })));
  check(() => assert(!api.validSupportCard({ ...card, expires_at: card.generated_at })));
  check(() => assert(!api.validSupportCard({ ...card, generated_at: "2026-11-11T12:00:00" })));
  check(() => assert(!api.validSupportCard({ ...card, tip: { ...card.tip, action_section: "external" } })));
  check(() => assert(!api.validSupportCard({ ...card, tip: { ...card.tip, evidence: [
    { ...card.tip.evidence[0], url: "javascript:alert(1)" },
  ] } })));
  check(() => assert(!api.validSupportCard({ ...card, status: "cooldown" })));
  check(() => assert(api.validSupportCard({ ...card, status: "cooldown", tip: null, offer_token: null, expires_at: null })));
  check(() => assert(api.validSupportCard({ ...card, status: "disabled", tip: null, offer_token: null, expires_at: null,
    preferences: { ...card.preferences, enabled: false } })));
  check(() => assert(!api.validSupportPreferences({ ...card.preferences, revision: -1 })));
  check(() => assert(!api.validSupportPreferences({ ...card.preferences, enabled: "true" })));
  check(() => assert.equal(api.supportCardURL(null), "/api/v1/support/card"));
  check(() => {
    const url = new URL(api.supportCardURL({ source_name: "watch & personal", source_kind: "wearable_export" }), "https://example.test");
    assert.equal(url.searchParams.get("source_name"), "watch & personal");
    assert.equal(url.searchParams.get("source_kind"), "wearable_export");
  });
  check(() => assert(api.validSupportView({ recorded: true, already_recorded: false, shown_at: card.generated_at })));
  check(() => assert(api.validSupportView({ recorded: false, already_recorded: true, shown_at: card.generated_at })));
  check(() => assert(!api.validSupportView({ recorded: true, already_recorded: true, shown_at: card.generated_at })));
  check(() => assert(!api.validSupportView({ recorded: false, already_recorded: false, shown_at: card.generated_at })));
  check(() => assert(!api.validSupportView({ recorded: "true", already_recorded: false, shown_at: card.generated_at })));
  check(() => assert(!api.validSupportView({ recorded: true, already_recorded: false, shown_at: "2026-11-12T12:00:00" })));
  function visibilityFixture() {
    let callback, listener, next = 0, fired = 0, disconnected = false;
    const timers = new Map();
    const element = {};
    const env = {
      document: { visibilityState: "visible", addEventListener(_, value) { listener = value; },
        removeEventListener() { listener = null; } },
      setTimeout(run, delay) { assert.equal(delay, 1000); timers.set(++next, run); return next; },
      clearTimeout(key) { timers.delete(key); },
      IntersectionObserver: class {
        constructor(value, options) { callback = value; assert.deepEqual(options.threshold, [0, 0.5]); }
        observe(target) { assert.equal(target, element); }
        disconnect() { disconnected = true; }
      },
    };
    const cleanup = api.observeSupportView(element, () => fired++, env);
    return {
      ratio(value) { callback([{ target: element, isIntersecting: value > 0, intersectionRatio: value }]); },
      hidden(value) { env.document.visibilityState = value ? "hidden" : "visible"; listener?.(); },
      tick() { const pending = [...timers.values()]; timers.clear(); pending.forEach((run) => run()); },
      count: () => fired, timers: () => timers.size, disconnected: () => disconnected, cleanup,
    };
  }
  check(() => { const x = visibilityFixture(); x.ratio(.49); x.tick(); assert.equal(x.count(), 0); x.cleanup(); });
  check(() => { const x = visibilityFixture(); x.ratio(.5); assert.equal(x.count(), 0); x.tick(); assert.equal(x.count(), 1); x.ratio(1); x.tick(); assert.equal(x.count(), 1); x.cleanup(); });
  check(() => { const x = visibilityFixture(); x.ratio(1); x.ratio(0); assert.equal(x.timers(), 0); x.tick(); assert.equal(x.count(), 0); x.cleanup(); });
  check(() => { const x = visibilityFixture(); x.hidden(true); x.ratio(1); x.tick(); assert.equal(x.count(), 0); x.hidden(false); x.tick(); assert.equal(x.count(), 1); x.cleanup(); });
  check(() => { const x = visibilityFixture(); x.ratio(1); x.hidden(true); assert.equal(x.timers(), 0); x.tick(); assert.equal(x.count(), 0); x.cleanup(); });
  check(() => { const x = visibilityFixture(); x.ratio(1); x.cleanup(); x.tick(); assert.equal(x.count(), 0); assert(x.disconnected()); });
  console.log(`PASS: ${count} support data and visibility checks.`);
} finally { rmSync(directory, { recursive: true, force: true }); }
