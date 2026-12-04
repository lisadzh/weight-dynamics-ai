import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
const require = createRequire(import.meta.url);
const temporary = mkdtempSync(join(tmpdir(), "weight-ai-overview-"));
try {
  execFileSync(process.execPath, [require.resolve("typescript/lib/tsc.js"),
    fileURLToPath(new URL("../src/overviewData.ts", import.meta.url)),
    "--target", "ES2022", "--module", "ESNext", "--moduleResolution", "Bundler",
    "--skipLibCheck", "--strict", "--outDir", temporary,
  ], { stdio: "inherit", cwd: temporary });
  writeFileSync(join(temporary, "package.json"), '{"type":"module"}');
  const api = await import(pathToFileURL(join(temporary, "overviewData.js")).href);
  let count = 0;
  const check = (run) => { run(); count++; };
  const now = new Date("2026-11-12T12:00:00Z");
  const row = (id, measured_at, weight_kg = "74.15") => ({ id, measured_at, weight_kg, note: null });
  const valid = row("1", "2026-11-12T08:00:00Z");
  check(() => assert(api.validMeasurement(valid)));
  check(() => assert(!api.validMeasurement({ ...valid, weight_kg: "" })));
  check(() => assert(!api.validMeasurement({ ...valid, weight_kg: "NaN" })));
  check(() => assert(!api.validMeasurement({ ...valid, weight_kg: "19.99" })));
  check(() => assert(!api.validMeasurement({ ...valid, weight_kg: "500.01" })));
  check(() => assert(!api.validMeasurement({ ...valid, measured_at: "2026-11-12T08:00:00" })));
  check(() => assert(!api.validMeasurement({ ...valid, note: 3 })));
  check(() => assert(!api.validMeasurement(null)));
  check(() => {
    const result = api.summarizeOverview([], now, "UTC");
    assert.equal(result.mean7, null); assert.equal(result.observedDays14, 0); assert.equal(result.recent.length, 0);
  });
  check(() => {
    const result = api.summarizeOverview([row("1", "2026-11-12T08:00:00Z", "80"),
      row("2", "2026-11-12T09:00:00Z", "100"), row("3", "2026-11-11T08:00:00Z", "50")], now, "UTC");
    assert.equal(result.mean7, 70); assert.equal(result.observedDays7, 2); assert.equal(result.observedDays14, 2);
  });
  check(() => {
    const result = api.summarizeOverview([row("1", "2026-11-12T12:00:01Z")], now, "UTC");
    assert.equal(result.recent.length, 0);
  });
  check(() => {
    const result = api.summarizeOverview([row("13", "2026-10-30T08:00:00Z"), row("14", "2026-10-29T08:00:00Z")], now, "UTC");
    assert.equal(result.recent.length, 1); assert.equal(result.recent[0].id, "13"); assert.equal(result.mean7, null);
  });
  check(() => {
    const result = api.summarizeOverview([row("6", "2026-11-06T08:00:00Z"), row("7", "2026-11-05T08:00:00Z")], now, "UTC");
    assert.equal(result.observedDays7, 1); assert.equal(result.observedDays14, 2);
  });
  check(() => {
    const rows = [row("old", "2026-11-11T08:00:00Z"), valid];
    const result = api.summarizeOverview(rows, now, "UTC");
    assert.equal(result.recent[0].id, "1"); assert.equal(rows[0].id, "old");
  });
  check(() => {
    const instant = new Date("2026-11-11T23:30:00Z");
    assert.equal(api.dayNumber(instant, "Europe/Berlin") - api.dayNumber(instant, "UTC"), 1);
  });
  check(() => {
    const result = api.summarizeOverview([row("a", "2026-10-25T00:30:00Z"), row("b", "2026-10-25T01:30:00Z")], new Date("2026-10-25T12:00:00Z"), "Europe/Berlin");
    assert.equal(result.observedDays14, 1); assert.equal(result.observedDays7, 1);
  });
  check(() => {
    const result = api.summarizeOverview([valid], now, "UTC");
    assert.equal(result.mean7, 74.15); assert.equal(result.observedDays7, 1);
  });
  check(() => assert(api.validMeasurement(row("zero", "2026-11-12T08:00:00+00:00", "20.00"))));
  console.log(`PASS: ${count} overview validation and calendar checks.`);
} finally { rmSync(temporary, { recursive: true, force: true }); }
