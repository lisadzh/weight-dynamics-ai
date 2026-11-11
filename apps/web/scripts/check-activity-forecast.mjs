/** Contract checks using the installed TypeScript compiler; no extra packages. */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const require = createRequire(import.meta.url);
const temporary = mkdtempSync(join(tmpdir(), "weight-ai-activity-check-"));
try {
  const compiler = require.resolve("typescript/lib/tsc.js");
  const source = fileURLToPath(new URL("../src/activityForecastData.ts", import.meta.url));
  execFileSync(process.execPath, [
    compiler, source, "--target", "ES2022", "--module", "ESNext",
    "--moduleResolution", "Bundler", "--skipLibCheck", "--strict", "--outDir", temporary,
  ], { stdio: "inherit", cwd: temporary });
  writeFileSync(join(temporary, "package.json"), '{"type":"module"}');
  const api = await import(pathToFileURL(join(temporary, "activityForecastData.js")).href);
  let count = 0;
  const check = (run) => { run(); count += 1; };
  const id = "00000000-0000-4000-8000-000000000001";
  const expected = { name: "watch", kind: "wearable_export", timezone: "UTC" };
  const context = {
    source_kind: "wearable_export", source_name: "watch", timezone_name: "UTC",
    window_start: "2026-11-04", window_end: "2026-11-10", used_import_ids: [id],
    observed_calendar_days: 7, has_complete_means: true,
    availability_policy: "not_before_import_receipt",
    features: Object.fromEntries(api.ACTIVITY_METRICS.flatMap(({ key }, i) => [
      [`activity_${key}_mean_7`, [180, 0, 5, 600][i]],
      [`activity_${key}_observed_days_7`, 7],
    ])),
  };
  const preview = {
    ...structuredClone(context), mode: "preview_only", feature_schema: "pmdata_activity_v1",
    cutoff: "2026-11-11T12:00:00Z", lag_days: 1,
  };
  const forecast = {
    model_contract: {
      source_kind: "pmdata", source_name: "pmdata_v08_fold3_WA", feature_group: "WA",
      feature_schema: "pmdata_numeric_v1", activity_lag_days: 1,
      target_definition: "weight_change_from_latest_kg",
    },
    model_kind: "random_forest", artifact_format_version: 1,
    generated_at: "2026-11-11T12:00:00Z", feature_date: "2026-11-11",
    target_date: "2026-11-18", horizon_days: 7, predicted_weight_kg: 74.02,
    persistence_weight_kg: 74.15, prediction_change_from_latest_kg: -0.13,
    observed_weight_days_14: 5, latest_weight_age_days: 0,
    activity_context: { ...structuredClone(context), missing_activity_mean_features: [] },
  };
  check(() => assert(api.validPreview(preview, expected)));
  check(() => assert(api.validActivityForecast(forecast, expected)));
  check(() => {
    const partial = structuredClone(preview);
    partial.features.activity_lightly_active_minutes_mean_7 = null;
    partial.features.activity_lightly_active_minutes_observed_days_7 = 4;
    partial.has_complete_means = false;
    assert(api.validPreview(partial, expected));
    assert.equal(api.categoryValues(partial.features, "moderately_active_minutes").mean, 0);
    assert.equal(api.categoryValues(partial.features, "lightly_active_minutes").mean, null);
  });
  check(() => {
    const missing = structuredClone(preview);
    missing.features.activity_lightly_active_minutes_mean_7 = 0;
    missing.features.activity_lightly_active_minutes_observed_days_7 = 4;
    assert(!api.validPreview(missing, expected));
  });
  check(() => assert(!api.validPreview(preview, { ...expected, kind: "synthetic_demo" })));
  check(() => assert(!api.validPreview(preview, { ...expected, name: "another" })));
  check(() => assert(!api.validPreview(preview, { ...expected, timezone: "Etc/UTC" })));
  check(() => {
    const malformed = structuredClone(preview);
    malformed.cutoff = "2026-11-11T12:00:00";
    assert(!api.validPreview(malformed, expected));
  });
  check(() => {
    const badWindow = structuredClone(preview);
    badWindow.window_start = "2026-11-05";
    assert(!api.validPreview(badWindow, expected));
  });
  check(() => {
    const bad = structuredClone(forecast);
    bad.predicted_weight_kg += 1;
    assert(!api.validActivityForecast(bad, expected));
  });
  check(() => {
    const bad = structuredClone(forecast);
    bad.target_date = "2026-11-19";
    assert(!api.validActivityForecast(bad, expected));
  });
  check(() => {
    const bad = structuredClone(forecast);
    bad.model_contract.feature_group = "W";
    assert(!api.validActivityForecast(bad, expected));
  });
  check(() => {
    const bad = structuredClone(forecast);
    bad.activity_context.features.activity_lightly_active_minutes_mean_7 = null;
    bad.activity_context.features.activity_lightly_active_minutes_observed_days_7 = 0;
    bad.activity_context.has_complete_means = false;
    assert(!api.validActivityForecast(bad, expected));
    bad.activity_context.missing_activity_mean_features = ["activity_lightly_active_minutes_mean_7"];
    assert(api.validActivityForecast(bad, expected));
  });
  check(() => {
    const empty = structuredClone(preview);
    empty.used_import_ids = [];
    empty.observed_calendar_days = 0;
    empty.has_complete_means = false;
    for (const { key } of api.ACTIVITY_METRICS) {
      empty.features[`activity_${key}_mean_7`] = null;
      empty.features[`activity_${key}_observed_days_7`] = 0;
    }
    assert(api.validPreview(empty, expected));
    assert(!api.hasReadyMean(empty.features));
  });
  check(() => {
    const receipt = {
      id, source_kind: "synthetic_demo", source_name: "activity_demo_v1",
      source_sha256: "a".repeat(64), timezone_name: "UTC", source_rows: 8,
      received_at: "2026-11-11T12:00:00Z", availability_basis: "synthetic",
    };
    assert(api.validImport(receipt));
    assert(!api.validImport({ ...receipt, availability_basis: "recorded" }));
  });
  check(() => {
    const lines = api.demoActivityCSV("Europe/Kyiv", new Date("2026-11-11T23:30:00Z")).trim().split("\r\n");
    assert.equal(lines.length, 9);
    assert.equal(lines[1].split(",")[0], "2026-11-04");
    assert.equal(lines[8].split(",")[0], "2026-11-11");
    for (const line of lines.slice(1)) {
      const cells = line.split(",");
      assert.equal(cells.length, 9);
      assert.deepEqual(cells.slice(-3), ["synthetic_demo", "activity_demo_v1", "synthetic"]);
    }
  });
  check(() => {
    const malformed = structuredClone(preview);
    malformed.features.activity_sedentary_minutes_mean_7 = Infinity;
    assert(!api.validPreview(malformed, expected));
  });
  const conflict = await api.activityError(new Response("{}", { status: 409 }), "import");
  check(() => assert(conflict.includes("не перезаписуються")));
  const unavailable = await api.activityError(
    new Response(JSON.stringify({ detail: { code: "research_activity_model_not_configured" } }),
      { status: 503 }), "forecast");
  check(() => assert(unavailable.includes("ще не налаштована")));
  console.log(`PASS: ${count} activity UI contract checks.`);
} finally {
  rmSync(temporary, { recursive: true, force: true });
}
