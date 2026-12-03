#!/usr/bin/env node
/**
 * sim-report — résumé agrégé du JSONL de télémétrie sim-logger (Jalon 2).
 *
 * Usage : node scripts/sim-report.mjs [chemin-jsonl] [--json]
 *
 * Lit compact-metrics.jsonl (ou le chemin passé en argument) et produit un
 * résumé concis par provider/model, directement copiable dans le champ
 * `observed` de HARNESS_SIM.json : nombre de compactions, ratio de compression
 * moyen/médian, taux de hit KV cache avant vs juste après compaction (delta
 * d'invalidation), bilan compaction thrashing, part de <retained-read> stale
 * et appels moyens context_lookup / context_expand par tour post-compaction.
 * Sans dépendance.
 */

import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { resolveTelemetryPath, telemetryEnabled } from "../extensions/hybrid/sim-logger.mjs";

export function parseJsonl(text) {
  const events = [];
  let malformed = 0;
  for (const line of String(text ?? "").split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      const event = JSON.parse(trimmed);
      if (event && typeof event === "object" && !Array.isArray(event)) events.push(event);
      else malformed++;
    } catch {
      malformed++;
    }
  }
  return { events, malformed };
}

export function mean(values) {
  const finite = values.filter((v) => Number.isFinite(v));
  return finite.length ? finite.reduce((a, b) => a + b, 0) / finite.length : null;
}

export function median(values) {
  const finite = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (!finite.length) return null;
  const mid = finite.length >> 1;
  return finite.length % 2 ? finite[mid] : (finite[mid - 1] + finite[mid]) / 2;
}

const r4 = (v) => (v === null || !Number.isFinite(v) ? null : Math.round(v * 10000) / 10000);

export function aggregateByModel(events) {
  const groups = new Map();
  for (const event of events) {
    if (!event || typeof event !== "object") continue;
    const key = `${event.provider ?? "?"}/${event.model ?? "?"}`;
    if (!groups.has(key)) groups.set(key, { compactions: [], postTurns: [] });
    const group = groups.get(key);
    if (event.type === "compaction") group.compactions.push(event);
    else if (event.type === "post_compaction_turn") group.postTurns.push(event);
  }
  const out = [];
  for (const [model, group] of groups) {
    const compactions = group.compactions, postTurns = group.postTurns;
    const ratios = compactions.map((e) => e.compressionRatio);
    const pre = compactions.map((e) => e.preCompactionCacheHitRatio);
    const post = postTurns.map((e) => e.cacheHitRatio);
    const preAvg = mean(pre), postAvg = mean(post);
    const thrash = compactions.filter((e) => e.thrashingSuspected === true);
    const staleTotal = compactions.reduce((a, e) => a + (Number.isFinite(e.staleReadsTotal) ? e.staleReadsTotal : 0), 0);
    const retainedTotal = compactions.reduce((a, e) => a + (Number.isFinite(e.retainedReadsTotal) ? e.retainedReadsTotal : 0), 0);
    out.push({
      model,
      compactions: compactions.length,
      postTurns: postTurns.length,
      compressionRatio: { avg: r4(mean(ratios)), median: r4(median(ratios)), n: ratios.filter(Number.isFinite).length },
      cacheHit: {
        preAvg: r4(preAvg),
        postAvg: r4(postAvg),
        delta: preAvg !== null && postAvg !== null ? r4(postAvg - preAvg) : null,
      },
      thrashing: {
        count: thrash.length,
        rate: compactions.length ? r4(thrash.length / compactions.length) : null,
        medianTurnsSinceLastCompact: r4(median(compactions.map((e) => e.turnsSinceLastCompact))),
        medianGrowthRatio: r4(median(compactions.map((e) => e.growthSinceLastCompactRatio))),
        avgPostCompactFillRatio: r4(mean(postTurns.map((e) => e.postCompactFillRatio))),
      },
      recovery: {
        staleReadsTotal: staleTotal,
        retainedReadsTotal: retainedTotal,
        staleShare: retainedTotal > 0 ? r4(staleTotal / retainedTotal) : null,
        contextLookupCallsAvg: r4(mean(postTurns.map((e) => e.contextLookupCalls))),
        contextExpandCallsAvg: r4(mean(postTurns.map((e) => e.contextExpandCalls))),
        postTurns: postTurns.length,
      },
    });
  }
  return out;
}

export function formatReport(aggregates, meta = {}) {
  const lines = [];
  lines.push(`sim-report — ${meta.file ?? "(stdin)"}: ${meta.events ?? 0} event(s), ${meta.malformed ?? 0} malformed line(s)${meta.disabled ? " [telemetry disabled]" : ""}`);
  if (!aggregates.length) lines.push("(no compaction events)");
  for (const agg of aggregates) {
    lines.push(`model ${agg.model}: ${agg.compactions} compaction(s), ${agg.postTurns} post-compaction turn(s)`);
    lines.push(`  compression ratio: avg ${agg.compressionRatio.avg ?? "n/a"} (median ${agg.compressionRatio.median ?? "n/a"}, n=${agg.compressionRatio.n})`);
    lines.push(`  KV cache hit: pre ${agg.cacheHit.preAvg ?? "n/a"} -> post ${agg.cacheHit.postAvg ?? "n/a"} (delta ${agg.cacheHit.delta ?? "n/a"})`);
    lines.push(`  thrashing: ${agg.thrashing.count}/${agg.compactions} (${agg.thrashing.rate ?? "n/a"}); median turns since last compact ${agg.thrashing.medianTurnsSinceLastCompact ?? "n/a"}; median growth ${agg.thrashing.medianGrowthRatio ?? "n/a"}; avg post-compact fill ${agg.thrashing.avgPostCompactFillRatio ?? "n/a"}`);
    lines.push(`  recovery: stale reads ${agg.recovery.staleReadsTotal}/${agg.recovery.retainedReadsTotal} (${agg.recovery.staleShare ?? "n/a"}); context_lookup avg ${agg.recovery.contextLookupCallsAvg ?? "n/a"}, context_expand avg ${agg.recovery.contextExpandCallsAvg ?? "n/a"} per post-compaction turn (n=${agg.recovery.postTurns})`);
  }
  return lines.join("\n");
}

function main() {
  const args = process.argv.slice(2);
  const json = args.includes("--json");
  const pathArg = args.find((a) => !a.startsWith("--"));
  const file = pathArg || resolveTelemetryPath();
  let text = "";
  try {
    text = readFileSync(file, "utf8");
  } catch (err) {
    console.error(`sim-report: cannot read ${file}: ${err?.code ?? err?.message ?? err}`);
    process.exit(1);
  }
  const { events, malformed } = parseJsonl(text);
  const aggregates = aggregateByModel(events);
  if (json) {
    console.log(JSON.stringify({ file, events: events.length, malformed, byModel: aggregates }, null, 2));
  } else {
    console.log(formatReport(aggregates, { file, events: events.length, malformed, disabled: !telemetryEnabled() }));
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
