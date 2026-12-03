import test from "node:test";
import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  SimLogger, shortHash, resolveTelemetryPath, telemetryEnabled, estTokensFromChars,
  computeCompressionRatio, turnCacheHitRatio, averageCacheHitRatio, countAssistantTurns,
  computeGrowthRatio, assessThrashing, countStubDomains, sanitizeEvent, simLogger,
} from "../extensions/hybrid/sim-logger.mjs";
import { parseJsonl, mean, median, aggregateByModel, formatReport } from "../scripts/sim-report.mjs";

// ---------------------------------------------------------------------------
// Fixtures : entrées de branche minimales (même forme que les sessions Pi)
// ---------------------------------------------------------------------------

const assistantEntry = (id, usage, content = []) => ({
  id,
  type: "message",
  message: { role: "assistant", provider: "glm", model: "GLM-5.3-Flash", stopReason: "toolUse", usage, content },
});
const userEntry = (id) => ({ id, type: "message", message: { role: "user", content: [{ type: "text", text: "next" }] } });
const toolResultEntry = (id, callId, text, isError = false) => ({
  id,
  type: "message",
  message: { role: "toolResult", toolCallId: callId, toolName: "bash", isError, content: [{ type: "text", text }] },
});
const bashCall = (callId, command) => ({ type: "toolCall", id: callId, name: "bash", arguments: { command } });
const compactionEntry = (id, { summary = "", tokensBefore = 1000, firstKeptEntryId = "keep" } = {}) => ({
  id,
  type: "compaction",
  summary,
  tokensBefore,
  firstKeptEntryId,
});

function tmpFile(dir, name = "compact-metrics.jsonl") {
  return path.join(dir, name);
}

function loggerFor(file, extraEnv = {}) {
  return new SimLogger({ env: { PI_HYBRID_TELEMETRY_PATH: file, ...extraEnv } });
}

// ---------------------------------------------------------------------------
// Ratios KV cache
// ---------------------------------------------------------------------------

test("turnCacheHitRatio: nominal, sans cacheRead, division par zéro", () => {
  assert.equal(turnCacheHitRatio({ input: 100, output: 50, cacheRead: 300, cacheWrite: 100, totalTokens: 550 }), 0.6);
  assert.equal(turnCacheHitRatio({ input: 500, output: 50, cacheRead: 0, cacheWrite: 0, totalTokens: 550 }), 0); // 0 factuel, pas null
  assert.equal(turnCacheHitRatio({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }), null); // dénominateur nul
  assert.equal(turnCacheHitRatio({ input: 100, output: 10 }), null); // cacheRead/cacheWrite absents
  assert.equal(turnCacheHitRatio(undefined), null);
  assert.equal(turnCacheHitRatio({ input: NaN, cacheRead: 0, cacheWrite: 0 }), null);
});

test("averageCacheHitRatio ignore les tours non exploitables", () => {
  assert.equal(averageCacheHitRatio([
    { input: 100, cacheRead: 100, cacheWrite: 0 },      // 0.5
    { input: 0, cacheRead: 0, cacheWrite: 0 },          // ignoré
    undefined,                                          // ignoré
    { input: 0, cacheRead: 100, cacheWrite: 0 },        // 1
  ]), 0.75);
  assert.equal(averageCacheHitRatio([]), null);
  assert.equal(averageCacheHitRatio(undefined), null);
});

// ---------------------------------------------------------------------------
// Compression / croissance / thrashing
// ---------------------------------------------------------------------------

test("estTokensFromChars et computeCompressionRatio", () => {
  assert.equal(estTokensFromChars(4000), 1000);
  assert.equal(estTokensFromChars(4001), 1001);
  assert.equal(estTokensFromChars(0), 0);
  assert.equal(estTokensFromChars(NaN), 0);
  assert.equal(computeCompressionRatio(16000, 4000), 4);
  assert.equal(computeCompressionRatio(16000, 1500), 10.6667);
  assert.equal(computeCompressionRatio(0, 4000), null);
  assert.equal(computeCompressionRatio(16000, 0), null);
});

test("countAssistantTurns compte les messages assistant de la fenêtre", () => {
  const entries = [userEntry("u1"), assistantEntry("a1", undefined), toolResultEntry("t1", "c1", "ok"), assistantEntry("a2", undefined), userEntry("u2")];
  assert.equal(countAssistantTurns(entries), 2);
  assert.equal(countAssistantTurns([]), 0);
  assert.equal(countAssistantTurns(undefined), 0);
});

test("computeGrowthRatio et assessThrashing: nominal, <33%, <=3 tours, première compaction", () => {
  assert.equal(computeGrowthRatio(16000, 8000), 1);
  assert.equal(computeGrowthRatio(700, 600), 0.1667);
  assert.equal(computeGrowthRatio(16000, 0), null);
  assert.equal(computeGrowthRatio(16000, null), null);
  // Croissance faible (< 33 %) → thrashing suspecté.
  assert.equal(assessThrashing({ turnsSinceLastCompact: 10, growthSinceLastCompactRatio: 0.2 }), true);
  // Re-compaction <= 3 tours → thrashing suspecté même avec bonne croissance.
  assert.equal(assessThrashing({ turnsSinceLastCompact: 2, growthSinceLastCompactRatio: 0.9 }), true);
  // Cas nominal : ni fréquent ni faible.
  assert.equal(assessThrashing({ turnsSinceLastCompact: 10, growthSinceLastCompactRatio: 0.5 }), false);
  // Première compaction : les deux signaux sont null → pas de thrashing.
  assert.equal(assessThrashing({ turnsSinceLastCompact: null, growthSinceLastCompactRatio: null }), false);
  // 0 tour assistant dans la fenêtre (<= 3) → suspecté.
  assert.equal(assessThrashing({ turnsSinceLastCompact: 0, growthSinceLastCompactRatio: null }), true);
});

// ---------------------------------------------------------------------------
// countStubDomains (réutilisation du registre Jalon 1)
// ---------------------------------------------------------------------------

test("countStubDomains compte par domaine et ignore les commandes ordinaires", () => {
  const entries = [
    assistantEntry("a1", undefined, [bashCall("c1", "docker compose -f compose.gpu.yml logs --tail=200 vllm")]),
    toolResultEntry("t1", "c1", "vllm-0 | CUDA out of memory. Tried to allocate 2.40 GiB"),
    assistantEntry("a2", undefined, [bashCall("c2", "ls -la")]),
    toolResultEntry("t2", "c2", "total 48"),
    assistantEntry("a3", undefined, [bashCall("c3", "pytest -q tests/")]),
    toolResultEntry("t3", "c3", "2 failed, 14 passed in 3.21s"),
  ];
  assert.deepEqual(countStubDomains(entries), { "k8s-inference": 1, "test-build": 1 });
  assert.deepEqual(countStubDomains([]), {});
  // Sans result apparié → pas de comptage.
  assert.deepEqual(countStubDomains([assistantEntry("a4", undefined, [bashCall("cx", "docker compose logs vllm")])]), {});
});

// ---------------------------------------------------------------------------
// Sanitize / non-fuite
// ---------------------------------------------------------------------------

test("sanitizeEvent: chaînes longues ou à contrôle → [redacted], nombres non finis → null", () => {
  const out = sanitizeEvent({
    ok: "short-ok",
    long: "x".repeat(300),
    evil: "line1\nline2",
    ratio: 3.14159,
    bad: NaN,
    inf: Infinity,
    flag: true,
    nested: { keep: 1, ["x".repeat(200)]: 2, drop: undefined },
    arr: [1, 2],
    fn: () => {},
  });
  assert.equal(out.ok, "short-ok");
  assert.equal(out.long, "[redacted]");
  assert.equal(out.evil, "[redacted]");
  assert.equal(out.ratio, 3.14159);
  assert.ok(!("bad" in out), "NaN supprimé");
  assert.ok(!("inf" in out), "Infinity supprimé");
  assert.equal(out.flag, true);
  assert.deepEqual(out.nested, { keep: 1 });
  assert.ok(!("arr" in out), "tableaux supprimés");
  assert.ok(!("fn" in out), "fonctions supprimées");
});

test("non-fuite: aucun texte de prompt, sortie bash brute, secret ou id de session brut dans le JSONL", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "sim-leak-"));
  const file = tmpFile(dir);
  const logger = loggerFor(file);
  const secretPrompt = "SECRET-PROMPT-CANARY-with-very-long-content ".repeat(10);
  const secretBash = "ROOT-PASSWORD-CANARY ought not to leak".repeat(5);
  const entries = [
    userEntry("u1"),
    assistantEntry("a1", { input: 100, cacheRead: 0, cacheWrite: 0 }, [bashCall("c1", `echo "${secretBash}"`)]),
    toolResultEntry("t1", "c1", secretBash),
    compactionEntry("cp1", { summary: secretPrompt + " tail", tokensBefore: 5000 }),
  ];
  const result = logger.recordCompaction({
    sessionId: "raw-session-uuid-SUPER-SECRET",
    compactionEntry: entries[3],
    branchEntries: entries,
    aggregates: { reason: "manual", method: "verbatim", retainedReadsTotal: 2, staleReadsTotal: 1, staleByTool: { edit: 1 }, tailTokens: 100 },
  });
  assert.equal(result.written, true);
  const text = fs.readFileSync(file, "utf8");
  assert.equal(text.split("\n").filter((l) => l.trim()).length, 1, "une seule ligne JSONL");
  const line = text.trim();
  assert.ok(!line.includes("SUPER-SECRET"), "l'id de session brut ne doit jamais apparaître (hash court uniquement)");
  assert.ok(!line.includes("ROOT-PASSWORD-CANARY"), "aucune sortie bash brute");
  assert.ok(!line.includes("x".repeat(120)), "aucune chaîne longue");
  const event = JSON.parse(line);
  assert.equal(event.sessionId, shortHash("raw-session-uuid-SUPER-SECRET"));
  assert.equal(event.checkpointChars, (secretPrompt + " tail").length);
  assert.ok(!line.includes("SECRET-PROMPT"), "le contenu du checkpoint n'est pas sérialisé (longueur seule)");
  fs.rmSync(dir, { recursive: true, force: true });
});

// ---------------------------------------------------------------------------
// recordCompaction : événement complet
// ---------------------------------------------------------------------------

test("recordCompaction: 1ère compaction, index 1, trigger auto, thrashing false", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "sim-c1-"));
  const file = tmpFile(dir);
  const logger = loggerFor(file);
  const entries = [
    userEntry("u1"),
    assistantEntry("a1", { input: 100, cacheRead: 300, cacheWrite: 100 }),
    assistantEntry("a2", { input: 200, cacheRead: 0, cacheWrite: 0 }),
    userEntry("u2"),
    compactionEntry("cp1", { summary: "x".repeat(4000), tokensBefore: 16000 }),
  ];
  const result = logger.recordCompaction({
    sessionId: "s1",
    compactionEntry: entries[4],
    branchEntries: entries,
    aggregates: { reason: "threshold", method: "verbatim", retainedReadsTotal: 3, staleReadsTotal: 1, staleByTool: { edit: 1 }, tailTokens: 500 },
  });
  assert.equal(result.written, true);
  const e = result.event;
  assert.equal(e.type, "compaction");
  assert.equal(e.compactionIndex, 1);
  assert.equal(e.trigger, "auto");
  assert.equal(e.reason, "threshold");
  assert.equal(e.method, "verbatim");
  assert.equal(e.provider, "glm");
  assert.equal(e.model, "GLM-5.3-Flash");
  assert.equal(e.tokensBefore, 16000);
  assert.equal(e.checkpointChars, 4000);
  assert.equal(e.estCheckpointTokens, 1000);
  assert.equal(e.postCompactionTokensEst, 1500); // 1000 + 500
  assert.equal(e.compressionRatio, 10.6667);
  assert.equal(e.preCompactionCacheHitRatio, 0.3); // (0.6 + 0) / 2
  assert.equal(e.turnsSinceLastCompact, null, "1ère compaction de la branche → null");
  assert.equal(e.prevPostCompactionTokens, null);
  assert.equal(e.growthSinceLastCompactRatio, null);
  assert.equal(e.thrashingSuspected, false);
  assert.deepEqual(e.hybridStubsByDomain, {});
  assert.deepEqual(e.staleByTool, { edit: 1 });
  assert.equal(e.retainedReadsTotal, 3);
  assert.equal(e.staleReadsTotal, 1);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("recordCompaction: trigger manual et fenêtre après compaction précédente", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "sim-c2-"));
  const file = tmpFile(dir);
  const logger = loggerFor(file);
  const entries = [
    compactionEntry("cp1", { tokensBefore: 9000 }),
    userEntry("u1"),
    assistantEntry("a1", { input: 300, cacheRead: 100, cacheWrite: 100 }),
    userEntry("u2"),
    assistantEntry("a2", { input: 400, cacheRead: 0, cacheWrite: 0 }),
    compactionEntry("cp2", { summary: "y".repeat(2000), tokensBefore: 5000 }),
  ];
  const result = logger.recordCompaction({
    sessionId: "s2",
    compactionEntry: entries[5],
    branchEntries: entries,
    aggregates: { reason: "manual", method: "verbatim", tailTokens: 0 },
  });
  const e = result.event;
  assert.equal(e.compactionIndex, 1); // nouvelle instance, JSONL vierge
  assert.equal(e.trigger, "manual");
  assert.equal(e.turnsSinceLastCompact, 2);
  assert.equal(e.preCompactionCacheHitRatio, 0.1); // (0.2 + 0) / 2
  assert.equal(e.postCompactionTokensEst, 500);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("recordCompaction: entrée absente de la branche → rien d'écrit", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "sim-miss-"));
  const file = tmpFile(dir);
  const logger = loggerFor(file);
  const result = logger.recordCompaction({
    sessionId: "s3",
    compactionEntry: compactionEntry("ghost"),
    branchEntries: [userEntry("u1")],
    aggregates: {},
  });
  assert.equal(result.written, false);
  assert.equal(result.reason, "entry-not-in-branch");
  assert.ok(!fs.existsSync(file));
  fs.rmSync(dir, { recursive: true, force: true });
});

// ---------------------------------------------------------------------------
// recordPostTurn + countToolCall + enchaînement multi-compactions
// ---------------------------------------------------------------------------

test("post_compaction_turn: usage réel, fill ratio, compteurs lookup/expand, lastPost mesuré", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "sim-post-"));
  const file = tmpFile(dir);
  const logger = loggerFor(file);
  const entries = [
    userEntry("u1"),
    compactionEntry("cp1", { summary: "x".repeat(4000), tokensBefore: 16000 }),
  ];
  logger.recordCompaction({
    sessionId: "s4",
    compactionEntry: entries[1],
    branchEntries: entries,
    aggregates: { reason: "manual", method: "verbatim", tailTokens: 0 },
  });
  assert.equal(logger.countToolCall("context_lookup", "s4"), true);
  assert.equal(logger.countToolCall("context_lookup", "s4"), true);
  assert.equal(logger.countToolCall("context_expand", "s4"), true);
  assert.equal(logger.countToolCall("grep", "s4"), false, "les autres outils ne sont pas comptés");
  const post = logger.recordPostTurn({
    sessionId: "s4",
    message: { role: "assistant", provider: "glm", model: "GLM-5.3-Flash", usage: { input: 100, output: 40, cacheRead: 400, cacheWrite: 100, totalTokens: 640 } },
    contextWindow: 131072,
  });
  assert.equal(post.written, true);
  const e = post.event;
  assert.equal(e.type, "post_compaction_turn");
  assert.equal(e.compactionIndex, 1);
  assert.equal(e.inputTokens, 100);
  assert.equal(e.cacheReadTokens, 400);
  assert.equal(e.cacheWriteTokens, 100);
  assert.equal(e.totalPromptTokens, 600);
  assert.equal(e.contextWindow, 131072);
  assert.equal(e.postCompactFillRatio, 0.0046); // 600 / 131072
  assert.equal(e.cacheHitRatio, 0.6667); // 400 / 600
  assert.equal(e.contextLookupCalls, 2);
  assert.equal(e.contextExpandCalls, 1);
  // Hors fenêtre : plus rien à journaliser.
  assert.equal(logger.recordPostTurn({ sessionId: "s4", message: { role: "assistant", usage: { input: 1, cacheRead: 0, cacheWrite: 0 } }, contextWindow: 1000 }).written, false);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("chaînage: prevPost mesuré puis croissance faible → thrashing ; sans post turn → prevPost estimé", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "sim-chain-"));
  const file = tmpFile(dir);
  const logger = loggerFor(file);
  const turn = (id) => assistantEntry(id, { input: 100, cacheRead: 0, cacheWrite: 0 });
  // Compaction 1 (1ère branche) : postEst 1000 (4000 chars, tail 0).
  const b1 = [userEntry("u0"), compactionEntry("cp1", { summary: "x".repeat(4000), tokensBefore: 16000 })];
  logger.recordCompaction({ sessionId: "s5", compactionEntry: b1[1], branchEntries: b1, aggregates: { reason: "manual", method: "verbatim", tailTokens: 0 } });
  // 1er tour mesuré : 600 tokens.
  logger.recordPostTurn({ sessionId: "s5", message: { role: "assistant", provider: "glm", model: "m", usage: { input: 500, cacheRead: 100, cacheWrite: 0 } }, contextWindow: 100000 });
  // Compaction 2 : 10 tours, tokensBefore 900 → growth (900-600)/600 = 0.5 → pas de thrashing.
  const b2 = [b1[1], turn("t1"), turn("t2"), turn("t3"), turn("t4"), turn("t5"), turn("t6"), turn("t7"), turn("t8"), turn("t9"), turn("t10"), compactionEntry("cp2", { summary: "y".repeat(4000), tokensBefore: 900 })];
  const r2 = logger.recordCompaction({ sessionId: "s5", compactionEntry: b2[11], branchEntries: b2, aggregates: { reason: "threshold", method: "verbatim", tailTokens: 0 } });
  assert.equal(r2.event.compactionIndex, 2);
  assert.equal(r2.event.prevPostCompactionTokens, 600, "prevPost = mesure réelle du 1er tour post-compaction 1");
  assert.equal(r2.event.turnsSinceLastCompact, 10);
  assert.equal(r2.event.growthSinceLastCompactRatio, 0.5);
  assert.equal(r2.event.thrashingSuspected, false);
  // 1er tour post-compaction 2 : 650 tokens.
  logger.recordPostTurn({ sessionId: "s5", message: { role: "assistant", provider: "glm", model: "m", usage: { input: 650, cacheRead: 0, cacheWrite: 0 } }, contextWindow: 100000 });
  // Compaction 3 : 3 tours (<= 3) → thrashing même avec croissance correcte.
  const b3 = [b2[11], turn("u1"), turn("u2"), turn("u3"), compactionEntry("cp3", { summary: "z".repeat(4000), tokensBefore: 1000 })];
  const r3 = logger.recordCompaction({ sessionId: "s5", compactionEntry: b3[4], branchEntries: b3, aggregates: { reason: "threshold", method: "verbatim", tailTokens: 0 } });
  assert.equal(r3.event.turnsSinceLastCompact, 3);
  assert.equal(r3.event.growthSinceLastCompactRatio, 0.5385); // (1000-650)/650
  assert.equal(r3.event.thrashingSuspected, true, "re-compaction <= 3 tours");
  // Compaction 4 sans post turn intermédiaire → prevPost = postEst de la cp3 (1000).
  const b4 = [b3[4], compactionEntry("cp4", { summary: "w".repeat(4000), tokensBefore: 1100 })];
  const r4 = logger.recordCompaction({ sessionId: "s5", compactionEntry: b4[1], branchEntries: b4, aggregates: { reason: "overflow", method: "verbatim", tailTokens: 0 } });
  assert.equal(r4.event.prevPostCompactionTokens, 1000, "sans mesure, prevPost = postEst précédent");
  assert.equal(r4.event.growthSinceLastCompactRatio, 0.1);
  assert.equal(r4.event.trigger, "auto");
  assert.equal(r4.event.compactionIndex, 4);
  fs.rmSync(dir, { recursive: true, force: true });
});

// ---------------------------------------------------------------------------
// Désactivation, lecture seule, restore JSONL
// ---------------------------------------------------------------------------

test("PI_HYBRID_TELEMETRY=0 désactive toute écriture", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "sim-off-"));
  const file = tmpFile(dir);
  const logger = loggerFor(file, { PI_HYBRID_TELEMETRY: "0" });
  assert.equal(telemetryEnabled({ PI_HYBRID_TELEMETRY: "0" }), false);
  assert.equal(telemetryEnabled({}), true);
  const entries = [userEntry("u1"), compactionEntry("cp1", { summary: "x".repeat(100) })];
  const result = logger.recordCompaction({ sessionId: "s6", compactionEntry: entries[1], branchEntries: entries, aggregates: {} });
  assert.equal(result.written, false);
  assert.equal(result.reason, "disabled");
  assert.equal(logger.recordPostTurn({ sessionId: "s6", message: { role: "assistant", usage: { input: 1, cacheRead: 0, cacheWrite: 0 } }, contextWindow: 10 }).written, false);
  assert.equal(logger.countToolCall("context_lookup", "s6"), false);
  assert.ok(!fs.existsSync(file));
  fs.rmSync(dir, { recursive: true, force: true });
});

test("répertoire en lecture seule: aucune exception, événement silencieusement perdu", { skip: process.getuid?.() === 0 }, () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "sim-ro-"));
  const readonlyDir = path.join(dir, "telemetry");
  fs.mkdirSync(readonlyDir);
  fs.chmodSync(readonlyDir, 0o500);
  const logger = loggerFor(tmpFile(readonlyDir));
  const entries = [userEntry("u1"), compactionEntry("cp1", { summary: "x".repeat(100) })];
  let result;
  assert.doesNotThrow(() => {
    result = logger.recordCompaction({ sessionId: "s7", compactionEntry: entries[1], branchEntries: entries, aggregates: {} });
  });
  assert.equal(result.written, false);
  assert.equal(logger.writeErrors, 1);
  fs.chmodSync(readonlyDir, 0o700);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("restore: compactionIndex continu et prevPost traversent un restart (replay JSONL)", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "sim-restore-"));
  const file = tmpFile(dir);
  const hash = shortHash("s8");
  const lines = [
    JSON.stringify({ type: "compaction", ts: "t", sessionId: hash, compactionIndex: 1, postCompactionTokensEst: 1500 }),
    JSON.stringify({ type: "post_compaction_turn", ts: "t", sessionId: hash, compactionIndex: 1, totalPromptTokens: 600 }),
    JSON.stringify({ type: "compaction", ts: "t", sessionId: hash, compactionIndex: 2, postCompactionTokensEst: 900 }),
    JSON.stringify({ type: "compaction", ts: "t", sessionId: "other-session", compactionIndex: 1, postCompactionTokensEst: 5000 }),
    "not-json-at-all", // ignorée sans crash
  ];
  fs.writeFileSync(file, lines.join("\n") + "\n");
  const logger = loggerFor(file);
  const entries = [
    compactionEntry("cpPrev", { tokensBefore: 1000 }),
    assistantEntry("a1", { input: 10, cacheRead: 0, cacheWrite: 0 }),
    compactionEntry("cpNext", { summary: "x".repeat(4000), tokensBefore: 1200 }),
  ];
  const result = logger.recordCompaction({ sessionId: "s8", compactionEntry: entries[2], branchEntries: entries, aggregates: { reason: "manual", method: "verbatim", tailTokens: 0 } });
  assert.equal(result.event.compactionIndex, 3, "l'index continue après le replay");
  assert.equal(result.event.prevPostCompactionTokens, 900, "prevPost = postEst de la dernière compaction rejouée");
  assert.equal(result.event.turnsSinceLastCompact, 1);
  assert.equal(result.event.growthSinceLastCompactRatio, 0.3333); // (1200-900)/900 arrondi à 4 décimales
  fs.rmSync(dir, { recursive: true, force: true });
});

test("resolveTelemetryPath: override, PI_CODING_AGENT_DIR et défaut home", () => {
  assert.equal(resolveTelemetryPath({ PI_HYBRID_TELEMETRY_PATH: "/tmp/x.jsonl" }, "/home/u"), "/tmp/x.jsonl");
  assert.equal(resolveTelemetryPath({ PI_CODING_AGENT_DIR: "/opt/agent" }, "/home/u"), path.join("/opt/agent", "telemetry", "compact-metrics.jsonl"));
  assert.equal(resolveTelemetryPath({}, "/home/u"), path.join("/home/u", ".pi", "agent", "telemetry", "compact-metrics.jsonl"));
});

// ---------------------------------------------------------------------------
// sim-report : parse, agrégats, format
// ---------------------------------------------------------------------------

test("sim-report: parseJsonl, median/mean, agrégats par modèle sur JSONL synthétique", () => {
  const events = [
    { type: "compaction", provider: "glm", model: "GLM-5.3-Flash", compressionRatio: 4, preCompactionCacheHitRatio: 0, turnsSinceLastCompact: null, growthSinceLastCompactRatio: null, thrashingSuspected: false, staleReadsTotal: 1, retainedReadsTotal: 4 },
    { type: "post_compaction_turn", provider: "glm", model: "GLM-5.3-Flash", cacheHitRatio: 0.8, postCompactFillRatio: 0.1, contextLookupCalls: 1, contextExpandCalls: 0 },
    { type: "compaction", provider: "glm", model: "GLM-5.3-Flash", compressionRatio: 6, preCompactionCacheHitRatio: 0.5, turnsSinceLastCompact: 2, growthSinceLastCompactRatio: 0.2, thrashingSuspected: true, staleReadsTotal: 3, retainedReadsTotal: 6 },
    { type: "post_compaction_turn", provider: "glm", model: "GLM-5.3-Flash", cacheHitRatio: 0.4, postCompactFillRatio: 0.3, contextLookupCalls: 0, contextExpandCalls: 2 },
    { type: "compaction", provider: "local", model: "llamacpp", compressionRatio: 2, preCompactionCacheHitRatio: null, turnsSinceLastCompact: 5, growthSinceLastCompactRatio: 0.6, thrashingSuspected: false, staleReadsTotal: 0, retainedReadsTotal: 0 },
    "garbage",
  ];
  const { events: parsed, malformed } = parseJsonl(events.map((e) => typeof e === "string" ? e : JSON.stringify(e)).join("\n"));
  assert.equal(parsed.length, 5);
  assert.equal(malformed, 1);
  assert.equal(mean([1, 2, 3]), 2);
  assert.equal(median([1, 2, 3, 4]), 2.5);
  assert.equal(median([3, 1, 2]), 2);
  const agg = aggregateByModel(parsed);
  assert.equal(agg.length, 2);
  const glm = agg.find((a) => a.model === "glm/GLM-5.3-Flash");
  assert.equal(glm.compactions, 2);
  assert.equal(glm.postTurns, 2);
  assert.equal(glm.compressionRatio.avg, 5);
  assert.equal(glm.compressionRatio.median, 5);
  assert.equal(glm.cacheHit.preAvg, 0.25);
  assert.equal(glm.cacheHit.postAvg, 0.6);
  assert.equal(glm.cacheHit.delta, 0.35);
  assert.equal(glm.thrashing.count, 1);
  assert.equal(glm.thrashing.rate, 0.5);
  assert.equal(glm.thrashing.medianTurnsSinceLastCompact, 2);
  assert.equal(glm.thrashing.medianGrowthRatio, 0.2);
  assert.equal(glm.thrashing.avgPostCompactFillRatio, 0.2);
  assert.equal(glm.recovery.staleReadsTotal, 4);
  assert.equal(glm.recovery.retainedReadsTotal, 10);
  assert.equal(glm.recovery.staleShare, 0.4);
  assert.equal(glm.recovery.contextLookupCallsAvg, 0.5);
  assert.equal(glm.recovery.contextExpandCallsAvg, 1);
  const local = agg.find((a) => a.model === "local/llamacpp");
  assert.equal(local.compressionRatio.avg, 2);
  assert.equal(local.cacheHit.preAvg, null);
  assert.equal(local.thrashing.medianTurnsSinceLastCompact, 5);
  const report = formatReport(agg, { file: "test.jsonl", events: 5, malformed: 1 });
  assert.ok(report.includes("model glm/GLM-5.3-Flash: 2 compaction(s)"));
  assert.ok(report.includes("delta 0.35"));
  assert.ok(report.includes("1/2 (0.5)"));
  assert.ok(report.includes("malformed line(s)"));
});

test("sim-logger exporte un singleton par défaut utilisable sans argument", () => {
  assert.ok(simLogger instanceof SimLogger);
});
