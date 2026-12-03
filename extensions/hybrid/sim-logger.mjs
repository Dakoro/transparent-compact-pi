/**
 * sim-logger — télémétrie locale (Jalon 2) pour transparent-compact-pi hybrid.
 *
 * Journal append-only JSONL des compactions et du premier tour assistant
 * post-compaction, pour mesurer le taux de compression effectif, l'invalidation
 * du Prefix / KV Cache (usage cacheRead/cacheWrite) et détecter le compaction
 * thrashing (re-compactions trop fréquentes ou à croissance trop faible).
 *
 * Invariants stricts :
 * - Zéro appel LLM, zéro modification du system prompt, zéro injection dans le
 *   contexte du modèle actif (les hooks appelants sont des observateurs purs :
 *   lecture seule de usage/contextWindow, aucune valeur de retour exploitée,
 *   aucune décision de compaction altérée — pas de context anxiety).
 * - Écriture best-effort : try/catch partout, ne bloque jamais Pi si le dossier
 *   est en lecture seule (Landlock/OpenShell) ou si le disque est plein.
 * - Stockage hors dépôt Git : ${PI_CODING_AGENT_DIR:-~/.pi/agent}/telemetry/
 *   compact-metrics.jsonl, surchargeable via PI_HYBRID_TELEMETRY_PATH,
 *   désactivable via PI_HYBRID_TELEMETRY=0.
 * - Confidentialité : uniquement des agrégats, compteurs, ids de domaine, noms
 *   provider/model et un hash court de session. sanitizeEvent() borne toute
 *   chaîne à 128 caractères sans caractère de contrôle et remplace les
 *   débordements par "[redacted]" — aucun texte de prompt, sortie bash brute,
 *   chemin de fichier sensible ou dump d'environnement ne peut être sérialisé.
 */

import * as fs from "node:fs";
import * as path from "node:path";
import * as os from "node:os";
import { createHash } from "node:crypto";
import { defaultStubRegistry, extractResultText } from "./stub-registry.mjs";

export const TELEMETRY_DIRNAME = "telemetry";
export const TELEMETRY_FILENAME = "compact-metrics.jsonl";

const MAX_STRING_CHARS = 128;
const REDACTED = "[redacted]";
const RATIO_DIGITS = 4;

// ============================================================================
// Helpers purs (testables isolément)
// ============================================================================

export function shortHash(input) {
  return createHash("sha256").update(String(input ?? "")).digest("hex").slice(0, 12);
}

/** Chemin du JSONL : PI_HYBRID_TELEMETRY_PATH, sinon
 * ${PI_CODING_AGENT_DIR:-~/.pi/agent}/telemetry/compact-metrics.jsonl. */
export function resolveTelemetryPath(env = process.env, home = os.homedir()) {
  const override = env.PI_HYBRID_TELEMETRY_PATH;
  if (typeof override === "string" && override.trim() !== "") return override;
  const agentDir = typeof env.PI_CODING_AGENT_DIR === "string" && env.PI_CODING_AGENT_DIR.trim() !== ""
    ? env.PI_CODING_AGENT_DIR
    : path.join(home, ".pi", "agent");
  return path.join(agentDir, TELEMETRY_DIRNAME, TELEMETRY_FILENAME);
}

export function telemetryEnabled(env = process.env) {
  return String(env.PI_HYBRID_TELEMETRY ?? "") !== "0";
}

function round(value) {
  return Number(value.toFixed(RATIO_DIGITS));
}

/** Estimation chars/4 (même heuristique que le harnais), jamais négative. */
export function estTokensFromChars(chars) {
  return Number.isFinite(chars) && chars > 0 ? Math.ceil(chars / 4) : 0;
}

/** tokensBefore / postCompactionTokensEst ; null si borne nulle ou non finie. */
export function computeCompressionRatio(tokensBefore, postEst) {
  if (!Number.isFinite(tokensBefore) || !Number.isFinite(postEst) || tokensBefore <= 0 || postEst <= 0) return null;
  return round(tokensBefore / postEst);
}

/** cacheRead / (input + cacheRead + cacheWrite) ; null si usage absent,
 * incomplet ou à dénominateur nul (0 reste une mesure factuelle). */
export function turnCacheHitRatio(usage) {
  if (!usage || typeof usage !== "object") return null;
  const { input, cacheRead, cacheWrite } = usage;
  if (![input, cacheRead, cacheWrite].every((v) => Number.isFinite(v))) return null;
  const total = input + cacheRead + cacheWrite;
  if (total <= 0) return null;
  return round(cacheRead / total);
}

/** Moyenne des ratios de tours exploitables ; null si aucun tour exploitable. */
export function averageCacheHitRatio(usages) {
  if (!Array.isArray(usages)) return null;
  const ratios = usages.map(turnCacheHitRatio).filter((r) => r !== null);
  if (ratios.length === 0) return null;
  return round(ratios.reduce((a, b) => a + b, 0) / ratios.length);
}

/** Nombre de messages assistant (tours) dans une liste d'entrées de branche. */
export function countAssistantTurns(entries) {
  if (!Array.isArray(entries)) return 0;
  return entries.reduce((n, e) => n + (e?.type === "message" && e.message?.role === "assistant" ? 1 : 0), 0);
}

/** (tokensBefore - prevPost) / prevPost ; null si prevPost absent ou <= 0. */
export function computeGrowthRatio(tokensBefore, prevPost) {
  if (!Number.isFinite(tokensBefore) || !Number.isFinite(prevPost) || prevPost <= 0) return null;
  return round((tokensBefore - prevPost) / prevPost);
}

/** Purement diagnostique : true si re-compaction <= 3 tours assistant
 * ou croissance depuis la compaction précédente < 33 %. */
export function assessThrashing({ turnsSinceLastCompact, growthSinceLastCompactRatio } = {}) {
  const frequent = Number.isFinite(turnsSinceLastCompact) && turnsSinceLastCompact <= 3;
  const weakGrowth = Number.isFinite(growthSinceLastCompactRatio) && growthSinceLastCompactRatio < 0.33;
  return frequent || weakGrowth;
}

/** Compte les observations de stubs hybrides par domaine sur une fenêtre
 * d'entrées de branche (assistant toolCall bash ↔ toolResult appariés par
 * toolCallId). Réutilise le registre déterministe : zéro LLM, zéro shell. */
export function countStubDomains(entries, registry = defaultStubRegistry) {
  const counts = {};
  if (!Array.isArray(entries)) return counts;
  const results = new Map();
  for (const entry of entries) {
    if (entry?.type !== "message" || entry.message?.role !== "toolResult") continue;
    if (typeof entry.message.toolCallId === "string") results.set(entry.message.toolCallId, entry.message);
  }
  for (const entry of entries) {
    if (entry?.type !== "message" || entry.message?.role !== "assistant") continue;
    for (const block of entry.message.content ?? []) {
      if (block?.type !== "toolCall" || block.name !== "bash") continue;
      const result = typeof block.id === "string" ? results.get(block.id) : undefined;
      if (!result) continue;
      const rawText = typeof result.content === "string" ? result.content : extractResultText(result);
      const detailed = registry.extractDetailed({
        toolName: "bash",
        command: block.arguments?.command ?? "",
        result: rawText,
        isError: result.isError === true,
      });
      if (detailed) counts[detailed.domain] = (counts[detailed.domain] ?? 0) + 1;
    }
  }
  return counts;
}

// ============================================================================
// Sanitize : aucun texte libre ne peut franchir la frontière du JSONL
// ============================================================================

function safeString(value) {
  if (typeof value !== "string") return null;
  if (value.length === 0) return "";
  if (value.length > MAX_STRING_CHARS) return REDACTED;
  if (/[\u0000-\u001f\u007f]/.test(value)) return REDACTED;
  return value;
}

function safeCount(value) {
  return Number.isFinite(value) && value >= 0 ? value : null;
}

/** Liste blanche structurelle récursive : chaînes bornées (débordement ou
 * caractère de contrôle → "[redacted]"), nombres finis, booléens, objets plats
 * (clés validées, profondeur <= 2) ; tableaux et tout le reste → supprimés. */
export function sanitizeEvent(value, depth = 2) {
  if (value === null || value === undefined) return null;
  const t = typeof value;
  if (t === "string") return safeString(value);
  if (t === "number") return Number.isFinite(value) ? value : null;
  if (t === "boolean") return value;
  if (t === "object" && depth > 0 && !Array.isArray(value)) {
    const out = {};
    for (const [key, child] of Object.entries(value)) {
      const safeKey = safeString(key);
      if (safeKey === null || safeKey === "" || safeKey === REDACTED) continue;
      const safeChild = sanitizeEvent(child, depth - 1);
      if (safeChild !== null && safeChild !== undefined) out[safeKey] = safeChild;
    }
    return out;
  }
  return null;
}

// ============================================================================
// SimLogger : état par session + append JSONL best-effort
// ============================================================================

/**
 * État par session (en mémoire, restauré en rejouant le JSONL existant) :
 * - count        : numéro ordinal de compaction (1-based) sur la session ;
 * - lastPost     : taille post-compaction de référence — mesurée
 *                  (totalPromptTokens du 1er tour post-compaction) si
 *                  observée, sinon postCompactionTokensEst de la dernière
 *                  compaction ;
 * - pending      : compaction en attente de son 1er tour post-compaction ;
 * - lookupCalls / expandCalls : compteurs de la fenêtre post-compaction
 *                  courante (non restaurés après restart : limitation connue).
 */
export class SimLogger {
  constructor({ env = process.env, home = os.homedir(), now, fsImpl = fs, registry } = {}) {
    this.env = env;
    this.home = home;
    this.now = now ?? (() => new Date().toISOString());
    this.fs = fsImpl;
    this.registry = registry ?? defaultStubRegistry;
    this.state = new Map();
    this.restored = false;
    this.writeErrors = 0; // compteur mémoire uniquement, jamais journalisé
  }

  sessionState(sessionId) {
    this.restore();
    // Clé = hash court de session : les clés du replay JSONL (event.sessionId)
    // et les clés live sont identiques par construction.
    const key = shortHash(sessionId);
    let st = this.state.get(key);
    if (!st) {
      st = { count: 0, lastPost: null, pending: null, lookupCalls: 0, expandCalls: 0 };
      this.state.set(key, st);
    }
    return st;
  }

  /** Replay en lecture seule du JSONL existant (compactionIndex continu et
   * prevPost traversent les restarts). Fichier absent/illisible → état vierge. */
  restore() {
    if (this.restored) return;
    this.restored = true;
    try {
      const text = this.fs.readFileSync(resolveTelemetryPath(this.env, this.home), "utf8");
      for (const line of text.split("\n")) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        let event;
        try { event = JSON.parse(trimmed); } catch { continue; }
        if (!event || typeof event !== "object" || typeof event.sessionId !== "string" || event.sessionId === "") continue;
        const st = this.state.get(event.sessionId) ?? { count: 0, lastPost: null, pending: null, lookupCalls: 0, expandCalls: 0 };
        this.state.set(event.sessionId, st);
        if (event.type === "compaction") {
          if (Number.isFinite(event.compactionIndex) && event.compactionIndex > st.count) st.count = event.compactionIndex;
          if (Number.isFinite(event.postCompactionTokensEst)) st.lastPost = event.postCompactionTokensEst;
          st.pending = { compactionIndex: event.compactionIndex };
        } else if (event.type === "post_compaction_turn") {
          if (st.pending && st.pending.compactionIndex === event.compactionIndex) {
            st.pending = null;
            if (Number.isFinite(event.totalPromptTokens)) st.lastPost = event.totalPromptTokens;
          }
        }
      }
    } catch {
      // Pas de télémétrie antérieure : démarrage à zéro, comportement normal.
    }
  }

  /**
   * Journalise une compaction réussie (événement `compaction`). `aggregates`
   * porte les valeurs calculées par le harnais (fenêtre, retained/stale,
   * tailTokens) ; tout le reste est dérivé ici par des fonctions pures.
   */
  recordCompaction({ sessionId, compactionEntry, branchEntries, model, aggregates } = {}) {
    if (!telemetryEnabled(this.env)) return { written: false, reason: "disabled" };
    try {
      if (!compactionEntry || typeof compactionEntry !== "object") return { written: false, reason: "no-entry" };
      const entries = Array.isArray(branchEntries) ? branchEntries : [];
      const cut = typeof compactionEntry.id === "string" ? entries.findIndex((e) => e?.id === compactionEntry.id) : -1;
      if (cut < 0) return { written: false, reason: "entry-not-in-branch" };
      let prevCompaction = -1;
      for (let i = cut - 1; i >= 0; i--) {
        if (entries[i]?.type === "compaction") { prevCompaction = i; break; }
      }
      // Fenêtre compactée : [compaction précédente + 1, compaction courante) —
      // les spans se tuilent, rien n'est compté deux fois.
      const window = entries.slice(prevCompaction + 1, cut);
      const agg = aggregates && typeof aggregates === "object" ? aggregates : {};
      const st = this.sessionState(sessionId);
      st.count += 1;
      const compactionIndex = st.count;
      const turnsSinceLastCompact = prevCompaction < 0 ? null : countAssistantTurns(window);
      const assistantUsages = window
        .filter((e) => e?.type === "message" && e.message?.role === "assistant" && e.message.usage)
        .map((e) => e.message.usage);
      const preCompactionCacheHitRatio = averageCacheHitRatio(assistantUsages);
      const checkpointChars = typeof compactionEntry.summary === "string" ? compactionEntry.summary.length : 0;
      const estCheckpointTokens = estTokensFromChars(checkpointChars);
      const tailTokens = safeCount(agg.tailTokens) ?? 0;
      const postCompactionTokensEst = estCheckpointTokens + tailTokens;
      const tokensBefore = Number.isFinite(compactionEntry.tokensBefore) ? compactionEntry.tokensBefore : null;
      const compressionRatio = computeCompressionRatio(tokensBefore, postCompactionTokensEst);
      const prevPost = Number.isFinite(st.lastPost) ? st.lastPost : null;
      const growthSinceLastCompactRatio = computeGrowthRatio(tokensBefore, prevPost);
      const lastAssistant = [...window].reverse().find((e) => e?.type === "message" && e.message?.role === "assistant")?.message;
      const reason = typeof agg.reason === "string" ? agg.reason : null;
      const event = {
        type: "compaction",
        ts: this.now(),
        sessionId: shortHash(sessionId),
        compactionIndex,
        trigger: reason === "manual" ? "manual" : "auto",
        reason,
        method: typeof agg.method === "string" ? agg.method : null,
        provider: lastAssistant?.provider ?? model?.provider ?? null,
        model: lastAssistant?.model ?? model?.id ?? null,
        tokensBefore,
        checkpointChars,
        estCheckpointTokens,
        postCompactionTokensEst,
        compressionRatio,
        hybridStubsByDomain: countStubDomains(window, this.registry),
        retainedReadsTotal: safeCount(agg.retainedReadsTotal) ?? 0,
        staleReadsTotal: safeCount(agg.staleReadsTotal) ?? 0,
        staleByTool: agg.staleByTool && typeof agg.staleByTool === "object" ? agg.staleByTool : {},
        preCompactionCacheHitRatio,
        turnsSinceLastCompact,
        prevPostCompactionTokens: prevPost,
        growthSinceLastCompactRatio,
        thrashingSuspected: assessThrashing({ turnsSinceLastCompact, growthSinceLastCompactRatio }),
      };
      const result = this.append(event);
      // Référence pour la prochaine compaction : estimation par défaut,
      // remplacée par la mesure réelle si recordPostTurn observe le 1er tour.
      st.lastPost = postCompactionTokensEst;
      st.pending = { compactionIndex };
      st.lookupCalls = 0;
      st.expandCalls = 0;
      return { written: result.written, event };
    } catch {
      return { written: false, reason: "error" };
    }
  }

  /**
   * Journalise le 1er tour assistant suivant une compaction (vérité terrain de
   * la taille de contexte immédiatement après compaction). Sans pending, il
   * ne se passe rien (les tours suivants ne sont pas journalisés).
   */
  recordPostTurn({ sessionId, message, contextWindow } = {}) {
    if (!telemetryEnabled(this.env)) return { written: false, reason: "disabled" };
    try {
      const st = this.sessionState(sessionId);
      if (!st.pending) return { written: false, reason: "no-pending" };
      const msg = message && typeof message === "object" ? message : null;
      const usage = msg?.usage && typeof msg.usage === "object" ? msg.usage : null;
      const num = (v) => (Number.isFinite(v) ? v : null);
      const inputTokens = num(usage?.input);
      const cacheReadTokens = num(usage?.cacheRead);
      const cacheWriteTokens = num(usage?.cacheWrite);
      const totalPromptTokens = inputTokens !== null && cacheReadTokens !== null && cacheWriteTokens !== null
        ? inputTokens + cacheReadTokens + cacheWriteTokens
        : null;
      const window = num(contextWindow);
      const event = {
        type: "post_compaction_turn",
        ts: this.now(),
        sessionId: shortHash(sessionId),
        compactionIndex: st.pending.compactionIndex,
        provider: msg?.provider ?? null,
        model: msg?.model ?? null,
        inputTokens,
        cacheReadTokens,
        cacheWriteTokens,
        totalPromptTokens,
        contextWindow: window,
        postCompactFillRatio: totalPromptTokens !== null && window !== null && window > 0
          ? round(totalPromptTokens / window)
          : null,
        cacheHitRatio: turnCacheHitRatio(usage),
        contextLookupCalls: safeCount(st.lookupCalls) ?? 0,
        contextExpandCalls: safeCount(st.expandCalls) ?? 0,
      };
      const result = this.append(event);
      st.pending = null;
      if (totalPromptTokens !== null) st.lastPost = totalPromptTokens;
      return { written: result.written, event };
    } catch {
      return { written: false, reason: "error" };
    }
  }

  /** Compte un appel d'outil de récupération dans la fenêtre post-compaction
   * courante (context_lookup / context_expand). Ignoré hors fenêtre. */
  countToolCall(toolName, sessionId) {
    if (!telemetryEnabled(this.env)) return false;
    if (typeof toolName !== "string" || typeof sessionId !== "string" || sessionId === "") return false;
    const st = this.sessionState(sessionId);
    if (!st.pending) return false;
    if (toolName === "context_lookup") { st.lookupCalls += 1; return true; }
    if (toolName === "context_expand") { st.expandCalls += 1; return true; }
    return false;
  }

  /** Append JSONL best-effort : mkdir récursif + appendFileSync, jamais d'
   * exception vers le harnais. */
  append(event) {
    let line;
    try {
      line = JSON.stringify(sanitizeEvent(event));
    } catch {
      return { written: false, reason: "serialize" };
    }
    if (typeof line !== "string" || line === "") return { written: false, reason: "serialize" };
    const file = resolveTelemetryPath(this.env, this.home);
    try {
      this.fs.mkdirSync(path.dirname(file), { recursive: true });
      this.fs.appendFileSync(file, line + "\n", "utf8");
      return { written: true };
    } catch (err) {
      this.writeErrors += 1;
      return { written: false, reason: err?.code ?? "write-error" };
    }
  }
}

/** Instance par défaut du harnais (env lu paresseusement à chaque appel). */
export const simLogger = new SimLogger();
