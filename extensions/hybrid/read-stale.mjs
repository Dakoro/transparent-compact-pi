/**
 * Détection déterministe et sans état des <retained-read> devenus obsolètes
 * (modifiés par un write, edit ou une commande bash ultérieure dans la branche).
 *
 * - Zéro appel LLM, zéro I/O disque, aucune dépendance runtime Pi.
 * - Conservateur : ignore les mutations en erreur (isError === true ou exitCode !== 0)
 *   ainsi que les chemins contenant des variables/globs non résolus.
 * - Un read suivi d'un edit puis d'un nouveau read :
 *     - mode FIRST  -> le snapshot initial est marqué stale (correct)
 *     - mode LATEST -> le dernier snapshot reste frais (pas de faux positif)
 */

import path from "node:path";
import { homedir } from "node:os";
import { fileURLToPath } from "node:url";

const OUTPUT_REDIRECTS = new Set([">", ">>", "1>", "1>>", "&>", "&>>"]);
const IGNORED_TARGETS = new Set(["/dev/null", "/dev/stdout", "/dev/stderr", "-"]);

/** Même normalisation lexicale que readPath() dans read-retention.ts. */
export function normalizeToolPath(file, cwd) {
  if (typeof file !== "string" || !file.trim()) return undefined;
  let normalized = file
    .replace(/[\u00A0\u2000-\u200A\u202F\u205F\u3000]/g, " ")
    .replace(/^@/, "")
    .trim();
  if (!normalized || /[$*?`<>|]/.test(normalized)) return undefined;
  if (normalized === "~") normalized = homedir();
  else if (normalized.startsWith("~/") || (process.platform === "win32" && normalized.startsWith("~\\"))) {
    normalized = path.join(homedir(), normalized.slice(2));
  }
  if (normalized.startsWith("file://")) {
    try { normalized = fileURLToPath(normalized); } catch { /* garde littéral */ }
  }
  return path.resolve(cwd, normalized);
}

/** Découpe un segment shell en conservant les guillemets, chaînes vides '' et opérateurs >. */
function tokenizeSegment(segment) {
  const tokens = [];
  let cur = "";
  let inToken = false;
  let quote = null;

  for (let i = 0; i < segment.length; i++) {
    const ch = segment[i];
    if (quote) {
      if (ch === "\\" && quote === '"' && i + 1 < segment.length) {
        cur += segment[++i];
        continue;
      }
      if (ch === quote) { quote = null; continue; }
      cur += ch;
      inToken = true;
    } else if (ch === "'" || ch === '"') {
      quote = ch;
      inToken = true;
    } else if (/\s/.test(ch)) {
      if (inToken) { tokens.push(cur); cur = ""; inToken = false; }
    } else if (ch === ">" || ch === "<") {
      const prefix = inToken && /^(?:\d+|&)$/.test(cur) ? cur : "";
      if (inToken && !prefix) { tokens.push(cur); }
      cur = "";
      inToken = false;
      let op = prefix + ch;
      if (segment[i + 1] === ch || segment[i + 1] === "&") op += segment[++i];
      tokens.push(op);
    } else {
      cur += ch;
      inToken = true;
    }
  }
  if (inToken) tokens.push(cur);
  return tokens;
}

/** Extrait de manière conservatrice les chemins potentiellement mutés par une commande bash. */
export function extractBashMutatedPaths(command, cwd) {
  if (typeof command !== "string" || !command.trim()) return [];
  const segments = command.split(/(?:&&|\|\||[;|\n])/);
  const mutated = new Set();
  let currentCwd = cwd;

  const addTarget = (raw) => {
    if (!raw || IGNORED_TARGETS.has(raw)) return;
    const resolved = normalizeToolPath(raw, currentCwd);
    if (resolved) mutated.add(resolved);
  };

  for (const rawSeg of segments) {
    const tokens = tokenizeSegment(rawSeg.trim());
    if (!tokens.length) continue;

    // 1) Redirections de sortie (>, >>, 1>, &>) partout dans le segment
    const cleanTokens = [];
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (OUTPUT_REDIRECTS.has(tok)) {
        if (i + 1 < tokens.length) addTarget(tokens[++i]);
        continue;
      }
      if (/^(?:\d+|&)?(?:>&|<|<<|<<<)$/.test(tok)) {
        if (i + 1 < tokens.length) i++;
        continue;
      }
      cleanTokens.push(tok);
    }

    // 2) Sauter les assignations VAR=val et wrappers (sudo, env, timeout...)
    let idx = 0;
    while (idx < cleanTokens.length) {
      const t = cleanTokens[idx];
      if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(t)) { idx++; continue; }
      if (/^(?:sudo|env|nohup|nice|time|exec)$/i.test(t)) { idx++; continue; }
      if (/^timeout$/i.test(t)) {
        idx++;
        while (idx < cleanTokens.length && cleanTokens[idx].startsWith("-")) idx++;
        if (idx < cleanTokens.length) idx++;
        continue;
      }
      break;
    }
    if (idx >= cleanTokens.length) continue;

    const bin = cleanTokens[idx].split("/").pop().toLowerCase();
    const args = cleanTokens.slice(idx + 1);

    // Suivi simple de `cd <dir>` sur la chaîne courante
    if (bin === "cd" && args[0] && !args[0].startsWith("-")) {
      const next = normalizeToolPath(args[0], currentCwd);
      if (next) currentCwd = next;
      continue;
    }

    if (bin === "tee") {
      for (const a of args) if (!a.startsWith("-")) addTarget(a);
    } else if (bin === "mv" || bin === "rm" || bin === "truncate") {
      for (let i = 0; i < args.length; i++) {
        if (bin === "truncate" && (args[i] === "-s" || args[i] === "--size")) { i++; continue; }
        if (!args[i].startsWith("-")) addTarget(args[i]);
      }
    } else if (bin === "cp") {
      const pos = args.filter((a) => !a.startsWith("-"));
      if (pos.length >= 2) addTarget(pos[pos.length - 1]);
    } else if (bin === "sed") {
      let inPlace = false;
      let hasExplicitScript = false;
      const pos = [];
      for (let i = 0; i < args.length; i++) {
        const a = args[i];
        if (a === "-i" || a.startsWith("-i") || a.startsWith("--in-place")) {
          inPlace = true;
          if (a === "-i" && args[i + 1] === "") i++; // syntaxe BSD/macOS: sed -i ''
        } else if (a === "-e" || a === "-f" || a === "--expression" || a === "--file") {
          hasExplicitScript = true;
          i++;
        } else if (a.startsWith("-")) {
          continue;
        } else {
          pos.push(a);
        }
      }
      if (inPlace) {
        const files = hasExplicitScript ? pos : pos.slice(1);
        for (const f of files) addTarget(f);
      }
    } else if (bin === "git") {
      const sub = (args[0] ?? "").toLowerCase();
      if (sub === "checkout") {
        const sep = args.indexOf("--");
        if (sep !== -1) {
          for (const f of args.slice(sep + 1)) addTarget(f);
        }
      } else if (sub === "restore") {
        for (let i = 1; i < args.length; i++) {
          if (args[i] === "--") continue;
          if (args[i] === "-s" || args[i] === "--source") { i++; continue; }
          if (!args[i].startsWith("-")) addTarget(args[i]);
        }
      }
    }
  }

  return [...mutated];
}

/**
 * Parcourt les entrées de la branche active et identifie, parmi `reads`,
 * ceux dont le fichier a été modifié postérieurement sans être relu depuis.
 *
 * Retourne une Map<readEntryId, { readEntryId, path, modifiedBy, lastMutationEntryId, mutationCount }>.
 */
export function findStaleRetainedReads(entries, reads, cwd) {
  const stale = new Map();
  if (!Array.isArray(entries) || !Array.isArray(reads) || reads.length === 0) return stale;

  const entryIndex = new Map();
  for (let i = 0; i < entries.length; i++) entryIndex.set(entries[i].id, i);

  const readsByPath = new Map();
  for (const read of reads) {
    const idx = entryIndex.get(read.entryId);
    if (idx === undefined) continue;
    const key = normalizeToolPath(read.path, cwd) ?? read.path;
    const list = readsByPath.get(key) ?? [];
    list.push({ read, index: idx });
    readsByPath.set(key, list);
  }
  if (readsByPath.size === 0) return stale;

  const markMutated = (targetPath, mutationEntryId, mutationIndex, modifiedBy) => {
    const candidates = readsByPath.get(targetPath);
    if (!candidates) return;
    for (const { read, index: readIndex } of candidates) {
      if (readIndex >= mutationIndex) continue;
      const prev = stale.get(read.entryId);
      stale.set(read.entryId, {
        readEntryId: read.entryId,
        path: read.path,
        modifiedBy,
        lastMutationEntryId: mutationEntryId,
        mutationCount: (prev?.mutationCount ?? 0) + 1,
      });
    }
  };

  const pending = new Map();

  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i];
    if (!entry || entry.type !== "message" || !entry.message) continue;
    const msg = entry.message;

    if (msg.role === "assistant" && Array.isArray(msg.content)) {
      for (const block of msg.content) {
        if (block?.type === "toolCall" && typeof block.id === "string") {
          pending.set(block.id, { name: String(block.name ?? ""), args: block.arguments ?? {} });
        }
      }
    } else if (msg.role === "toolResult") {
      const call = pending.get(msg.toolCallId);
      pending.delete(msg.toolCallId);
      if (!call || msg.isError === true) continue;

      if (call.name === "write" || call.name === "edit") {
        const rawPath = call.args?.path ?? call.args?.file_path;
        const resolved = normalizeToolPath(rawPath, cwd);
        if (resolved) markMutated(resolved, entry.id, i, call.name);
      } else if (call.name === "bash" && typeof call.args?.command === "string") {
        for (const p of extractBashMutatedPaths(call.args.command, cwd)) {
          markMutated(p, entry.id, i, "bash_heuristic");
        }
      }
    } else if (msg.role === "bashExecution" && typeof msg.command === "string") {
      if (typeof msg.exitCode === "number" && msg.exitCode !== 0) continue;
      for (const p of extractBashMutatedPaths(msg.command, cwd)) {
        markMutated(p, entry.id, i, "bash_heuristic");
      }
    }
  }

  return stale;
}
