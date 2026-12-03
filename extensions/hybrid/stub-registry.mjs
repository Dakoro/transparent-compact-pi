/**
 * Extracteurs déterministes de stubs de sortie pour workloads sysops,
 * inférence IA (vLLM/SGLang/llama.cpp/K8s/Docker Compose/CUDA/ML distribué),
 * tests et pipelines OCR/audio.
 *
 * Contrat (aligné sur transparent-compact-pi) :
 * - Zéro appel LLM, zéro exécution shell, code pur sans dépendance Pi.
 * - Ne matche que les commandes réellement exécutées (jamais grep/rg/cat/git).
 * - Observations factuelles bornées sur une seule ligne (<= maxChars).
 */

export const DEFAULT_MAX_OBSERVATION_CHARS = 280;
const MAX_SCAN_HEAD_CHARS = 12_000;
const MAX_SCAN_TAIL_CHARS = 16_000;

export function sanitizeOneLine(text) {
  return String(text ?? "")
    .replace(/\x1b\[[0-9;]*m/g, "")
    .replace(/[\r\n\t]+/g, " ")
    .replace(/\s{2,}/g, " ")
    .trim();
}

export function truncateSafe(text, maxChars = DEFAULT_MAX_OBSERVATION_CHARS) {
  const clean = sanitizeOneLine(text);
  if (clean.length <= maxChars) return clean;
  let end = Math.max(0, maxChars - 1);
  if (end > 0 && /[\uD800-\uDBFF]/.test(clean[end - 1])) end--;
  return clean.slice(0, end).trimEnd() + "…";
}

/** Accepte soit une string brute, soit un objet toolResult de Pi. */
export function extractResultText(result) {
  if (typeof result === "string") return result;
  if (!result || typeof result !== "object") return "";
  if (typeof result.output === "string") return result.output;
  if (Array.isArray(result.content)) {
    return result.content
      .filter((b) => b && b.type === "text" && typeof b.text === "string")
      .map((b) => b.text)
      .join("\n");
  }
  return "";
}

/**
 * Extrait les commandes réellement invoquées dans une ligne bash
 * (après &&, ||, ;, | et en ignorant sudo/env/timeout/VAR=val).
 * Évite tout faux positif sur `grep vllm ...` ou `cat ansible.log`.
 */
export function invokedCommands(command) {
  const segments = String(command ?? "").split(/(?:&&|\|\||[;|\n])/);
  const out = [];
  for (const rawSeg of segments) {
    const tokens = rawSeg.trim().split(/\s+/).filter(Boolean);
    let i = 0;
    while (i < tokens.length) {
      const t = tokens[i];
      if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(t)) { i++; continue; }
      if (/^(?:sudo|env|nohup|nice|time|exec)$/i.test(t)) { i++; continue; }
      if (/^timeout$/i.test(t)) {
        i++;
        while (i < tokens.length && tokens[i].startsWith("-")) i++;
        if (i < tokens.length) i++; // durée
        continue;
      }
      if (/^(?:uv|poetry)$/i.test(t) && tokens[i + 1] === "run") { i += 2; continue; }
      break;
    }
    if (i >= tokens.length) continue;
    const bin = tokens[i].replace(/^['"]|['"]$/g, "").split("/").pop().toLowerCase();
    let sub = (tokens[i + 1] ?? "").replace(/^['"]|['"]$/g, "");
    if (/^python3?(?:\.\d+)?$/.test(bin) && sub === "-m" && tokens[i + 2]) {
      sub = tokens[i + 2].replace(/^['"]|['"]$/g, "");
    }
    out.push({ bin, sub: sub.toLowerCase(), rawSeg: rawSeg.trim() });
  }
  return out;
}

function boundedSlice(raw) {
  if (raw.length <= MAX_SCAN_HEAD_CHARS + MAX_SCAN_TAIL_CHARS) return raw;
  return raw.slice(0, MAX_SCAN_HEAD_CHARS) + "\n" + raw.slice(-MAX_SCAN_TAIL_CHARS);
}

function firstMatch(text, regex) {
  const m = text.match(regex);
  return m ? sanitizeOneLine(m[0]) : undefined;
}

const DEFAULT_ERROR_PATTERN =
  /\b(?:ERROR|FATAL|CRITICAL|Exception|RuntimeError|OutOfMemoryError|CrashLoopBackOff|OOMKilled|Permission denied|Connection refused|timed out)\b|FAILED!/i;

function lastErrorLine(text, pattern = DEFAULT_ERROR_PATTERN) {
  const lines = text.split(/\r?\n/);
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].trim();
    if (!line || line.length < 4) continue;
    // Ne pas confondre la ligne PLAY RECAP d'Ansible ("failed=1") avec la cause d'erreur
    if (/\bok=\d+\s+changed=\d+\b/.test(line)) continue;
    if (pattern.test(line)) return truncateSafe(line, 120);
  }
  return undefined;
}

function uniqueParts(parts) {
  const seen = new Set();
  const out = [];
  for (const part of parts) {
    const clean = sanitizeOneLine(part);
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
  }
  return out;
}

const K8S_INFERENCE_BINS = new Set([
  "kubectl", "helm", "docker", "docker-compose", "podman", "crictl",
  "vllm", "sglang", "llama-server", "llama-cli", "nvidia-smi", "rocm-smi",
  "nvcc", "torchrun", "accelerate", "deepspeed", "nsys", "ncu",
]);

/** Sous-commandes docker/compose pour lesquelles une cible conteneur/service est extraite. */
const DOCKER_TARGET_SUBS = new Set(["logs", "up", "restart", "exec", "ps", "describe", "delete"]);
/** Flags courts docker dont le token suivant est une valeur (ex. -f compose.yml, -p proj). */
const DOCKER_SHORT_VALUE_FLAGS = new Set(["f", "p", "n", "e", "u", "w", "l"]);
/** Flags longs docker/compose dont le token suivant est une valeur (ex. --tail 200). */
const DOCKER_LONG_VALUE_FLAGS = new Set([
  "--file", "--tail", "--since", "--until", "--scale", "--name", "--project-name",
  "--profile", "--env-file", "--context", "--format", "--user", "--workdir",
  "--entrypoint", "--health-cmd", "--memory", "--gpus", "--index", "--detach-keys",
]);
const SEGMENT_OP = /^(?:&&|\|\||[;|])$/;

/**
 * Avance au-delà des flags docker/compose (flags courts nus ou en cluster,
 * flags longs, paires flag=valeur et flag valeur) ; retourne l'indice du
 * prochain token non-flag.
 */
function dockerSkipFlags(tokens, j) {
  while (j < tokens.length) {
    const t = tokens[j];
    if (/^--[\w-]+=/.test(t)) { j++; continue; }
    if (/^--[\w-]+$/.test(t)) {
      if (DOCKER_LONG_VALUE_FLAGS.has(t) && j + 1 < tokens.length && !tokens[j + 1].startsWith("-")) j += 2;
      else j++;
      continue;
    }
    if (/^-[-\w]+$/.test(t)) {
      const last = t[t.length - 1];
      if (DOCKER_SHORT_VALUE_FLAGS.has(last) && j + 1 < tokens.length && !tokens[j + 1].startsWith("-")) j += 2;
      else j++;
      continue;
    }
    break;
  }
  return j;
}

/**
 * Extrait la cible (service/conteneur) d'une commande docker / docker compose /
 * docker-compose sur les sous-commandes logs|up|restart|exec|ps|describe|delete,
 * en ignorant correctement les flags (courts, longs avec =, paires flag+valeur).
 * Retourne undefined si aucun binaire docker ou aucune cible identifiable.
 */
export function dockerServiceTarget(command) {
  const tokens = String(command ?? "").trim().split(/\s+/).map((t) => t.replace(/^['"]|['"]$/g, ""));
  for (let i = 0; i < tokens.length; i++) {
    const bin = tokens[i].split("/").pop().toLowerCase();
    if (bin !== "docker" && bin !== "docker-compose") continue;
    let j = dockerSkipFlags(tokens, i + 1);
    if (j >= tokens.length || SEGMENT_OP.test(tokens[j])) continue;
    // docker compose ... : `compose` est une méta-sous-commande, chercher la vraie.
    if (bin === "docker" && tokens[j] === "compose") {
      j = dockerSkipFlags(tokens, j + 1);
      if (j >= tokens.length || SEGMENT_OP.test(tokens[j])) continue;
    }
    if (!DOCKER_TARGET_SUBS.has(tokens[j])) continue;
    j = dockerSkipFlags(tokens, j + 1);
    if (j < tokens.length && !SEGMENT_OP.test(tokens[j])) return tokens[j];
  }
  return undefined;
}

const SYSOPS_BINS = new Set([
  "ansible", "ansible-playbook", "systemctl", "journalctl",
  "iptables", "nft", "tcpdump", "terraform", "tofu", "nginx", "haproxy", "wg",
]);

const OCR_AUDIO_TOKEN = /(?:^|[_.-])(?:ocr|paddleocr|surya|tesseract|whisper|faster-whisper|ffmpeg|sox|vad)(?:$|[_.-])/;

export const DEFAULT_EXTRACTORS = [
  {
    id: "k8s-inference",
    match({ toolName, invoked }) {
      if (toolName !== "bash") return false;
      return invoked.some(({ bin, sub }) =>
        K8S_INFERENCE_BINS.has(bin) ||
        (/^python3?(?:\.\d+)?$/.test(bin) && /^(?:vllm|sglang|torch\.distributed\.run|accelerate|deepspeed)(?:\.|$)/.test(sub))
      );
    },
    extract({ command, rawText, isError }) {
      const scan = boundedSlice(rawText);
      const parts = [];

      const podOrModel =
        dockerServiceTarget(command) ??
        command.match(/\b(?:logs|describe|exec|delete)\s+(?:-[a-zA-Z]+\s+\S+\s+)*([a-z0-9][a-z0-9._/-]{2,})/i)?.[1] ??
        command.match(/--model(?:=|\s+)(\S+)/i)?.[1];
      if (podOrModel && !podOrModel.startsWith("-")) parts.push(`target=${podOrModel}`);

      const exitedMatch = scan.match(/exited with code (\d+)/i);
      const exitCodeMatch = scan.match(/\bExitCode=(\d+)/);
      const signals = [
        firstMatch(scan, /CUDA out of memory(?:\.[^;\n]{0,45})?/i),
        firstMatch(scan, /CUDA error: [^\n]{1,60}/i),
        firstMatch(scan, /\b(?:OOMKilled|CrashLoopBackOff|ImagePullBackOff|CreateContainerConfigError)\b/),
        exitedMatch ? `exited with code ${exitedMatch[1]}` : undefined,
        exitCodeMatch && exitCodeMatch[1] !== "0" ? `ExitCode=${exitCodeMatch[1]}` : undefined,
        firstMatch(scan, /driver failed programming external connectivity/i),
        firstMatch(scan, /\baddress already in use\b/i),
        firstMatch(scan, /\bunhealthy\b/i),
        firstMatch(scan, /\bRestarting\b/),
        firstMatch(scan, /\bNCCL\s+(?:WARN|ERROR)[^\n]{0,50}/i),
        firstMatch(scan, /\b(?:CUBLAS_STATUS|CUDNN_STATUS)_[A-Z_]+/),
        firstMatch(scan, /nvcc fatal[^\n]{0,70}/i),
        firstMatch(scan, /\bChildFailedError\b/),
        firstMatch(scan, /\brank \d+[^\n]{0,45}failed/i),
        firstMatch(scan, /\bkv_cache_usage\s*[=:]\s*[\d.]+%?/i),
        firstMatch(scan, /\b\d+(?:\.\d+)?\s*(?:tok(?:ens)?\/s|t\/s)\b/i),
        firstMatch(scan, /\b\d+\s*MiB\s*\/\s*\d+\s*MiB\b/i),
      ].filter(Boolean);
      parts.push(...signals.slice(0, 3));

      if (isError || signals.length === 0) {
        const err = lastErrorLine(scan);
        // Évite la redondance quand la ligne d'erreur est déjà résumée par un signal.
        if (err && !parts.some((p) => p.toLowerCase().includes(err.toLowerCase()))) parts.push(`err: ${err}`);
      }
      return uniqueParts(parts).join("; ");
    },
  },

  {
    id: "bash-sysops",
    match({ toolName, invoked }) {
      if (toolName !== "bash") return false;
      return invoked.some(({ bin, sub }) =>
        SYSOPS_BINS.has(bin) ||
        (bin === "ip" && /^(?:route|addr|link)$/.test(sub)) ||
        (bin === "ss" && sub.startsWith("-"))
      );
    },
    extract({ command, rawText, isError }) {
      const scan = boundedSlice(rawText);
      const parts = [];

      const recap = scan.match(/(\S+)\s*:\s*(ok=\d+\s+changed=\d+\s+unreachable=\d+\s+failed=\d+)/);
      if (recap) {
        parts.push(`host=${recap[1]}`, recap[2]);
      } else {
        const ip = firstMatch(scan, /\b(?:\d{1,3}\.){3}\d{1,3}(?:\/\d{1,2})?\b/) ??
          firstMatch(command, /\b(?:\d{1,3}\.){3}\d{1,3}(?:\/\d{1,2})?\b/);
        if (ip) parts.push(`host=${ip}`);
      }

      const unitState = firstMatch(scan, /Active:\s+\S+\s+\([^)]+\)/);
      if (unitState) parts.push(unitState);
      const tfPlan = firstMatch(scan, /Plan:\s+\d+\s+to add,\s+\d+\s+to change,\s+\d+\s+to destroy/i);
      if (tfPlan) parts.push(tfPlan);

      if (isError || !parts.length) {
        const err = lastErrorLine(scan);
        if (err) parts.push(`err: ${err}`);
      }
      return uniqueParts(parts).join("; ");
    },
  },

  {
    id: "test-build",
    match({ toolName, invoked }) {
      if (toolName !== "bash") return false;
      return invoked.some(({ bin, sub }) =>
        /^(?:pytest|mypy|ruff|vitest|jest)$/.test(bin) ||
        (bin === "cargo" && /^(?:test|check|build)$/.test(sub)) ||
        ((bin === "bun" || bin === "go") && sub === "test") ||
        (/^python3?(?:\.\d+)?$/.test(bin) && /^(?:pytest|mypy|ruff)$/.test(sub))
      );
    },
    extract({ rawText }) {
      const scan = boundedSlice(rawText);
      const parts = [];

      const summary =
        firstMatch(scan, /\b\d+\s+failed(?:,\s+\d+\s+passed)?(?:,\s+\d+\s+error[s]?)?/i) ??
        firstMatch(scan, /\b\d+\s+passed(?:,\s+\d+\s+skipped)?\b/i) ??
        firstMatch(scan, /test result:\s+\w+\.\s+\d+\s+passed;\s+\d+\s+failed/i) ??
        firstMatch(scan, /Found\s+\d+\s+errors?\s+in\s+\d+\s+files?/i);
      if (summary) parts.push(summary);

      const failedNames = [];
      for (const m of scan.matchAll(/^FAILED\s+([^\s]+)/gm)) {
        const shortName = m[1].split("::").slice(-1)[0];
        if (shortName && !failedNames.includes(shortName)) failedNames.push(shortName);
        if (failedNames.length >= 3) break;
      }
      if (failedNames.length) parts.push(`failed=[${failedNames.join(", ")}]`);

      if (!parts.length) {
        const err = lastErrorLine(scan);
        if (err) parts.push(`err: ${err}`);
      }
      return uniqueParts(parts).join("; ");
    },
  },

  {
    id: "ocr-audio",
    match({ toolName, invoked }) {
      if (OCR_AUDIO_TOKEN.test(String(toolName ?? "").toLowerCase())) return true;
      if (toolName !== "bash") return false;
      return invoked.some(({ bin, sub }) => {
        if (OCR_AUDIO_TOKEN.test(bin)) return true;
        if (/^(?:python3?(?:\.\d+)?|node|bun|bash|sh)$/.test(bin)) {
          const scriptName = sub.split("/").pop() ?? "";
          return OCR_AUDIO_TOKEN.test(scriptName);
        }
        return false;
      });
    },
    extract({ command, rawText, isError }) {
      const scan = boundedSlice(rawText);
      const parts = [];

      const pages = firstMatch(scan, /\b\d+\s+(?:pages?|segments?|chunks?|frames?)\b/i);
      if (pages) parts.push(pages);
      const conf = firstMatch(scan, /\b(?:avg_?conf|confidence|rtf|wer)\s*[=:]\s*[\d.]+%?/i);
      if (conf) parts.push(conf);

      const outPath =
        command?.match(/(?:--out(?:put)?|-o)(?:=|\s+)([^\s"']+)/i)?.[1] ??
        scan.match(/(?:saved|wrote|written)[^/\n]*(\/[^\s"'<>]+(?:\.json|\.jsonl|\.txt|\.md|\.wav|\.srt))/i)?.[1];
      if (outPath) parts.push(`artifact=${outPath}`);

      if (isError) {
        const err = lastErrorLine(scan);
        if (err) parts.push(`err: ${err}`);
      }
      return uniqueParts(parts).join("; ");
    },
  },
];

export class StubRegistry {
  constructor(extractors = DEFAULT_EXTRACTORS, { maxChars = DEFAULT_MAX_OBSERVATION_CHARS } = {}) {
    this.extractors = [...extractors];
    this.maxChars = maxChars;
  }

  /**
   * Comme extract(), mais retourne aussi le domaine de l'extracteur gagnant
   * ({ domain, observation }) ou null si aucun signal. Sert à la télémétrie
   * Jalon 2 (hybridStubsByDomain) sans dupliquer la logique de détection.
   */
  extractDetailed({ toolName, command = "", args = {}, result, isError }) {
    const rawText = extractResultText(result);
    const cmd = String(command ?? "");
    const ctx = {
      toolName: String(toolName ?? ""),
      command: cmd,
      invoked: invokedCommands(cmd),
      args,
      rawText,
      isError: Boolean(isError ?? result?.isError),
    };
    for (const extractor of this.extractors) {
      if (!extractor.match(ctx)) continue;
      const obs = extractor.extract(ctx);
      if (obs) return { domain: extractor.id, observation: truncateSafe(obs, this.maxChars) };
    }
    return null;
  }

  /**
   * Retourne une observation métier bornée (sans préfixe "→ "),
   * ou "" si aucun extracteur ne s'applique ou ne trouve de signal utile.
   */
  extract(ctx) {
    const detailed = this.extractDetailed(ctx);
    return detailed ? detailed.observation : "";
  }
}

export function mergeObservations(upstreamLabel, hybridLabel, maxChars = DEFAULT_MAX_OBSERVATION_CHARS) {
  const up = sanitizeOneLine(upstreamLabel);
  const hy = sanitizeOneLine(hybridLabel);
  if (!hy) return up;
  if (!up) return truncateSafe(hy, maxChars);
  const exitOnly = up.match(/^exit\s+\d+/)?.[0];
  const base = exitOnly ?? up;
  if (base.toLowerCase().includes(hy.toLowerCase())) return truncateSafe(base, maxChars);
  return truncateSafe(`${base}; ${hy}`, maxChars);
}

export const defaultStubRegistry = new StubRegistry();
