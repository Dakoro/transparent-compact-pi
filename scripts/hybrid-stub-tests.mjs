import test from "node:test";
import assert from "node:assert/strict";
import { StubRegistry, mergeObservations } from "../extensions/hybrid/stub-registry.mjs";

const registry = new StubRegistry();

test("k8s-inference extracts pod target, OOM, KV usage and terminal error", () => {
  const output = [
    "INFO 11-28 15:01:02 engine.py:210 kv_cache_usage=98.4% running=12",
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.40 GiB",
    "RuntimeError: EngineCore failed to start (worker rank 3)",
  ].join("\n");

  const label = registry.extract({
    toolName: "bash",
    command: "kubectl logs -n inference vllm-glm53-0 --tail=500",
    result: { isError: true, content: [{ type: "text", text: output }] },
  });

  assert.match(label, /target=vllm-glm53-0/);
  assert.match(label, /CUDA out of memory/);
  assert.match(label, /kv_cache_usage=98\.4%/);
  assert.match(label, /EngineCore failed to start/);
  assert.ok(!label.includes("\n"));
  assert.ok(label.length <= 280);
});

test("bash-sysops extracts Ansible host recap and failure without dumping full log", () => {
  const output = [
    "PLAY [Configure edge firewalls] *****",
    "TASK [Apply nftables rules] *****",
    'fatal: [10.42.8.15]: FAILED! => {"msg": "Permission denied"}',
    "PLAY RECAP *****",
    "10.42.8.15 : ok=12 changed=3 unreachable=0 failed=1 skipped=0",
  ].join("\n");

  const label = registry.extract({
    toolName: "bash",
    command: "ansible-playbook -i prod.ini deploy-firewall.yml",
    result: { isError: true, content: [{ type: "text", text: output }] },
  });

  assert.match(label, /host=10\.42\.8\.15/);
  assert.match(label, /ok=12 changed=3 unreachable=0 failed=1/);
  assert.match(label, /FAILED!/);
  assert.ok(label.length <= 280);
});

test("test-build extracts pytest summary and up to 3 failing test names", () => {
  const output = [
    "FAILED tests/test_router.py::test_sticky_session - AssertionError",
    "FAILED tests/test_router.py::test_oom_fallback - TimeoutError",
    "=== 2 failed, 14 passed in 3.21s ===",
  ].join("\n");

  const label = registry.extract({
    toolName: "bash",
    command: "pytest tests/test_router.py -v",
    result: { isError: true, content: [{ type: "text", text: output }] },
  });

  assert.match(label, /2 failed, 14 passed/);
  assert.match(label, /failed=\[test_sticky_session, test_oom_fallback\]/);
});

test("ocr-audio keeps counts, confidence and artifact path while dropping raw payload", () => {
  const hugePayload = "RAW OCR LINE ".repeat(5000);
  const output = `Processed 18 pages in 4.2s (avg_conf=0.94)\nSaved JSON to /tmp/ocr_batch42.json\n${hugePayload}`;

  const label = registry.extract({
    toolName: "bash",
    command: "python run_ocr.py --input scans/batch42.pdf --out /tmp/ocr_batch42.json",
    result: { isError: false, content: [{ type: "text", text: output }] },
  });

  assert.match(label, /18 pages/);
  assert.match(label, /avg_conf=0\.94/);
  assert.match(label, /artifact=\/tmp\/ocr_batch42\.json/);
  assert.ok(!label.includes("RAW OCR LINE"));
  assert.ok(label.length <= 280);
});

test("ordinary commands return empty string to preserve upstream behavior", () => {
  const label = registry.extract({
    toolName: "bash",
    command: "ls -la && echo hello",
    result: { isError: false, content: [{ type: "text", text: "hello\n" }] },
  });
  assert.equal(label, "");
});

test("mergeObservations preserves upstream exit status and enforces strict cap", () => {
  const merged = mergeObservations("exit 1", "target=vllm-glm53-0; CUDA out of memory", 280);
  assert.equal(merged, "exit 1; target=vllm-glm53-0; CUDA out of memory");

  const capped = mergeObservations("exit 1", "x".repeat(500), 100);
  assert.ok(capped.length <= 100);
  assert.ok(capped.endsWith("…"));
});

test("file reads and searches mentioning vllm or ansible are never misclassified", () => {
  const log = "torch.OutOfMemoryError: CUDA out of memory\nfatal: [10.0.0.1]: FAILED!";
  assert.equal(registry.extract({ toolName: "bash", command: "grep vllm /var/log/app.log", result: log }), "");
  assert.equal(registry.extract({ toolName: "bash", command: "cat ansible-playbook.log", result: log }), "");
  assert.equal(registry.extract({ toolName: "bash", command: "rg run_ocr.py src/", result: "18 pages" }), "");
});
