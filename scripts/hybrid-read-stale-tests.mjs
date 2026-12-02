import test from "node:test";
import assert from "node:assert/strict";
import { findStaleRetainedReads, extractBashMutatedPaths } from "../extensions/hybrid/read-stale.mjs";

const CWD = "/repo";

const toolCallEntry = (id, callId, name, args) => ({
  id,
  type: "message",
  message: { role: "assistant", content: [{ type: "toolCall", id: callId, name, arguments: args }] },
});

const toolResultEntry = (id, callId, toolName, isError = false) => ({
  id,
  type: "message",
  message: { role: "toolResult", toolCallId: callId, toolName, isError, content: [{ type: "text", text: "ok" }] },
});

test("read -> edit marks FIRST snapshot stale while subsequent read (LATEST) stays fresh", () => {
  const entries = [
    toolCallEntry("e1", "c1", "read", { path: "infra/vllm.yaml" }),
    toolResultEntry("e2", "c1", "read", false),
    toolCallEntry("e3", "c2", "edit", { path: "infra/vllm.yaml" }),
    toolResultEntry("e4", "c2", "edit", false),
    toolCallEntry("e5", "c3", "read", { path: "infra/vllm.yaml" }),
    toolResultEntry("e6", "c3", "read", false),
  ];

  const reads = [
    { entryId: "e2", path: "/repo/infra/vllm.yaml" },
    { entryId: "e6", path: "/repo/infra/vllm.yaml" },
  ];

  const stale = findStaleRetainedReads(entries, reads, CWD);
  assert.equal(stale.size, 1);
  assert.deepEqual(stale.get("e2"), {
    readEntryId: "e2",
    path: "/repo/infra/vllm.yaml",
    modifiedBy: "edit",
    lastMutationEntryId: "e4",
    mutationCount: 1,
  });
  assert.equal(stale.has("e6"), false);
});

test("failed write or edit (isError=true) does not mark retained read stale", () => {
  const entries = [
    toolCallEntry("e1", "c1", "read", { path: "infra/vllm.yaml" }),
    toolResultEntry("e2", "c1", "read", false),
    toolCallEntry("e3", "c2", "write", { path: "infra/vllm.yaml" }),
    toolResultEntry("e4", "c2", "write", true),
  ];

  const stale = findStaleRetainedReads(entries, [{ entryId: "e2", path: "/repo/infra/vllm.yaml" }], CWD);
  assert.equal(stale.size, 0);
});

test("multiple mutations accumulate mutationCount and retain latest tool", () => {
  const entries = [
    toolCallEntry("e1", "c1", "read", { path: "app.py" }),
    toolResultEntry("e2", "c1", "read", false),
    toolCallEntry("e3", "c2", "edit", { path: "app.py" }),
    toolResultEntry("e4", "c2", "edit", false),
    toolCallEntry("e5", "c3", "write", { path: "app.py" }),
    toolResultEntry("e6", "c3", "write", false),
  ];

  const stale = findStaleRetainedReads(entries, [{ entryId: "e2", path: "/repo/app.py" }], CWD);
  assert.equal(stale.get("e2")?.modifiedBy, "write");
  assert.equal(stale.get("e2")?.mutationCount, 2);
  assert.equal(stale.get("e2")?.lastMutationEntryId, "e6");
});

test("extractBashMutatedPaths detects redirects, sed -i, tee, cd chains, git checkout, and ignores /dev/null", () => {
  assert.deepEqual(
    extractBashMutatedPaths("cd infra && sed -i 's/8000/8080/g' vllm.yaml", CWD),
    ["/repo/infra/vllm.yaml"],
  );
  assert.deepEqual(
    extractBashMutatedPaths('echo "a: 1" >> "my dir/app.yaml" 2>&1', CWD),
    ["/repo/my dir/app.yaml"],
  );
  assert.deepEqual(
    extractBashMutatedPaths("echo ok > /dev/null 2>&1 && grep vllm infra/vllm.yaml", CWD),
    [],
  );
  assert.deepEqual(
    extractBashMutatedPaths("git checkout -- infra/vllm.yaml", CWD),
    ["/repo/infra/vllm.yaml"],
  );
  assert.deepEqual(
    extractBashMutatedPaths("sed 's/foo/bar/' infra/vllm.yaml", CWD),
    [], // sans -i, sed ne modifie pas le fichier
  );
});

test("bash tool and bashExecution user commands mark matching retained reads as bash_heuristic", () => {
  const entries = [
    toolCallEntry("e1", "c1", "read", { path: "infra/vllm.yaml" }),
    toolResultEntry("e2", "c1", "read", false),
    { id: "e3", type: "message", message: { role: "bashExecution", command: "git restore infra/vllm.yaml", exitCode: 1 } },
    { id: "e4", type: "message", message: { role: "bashExecution", command: "git restore infra/vllm.yaml", exitCode: 0 } },
  ];

  const stale = findStaleRetainedReads(entries, [{ entryId: "e2", path: "/repo/infra/vllm.yaml" }], CWD);
  assert.equal(stale.get("e2")?.modifiedBy, "bash_heuristic");
  assert.equal(stale.get("e2")?.lastMutationEntryId, "e4");
  assert.equal(stale.get("e2")?.mutationCount, 1);
});
