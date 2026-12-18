---
name: vibe-read-only-planning
description: Prepare an implementation plan with a read-only Vibe worker before the owner approves changes.
---

# Read-only planning

Start an isolated Vibe headless session with the read-only tool allowlist.
Pass the task and the boundaries in a prompt file. Keep the export directory
outside the checkout.

```text
vibe --workdir CHECKOUT --prompt-file BRIEF --approval-policy ask --enabled-tools read_file --enabled-tools grep --output json --output-dir EXPORT
```

Identify relevant files, current behavior, affected callers, proposed edits,
failure handling and decisive checks. Include open decisions and cite source
paths. Return the plan to the owner for approval.

After approval, the coordinator starts a normal execution session with the
approved plan and its checks. Keep the planning run's export as handoff evidence.
