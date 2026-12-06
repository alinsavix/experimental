---
name: organize-firefox-tabs
description: Safely inspect, analyze, focus, move, group, snapshot, and clean up tabs in the user's live Firefox session through the firefox_tabs MCP tools. Use for Firefox tab inventories, duplicate or stale-tab review, topical grouping, tab navigation, window organization, recovery snapshots, and explicitly approved tab closure.
---

# Organize Firefox Tabs

Check `firefox_status` before doing tab work. It returns a structured `diagnosis`
and read-only checks for the runtime config, native-host registration, manifest,
and launcher. Report the specific failed check instead of treating every failure
as an extension problem.

If the `firefox_status` tool itself is unavailable, the Codex MCP server was not
loaded. Do not attribute that to Firefox. Resolve the plugin root as two
directories above this `SKILL.md`, run the read-only diagnostic
`node <plugin-root>/dist/preflight.mjs`, and explain both results separately:

- MCP tools unavailable means the plugin's MCP server is not active in this Codex task.
- A failed standalone preflight identifies a native-host prerequisite problem.
- A successful standalone preflight means Firefox setup looks valid; enable the
  plugin/MCP server and start a new Codex task.

If `firefox_status` reports a failed preflight or Firefox is disconnected:

1. Explain the exact `diagnosis.code`, failed check, and suggested next step.
2. Resolve the plugin root as two directories above this `SKILL.md`.
3. Offer to run `node <plugin-root>/dist/install-native-host.mjs`.
4. Run the installer only after the user approves the external system change.
5. Ask the user to install or reload the signed XPI when necessary.
6. Retry `firefox_status` after Firefox reconnects.

## Inspect and analyze

Use `tabs_list` for inventory and `tabs_analyze` for duplicate or stale-tab analysis. Exclude private tabs unless the user explicitly asks to include them and Firefox has granted private-window access.

Summarize findings before proposing mutations. Present every proposed tab as a separately numbered item, with its title and domain. Keep those numbers stable throughout the review so the user can identify tabs to keep or close; include tab IDs only when needed to distinguish tabs.

## Focus, move, and group

Use `tabs_focus` when the user asks to open or switch to a known tab.

Before moving or grouping many tabs, describe the intended windows, order, or group names. Do not group pinned tabs. Prefer reversible grouping or movement when the user's cleanup intent is ambiguous.

Use `tabs_move_to_new_window` to open a new normal window with selected tabs. Pinned tabs appear first; report the returned window ID and any `missingTabIds` or `unmovedTabIds`. If `moveError` is present, the window was created but some tabs did not move.

## Repeated cleanup rounds

When helping a user clean up tabs, work with them in repeated review-and-close rounds until they indicate they are done. After each completed review round, proactively propose another numbered group of tabs that share a general category, unless the user asks you to wait. Prefer batches of 20-40 where practical; follow the user's requested group size, including smaller coherent groups. Do not offer isolated single-tab rounds when a coherent larger batch is available; combine scarce obvious candidates with related candidates or move on to topical groups. Active tabs, personal project pages, and non-descriptive titles may be included in review groups; identify uncertain candidates without assuming they are disposable. Start with obvious candidates: exact duplicates, stale login pages, and error pages. Verify the tab titles and URLs and do not assume every login or error page is disposable. Once those candidates have been reviewed, identify coherent topical groups and offer them in manageable numbered batches. Preserve the user's ability to focus, keep, or close individual numbered tabs. Never close a proposed group without explicit approval, and do not keep proposing groups after the user says they are done.

## Snapshot and close

Treat closing as a two-stage workflow:

1. Call `tabs_snapshot` before broad cleanup.
2. Create a plan with `tabs_plan_close` or `tabs_plan_duplicate_cleanup`. Record each proposed tab's ID, exact title, and exact URL, and retain the mapping to its displayed number.
3. Show every proposed tab as a separately numbered item, label active tabs, and include protected tabs and the recovery snapshot location. The user's proposal does not expire.
4. Wait for explicit approval, including any numbered exclusions or selections. Never infer approval from a general request to organize or clean tabs.
5. Before closing, verify each approved tab still has the same ID, title, and URL as proposed. Skip changed, missing, pinned, audible, or private tabs and report them. Active tabs may close when included in the user-approved selection: create the plan with `includeActive: true` and use its returned `confirmationRequired`. This also covers an approved tab becoming active during review. A numbered selection or "close all" approving the displayed batch is sufficient; do not ask for a second confirmation solely because a tab is active. General cleanup intent alone is not approval.
6. The current plugin's internal close plans expire after ten minutes or may be lost when its server restarts. If necessary, create a fresh `tabs_plan_close` for only the approved, unchanged tab IDs, preserving any approved active-tab opt-in. Compare the new plan's exact IDs, titles, and URLs with the original proposal before applying; exclude any changed or protected tabs. This is an internal implementation detail and does not expire the user's proposal or require renewed approval for the same unchanged selection. If an approved subset requires a fresh plan, use the same procedure. Never expand the approved selection.
7. Before applying a revised or subset plan, expose its complete closable and protected tab lists in the tool output visible to the approval reviewer, including each tab ID, exact title, and exact URL. Explicitly compare that list against the original proposal and the user-approved selections. Do not reduce this evidence to counts or hide it in a combined tool call; create and inspect the plan in a separate call before applying it. Call `tabs_apply_close` only for the approved selection using the plan's exact `confirmationRequired` string (`APPLY APPROVED CLOSE PLAN INCLUDING ACTIVE TABS` when `includeActive: true`). The agent supplies this protocol string; the user does not need to type it. The plugin also rechecks title, URL, and protections at application time. If a newly created plan differs from the approved selection, skip the differences and report them; seek clarification only if the user's selection is ambiguous.

If the loaded tool schema lacks `includeActive` or the active-tab confirmation string, report that the loaded MCP server is outdated. Update the installed Codex plugin from the rebuilt package and restart its MCP server/start a new Codex task to refresh tool schemas. Reloading only the Firefox extension does not update the MCP tools. Do not work around an outdated schema by silently changing focus or calling the native bridge directly.

## Recover and report

After mutations, report what changed and what was skipped. Point to the recovery snapshot and Firefox's Recently Closed Tabs when recovery may be useful. Do not claim an operation succeeded unless its tool result confirms it.
