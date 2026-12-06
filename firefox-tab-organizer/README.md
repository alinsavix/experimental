# Firefox Tab Organizer for Codex

This project gives Codex structured access to the tabs in your existing Firefox
session. It does not use screenshots or mouse automation.

The data path is local:

```text
Codex -> MCP server -> authenticated localhost socket -> native host -> Firefox extension -> Tabs API
```

The extension can inventory, focus, move, and group tabs. Closing is deliberately
two-phase: Codex first creates a review plan and recovery snapshot, and can only
apply that exact plan for ten minutes. Pinned, active, audible, changed, and
private-window tabs are protected by default. Explicit close plans can opt in
to active tabs with explicit approval of the selected tabs and the protocol's
stronger confirmation string. The same approval remains valid if focus changes
during review; a second user confirmation is not required.

## Requirements

- Windows, macOS, or Linux
- Current desktop Firefox (150 or newer)
- Node.js 18 or newer
- Codex desktop app, CLI, or IDE extension with local MCP support

## Build and install the Codex plugin

Build the self-contained plugin package:

```sh
npm install
npm run build
```

The distributable package is written to
`plugins/firefox-tab-organizer`. It includes the skill, MCP declaration,
bundled MCP server, bundled native host, cross-platform installer and
uninstaller, native-host manifest template, and license. End users do not need
to run `npm install` inside that package.

To test this checkout as a local marketplace:

```sh
codex plugin marketplace add .
codex plugin add firefox-tab-organizer@lupine
```

Start a new Codex task after installation. On first use, the
`organize-firefox-tabs` skill checks the Firefox connection and offers to run
the packaged per-user native-host installer with approval.

For Git distribution, publish a repository whose root contains
`.agents/plugins/marketplace.json` and `plugins/firefox-tab-organizer`.
Because this project currently lives inside the larger `experimental`
monorepo, either publish this directory as a standalone repository or add an
equivalent marketplace catalog at the monorepo root.

## Develop from source

From this directory:

```sh
npm install
npm run install:native-host
npm run configure
```

Run the read-only connection preflight at any time with:

```sh
npm run preflight
```

The preflight distinguishes missing runtime configuration, missing native-host
registration, invalid manifests, missing launchers, and a valid installation
whose Firefox extension is simply not connected. The packaged plugin includes
the same diagnostic as `dist/preflight.mjs`, so it can be run even when Codex
did not load the plugin's MCP tools.

Firefox extensions cannot install native applications or Windows registry
entries themselves. Products that use native messaging normally ship a
separate desktop application or OS installer that provisions the native host;
this project uses a small per-user Node installer instead.

The native-host installer detects the current platform and installs a per-user
Firefox native-messaging manifest:

- Windows: registers the manifest under `HKCU\Software\Mozilla\NativeMessagingHosts`
- macOS: writes it under `~/Library/Application Support/Mozilla/NativeMessagingHosts`
- Linux: writes it under `~/.mozilla/native-messaging-hosts`

No administrator privileges are required. The installer generates a random
localhost port and 256-bit token, and the bridge listens only on `127.0.0.1`.

The older `scripts\install-windows.ps1` command remains as a compatibility
wrapper around the cross-platform installer.

### Install the Firefox extension

Install the signed XPI. For development, open
`about:debugging#/runtime/this-firefox`, select **Load Temporary Add-on**, and
choose `extension/manifest.json`. Firefox removes temporary extensions on
restart.

### Sign and install locally

For a single-user release, create `.amo-credentials.json` in the project root
with API credentials from the AMO Developer Hub:

```json
{
  "apiKey": "your AMO API key",
  "apiSecret": "your AMO API secret"
}
```

The file is ignored by Git. Double-click `sign-extension.cmd`, or run:

```powershell
.\sign-extension.cmd
```

The signing script sends `amo-metadata.json` to AMO so the version is marked
GPL-3.0-only. Firefox does not support a license field in `manifest.json`.

This uploads the extension to AMO using the unlisted channel, waits for the
signed XPI, saves it under `artifacts\amo`, and opens it in Firefox for the
final Add confirmation. To submit a listed/public version:

```powershell
.\sign-extension.cmd -Channel listed
```

Use `-NoInstall` to sign and download without opening Firefox.

### Add the MCP server to Codex

Open `runtime/codex-config.toml`. Copy that table into
`~/.codex/config.toml`, or add an STDIO MCP server named `firefox_tabs` in
**Codex Settings -> MCP servers**:

- Command: the absolute Node executable shown in `runtime/codex-config.toml`
- Argument: the absolute path to `src/mcp-server.mjs`
- Working directory: this project directory

Restart Codex after adding the server. The Firefox extension reconnects every
three seconds, so either startup order works.

## Per-user data

Authentication configuration and recovery snapshots live outside the checkout:

- Windows: `%LOCALAPPDATA%\Lupine\FirefoxTabOrganizer`
- macOS: `~/Library/Application Support/Lupine/FirefoxTabOrganizer`
- Linux: `${XDG_DATA_HOME:-~/.local/share}/lupine/firefox-tab-organizer`

Existing `runtime/config.json` credentials and `data/snapshots` files are
migrated when the installer first runs. Set
`FIREFOX_TAB_ORGANIZER_DATA_DIR`, `FIREFOX_TAB_ORGANIZER_CONFIG`, or
`FIREFOX_TAB_ORGANIZER_SNAPSHOT_DIR` to override the defaults.

## Safe workflow

Ask Codex to:

1. Check `firefox_status` and run `tabs_snapshot`.
2. Run `tabs_analyze` and summarize the inventory.
3. Propose duplicate removals and topical groups.
4. Create a close plan with `tabs_plan_close`.
5. Show the exact plan and wait for your approval.
6. Only then call `tabs_apply_close`.

Active tabs are excluded unless `tabs_plan_close` is called with
`includeActive: true`. Such a plan identifies the included active tabs and
returns `confirmationRequired`, which the agent passes to `tabs_apply_close`.
Explicit approval of the displayed numbered selection (including "close all")
is sufficient. This opt-in also covers selected tabs activated during review.
Pinned, audible, private, and changed tabs remain protected.

The user's proposal does not expire. If the internal ten-minute plan expires,
the agent verifies the original IDs, exact titles, and URLs, then recreates a
plan for only the approved, unchanged selection.

If `includeActive` or the stronger confirmation is missing from the available
tools, rebuild and update the installed Codex plugin, then restart its MCP
server and start a new Codex task. Reloading the Firefox extension alone cannot
refresh MCP tool schemas.

Firefox's built-in **Recently Closed Tabs** remains available as an additional
recovery path.

## Tools

- `firefox_status`: connection health plus native-host installation preflight
- `tabs_list`: full structured inventory
- `tabs_analyze`: exact/canonical duplicates and stale candidates
- `tabs_plan_duplicate_cleanup`: safe duplicate close plan
- `tabs_plan_close`: explicit close plan plus snapshot, with opt-in active-tab support
- `tabs_apply_close`: applies an approved, unexpired plan
- `tabs_group`: creates and labels a Firefox tab group
- `tabs_move`: moves tabs within or between existing windows
- `tabs_move_to_new_window`: opens a window with selected tabs; pinned tabs appear first
- `tabs_focus`: activates a tab
- `tabs_snapshot`: saves all non-private tabs

## License

The Firefox extension, native host, and Codex plugin are licensed under
GPL-3.0-only. See `LICENSE`; the extension package also contains a copy.

## Uninstall

Remove the extension from Firefox, remove the MCP entry from Codex, and run:

```sh
npm run uninstall:native-host
```

Uninstalling removes the Firefox registration and launcher but preserves runtime
configuration and recovery snapshots. The older
`scripts\uninstall-windows.ps1` command remains as a compatibility wrapper.

## Security notes

- The server binds to loopback only and authenticates the native host with a
  generated token.
- No page contents, cookies, browsing history, or form data are read. The
  extension receives only tab metadata exposed by Firefox's Tabs API.
- Private tabs are excluded unless a read-only inventory explicitly requests
  them and Firefox has separately granted private-window access to the extension.
- Runtime secrets and recovery snapshots are stored in the current user's data
  directory and are not part of the project or plugin package.
