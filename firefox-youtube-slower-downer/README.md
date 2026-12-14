# YouTube Slower Downer

A small, self-contained Firefox extension that disables YouTube's hold-to-speed-up
gestures. Normal Space play/pause and YouTube's speed menu remain available.

The extension runs only on HTTPS YouTube pages, including embedded players on
YouTube domains. It has no dependencies at runtime, background process, storage,
analytics, network requests, or custom update feed. You can inspect the complete
installed code in `extension\content.js` and `extension\manifest.json`.

## Try it locally

In Firefox 142 or newer:

1. Open `about:debugging#/runtime/this-firefox`.
2. Select **Load Temporary Add-on** and choose `extension\manifest.json`.
3. Reload any open YouTube tabs.

Firefox removes temporary extensions when it restarts. Disable other extensions
that change YouTube keyboard shortcuts while checking this extension.

## Sign and install permanently

This uses the same credentials-file format and unlisted Mozilla signing workflow
as `firefox-tab-organizer`. Node.js 22 or newer is required for the development
tools, not for the installed extension.

Install the pinned development tools:

```powershell
npm ci
```

Create `.amo-credentials.json` here using your Mozilla Add-ons developer
credentials. You can copy that ignored file from your tab organizer checkout.
Never commit it:

```json
{
  "apiKey": "your AMO API key",
  "apiSecret": "your AMO API secret"
}
```

Then double-click `sign-extension.cmd`, or run:

```powershell
.\sign-extension.cmd
```

This submits only `extension` to Mozilla using the unlisted channel. It saves the
signed XPI under `artifacts\amo\submission-*` and opens it with the default XPI
application. Confirm **Add** in Firefox. If it does not open in Firefox, use
**Install Add-on From File** in Firefox's Add-ons Manager.

Use `.\sign-extension.cmd -NoInstall` to sign without opening the result.
Alternatively, set `AMO_API_KEY` and `AMO_API_SECRET` in the environment and run
`npm run sign:extension`. Increment the version in `extension\manifest.json`
before signing an update. Install updates manually; no public extension
publisher controls this extension's update feed.

## Behavior and limits

- **Space play/pause:** The extension handles unmodified Space on the video or
  page background. It blocks both the initial event and repeats before YouTube
  can start a hold timer. One press toggles playback once.
- **Normal typing:** Editable fields and interactive controls keep their own
  Space handling. Modified shortcuts are left alone.
- **Pointer hold:** A primary press on the video surface records that video's
  current speed. Speed changes during the hold are restored without blocking
  clicks, seeking, or settings-menu input.
- **Manual speed selection:** Outside a video-surface hold, playback-speed changes
  pass through unchanged, including deliberate 2x playback.

Pointer protection reacts to playback-speed changes; it does not remove
YouTube's gesture handler. A brief speed change or YouTube's hold indicator may
still appear. Controls and player layouts can change as YouTube rolls out updates.
The automated checks simulate DOM events; they do not prove compatibility with
the current live YouTube player.

Before relying on a release, check a normal video, Shorts, fullscreen, and an
embedded player. Check tap/held Space, typing spaces in search and comments,
tap/held mouse, seeking, and manual speed selection before and after a hold.
Repeat with a non-default speed, such as 1.5x.

## Development

```powershell
npm test
npm run lint
npm run build
```

The build produces an unsigned ZIP under `artifacts`. The ZIP cannot be installed
permanently in standard Firefox without signing. Only files inside `extension`
are packaged; development tools and signing credentials are excluded.

The public [YouTube 2x Click Speed Disable extension](https://addons.mozilla.org/en-US/firefox/addon/youtube-2x-click-speed-disable/)
inspired the approach. This is a separate implementation and extension identity;
it does not install or update from that publisher.

## License

GNU General Public License version 3 only (`GPL-3.0-only`), matching
`firefox-tab-organizer`. See [LICENSE](LICENSE) for the full text.
`amo-metadata.json` declares the same license for Mozilla signing.
