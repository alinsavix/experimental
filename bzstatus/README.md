# Backblaze Status Monitor

A simple Python GUI application to monitor the status of your Backblaze backup client on Windows.

## Features

- **Real-time Status Monitoring**: View the current state of your Backblaze client (Running, Paused, etc.)
- **Current File Display**: See which file is currently being backed up
- **Full Work List**: Read Backblaze's actual scheduler list, with its exclusions already applied
- **Fallback Diagnostics**: Inspect the capped report or reconstruct an exclusion-filtered backlog when no work list is available
- **Per-Drive Totals**: See remaining file counts and sizes for each selected drive
- **Report Ages**: Distinguish the app's refresh time from Backblaze's totals and sample timestamps
- **On-Demand Analysis**: Build a persistent local upload-history cache, with progress and cancellation
- **Progress Tracking**: Monitor backup progress percentage
- **Auto-refresh**: Automatically updates every 10 seconds
- **Clean GUI**: Simple and intuitive tkinter-based interface

## Requirements

- Python 3.8 or higher
- Windows OS with Backblaze installed
- No external Python packages required (uses only standard library)

## Installation

1. Clone or download this repository:
```bash
git clone <repository-url>
cd bzstatus
```

2. No additional dependencies needed - the application uses only Python standard library modules.

## Usage

Run the application with:

```bash
python bzstatus_gui.py
```

Or on Windows, you can double-click `bzstatus_gui.py` if Python is associated with `.py` files.

## How It Works

The application monitors Backblaze by:

1. **Service Detection**: Checks if the Backblaze Backup Service is running
2. **Status Reports**: Reads transmission and pause status from Backblaze's XML reports
3. **Scheduler Work List**: Reads complete `bz_todo_*.dat` lists and removes matching completed uploads from the batch's `bz_done` file
4. **Backlog Reports**: Reads local scheduler totals and per-drive breakdowns, separately from the capped path sample
5. **Optional Reconstruction**: Applies installed rules and user exclusions to finalized file-scan indexes, then compares them with upload history

### Data Sources

The application reads `C:\ProgramData\Backblaze\bzdata\`, including status XML,
`bzreports\`, finalized `bzfilelists\*_filelist.dat` indexes, and
`bzbackup\bzdatacenter\bz_todo_*.dat` work lists and `bz_done_*.dat` upload history.
It never writes to Backblaze's
data directory. Old log paths and guessed CLI commands are not used to invent
pending entries when the report is empty or unavailable.

## GUI Overview

### Status Section
- **Client Status**: Shows if Backblaze is Running, Paused, or Not Running (color-coded)
- **Current File**: Displays the file currently being backed up
- **Progress**: Backup progress percentage
- **Total Pending**: Backblaze's reported count and size, independent of the selected list
- **App Refreshed**: Timestamp of the app's last status refresh
- **Backblaze Reports**: Write timestamps and ages of the totals and path sample
- **Drive Table**: Remaining files and bytes per selected drive, with reconstructed counts alongside when available

### Control Buttons
- **Refresh Now**: Force a fresh read of status, totals, and sample, even with auto-refresh off or file-watch mode enabled
- **Auto-refresh**: Toggle automatic updates (every 10 seconds)

### Files List
A source selector defaults to **Backblaze work list**. **Backblaze sample** and
**Reconstructed candidates** are separate diagnostic sources, not substitutes for
the actual work list.
The table shows:
- Full file paths from the selected source
- File sizes in human-readable format (KB, MB, GB)
- Status of each file

A **Search** box above the table filters the list as you type. Space-separated
terms are ANDed, so `mozilla metadata` matches paths containing both. `Ctrl+F`
jumps to the box, `Esc` or **Clear** empties it. Filtering only affects which rows
are displayed. The "Total Pending" count and size always come from Backblaze's totals,
not the sample or candidate count. Search and sorting cover the entire selected source;
the table renders 2,000 matching rows per page to stay responsive. **Previous page**
and **Next page** let you browse every match without narrowing the search.
Candidate pages, searches, and sorts run against the cache in a background worker,
so even very large candidate sets do not have to be loaded into GUI memory.
`Ctrl+C` or the context menu copies selected paths.

**Note on truncation**: Backblaze caps `bzlist_filesremaining.txt` at ~10 KB and marks
the cut with a literal `...MORE_FILES...` line. That marker is not a real file; it is
dropped from the list. The sample can contain only a few dozen files and can be
hours older than the totals. The app labels it as a sample and shows its age;
refreshing the app does not force Backblaze to regenerate it.

### Where the backlog numbers come from

Backblaze writes several different reports. They can describe different backup
passes even when their filesystem timestamps are recent:

| What | Where | Contents |
|---|---|---|
| Full work list | `bzbackup\bzdatacenter\bz_todo_*.dat` | File IDs, modification times, sizes, and paths selected by Backblaze's scheduler |
| Local backlog totals | `bzreports\bzstat_remainingbackup.xml` | Remaining files and bytes, including per-volume totals |
| Local selection totals | `bzreports\bzstat_totalbackup.xml` | Selected files and bytes, including per-volume totals |
| Exported totals (fallback) | `bzreports\bzhost_testimony_x.xml` | Host testimony; it can retain older totals despite a newer write timestamp |
| Sample of the list | `bzreports\bzlist_filesremaining.txt` | First ~10 KB of paths, then `...MORE_FILES...` |

The app prefers the local scheduler totals over exported testimony and shows the
source and report age. These are snapshots, not instantaneous filesystem measurements.

### Full Backblaze work list

The default view reads the complete scheduler work list, not the capped report.
It does not guess whether a file is selected or reapply exclusions: Backblaze has
already made that decision. Matching completed full-file uploads are removed using
the corresponding batch's upload log; partial large-file chunks do not count as
completed files. The list is checked on every refresh, independently of the sample's
file-watch setting. Reading this list does not require the multi-GB history scan.

Work-list files may exist only during backup cycles. The app saves the latest
successfully read list in `%LOCALAPPDATA%\bzstatus\work-queue-<installation hash>.json`.
When the active list disappears, the retained list is explicitly labelled **Saved
snapshot only**, with its original generation time; it is not presented as a live
queue, and its rows are marked **Saved snapshot (not live)** rather than queued.
A local scheduler report confirming zero remaining files and bytes retires the
saved list if the report is at least as recent as the snapshot's last successful
read. This is saved to disk too, so completed entries do not reappear after a
restart. Older totals, exported testimony, and unavailable reports do not clear
the snapshot; an active work list always takes precedence.
If no active or saved list is available, the app says so rather than showing
millions of indexed files as pending. The snapshot contains filenames and metadata,
not file contents.

### Reconstruct backlog (fallback)

Click **Reconstruct backlog** to compare each selected drive's finalized scan
index with upload history. This runs in a worker thread; normal status monitoring
continues. **Cancel analysis** keeps the previous completed snapshot.

Reconstruction applies `bzinfo.xml` drive selection, directory exclusions,
excluded extensions and maximum file size, plus the installed mandatory and
editable filename rules. Folder exclusions are case-insensitive, respect path
boundaries, and apply across drive letters, just as Backblaze's
[Windows exclusions](https://www.backblaze.com/computer-backup/docs/configure-exclusions-windows)
do. Every condition in a filename rule must match; `doesNotContain` exceptions and
OS-specific rules are respected. Unknown conditions or missing rule files produce
an error instead of silently generating an unfiltered list.

The analyzer supports version-5, tab-separated history records: normal uploads,
deduplicated uploads, completed large files, deletions, and version expunges.
Recognized retention-setting markers and symbolic-link scan entries are ignored.
Individual large-file chunks do not count as a completed file. It follows
Backblaze's newer-modification-time comparison, preserving unsigned 64-bit ordering;
an older or equal timestamp is not treated as a change just because its size differs.
It reports a reason for each candidate:
no upload found, changed, or deleted/expunged.

The first analysis can read many GB and take several minutes. Its SQLite cache is
stored in `%LOCALAPPDATA%\bzstatus\backlog-<installation hash>.sqlite3`, outside the
repository and Backblaze data. The cache contains local filenames and metadata
(not file contents), and can itself become large; SQLite may also create `-wal`
and `-shm` sidecar files. Completed results are available
after restarting the app. Further analyses reuse unchanged history and read only
appended/new records (verifying the old prefix of growing files against its cached
hash first); rewritten or removed history triggers a rebuild. Finalized
scan indexes are reread on each analysis. In-progress `.future` indexes are ignored.

**Reconstruction is still a snapshot, not the authoritative work list.** It does not
inspect file contents or discover changes newer than Backblaze's finalized indexes.
A subsequently deleted file can appear, and new changes can be absent until the next
index is finalized. Analysis and index timestamps, selected-file counts, and the
difference from reported remaining files are displayed so discrepancies are visible.
Old unfiltered analysis results are invalidated; the upload-history cache is reused.

Unreadable or unsupported records, missing selected-drive indexes, or source files
changing during analysis produce an explicit error and preserve the previous
completed candidate snapshot. A completed upload-history indexing pass is
checkpointed before file-scan comparison, so that work can be reused even if the
later comparison is cancelled or fails. Retry after Backblaze finishes its scan
or upload activity.
Analysis never runs automatically on the refresh timer.

## Debugging

If you're having issues with the application not finding files, run the debug script:

```bash
python debug_backblaze.py
```

This will show you:
- Backblaze installation locations
- Available data directories and files
- Service status
- What files the application can access

## Troubleshooting

### Application shows "Unknown" status
- Ensure Backblaze is installed and running
- Check that the Backblaze data directory exists at `C:\ProgramData\Backblaze`
- Run the application as Administrator if permission issues occur

### No paths shown
- Check the source description: an empty or unavailable sample does not mean the backlog is empty
- Check **Backblaze work list** first; if unavailable, choose **Reconstruct backlog** for a filtered snapshot
- Run `debug_backblaze.py` to see what Backblaze files are available on your system
- Check Backblaze permissions
- Verify Backblaze is actively backing up files
- Check report ages; Backblaze may not have regenerated the sample yet

### Status not updating
- Ensure "Auto-refresh" checkbox is enabled
- Click "Refresh Now" to manually update
- Check that Backblaze service is running

## Limitations

- **Windows Only**: Currently designed for Windows systems
- **Read-Only**: This is a monitoring tool only - it cannot control Backblaze
- **File Access**: Requires read access to Backblaze data directories
- **Accuracy**: Status information depends on Backblaze's internal file structure, which may vary by version

## Creating a Standalone Executable

To create a standalone `.exe` file that doesn't require Python installation:

1. Install PyInstaller:
```bash
pip install pyinstaller
```

2. Create the executable:
```bash
pyinstaller --onefile --windowed --name "Backblaze Status Monitor" bzstatus_gui.py
```

3. Find the executable in the `dist` folder

## Tests

Run `python -m unittest -v test_backlog` on Windows with tkinter available. Tests use
temporary Backblaze fixtures and hidden Tk windows; they do not scan or change the
installed Backblaze client's data.

## Future Enhancements

Potential features for future versions:
- Support for macOS and Linux
- Ability to pause/resume backups
- Historical backup statistics
- System tray integration
- Notifications for completed backups
- Detailed backup logs viewer

## License

This project is provided as-is for personal use.

## Contributing

Contributions, issues, and feature requests are welcome!

## Author

Created for monitoring Backblaze backup status

## Disclaimer

This is an unofficial tool and is not affiliated with or endorsed by Backblaze, Inc. Use at your own risk.
