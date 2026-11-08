"""
Backblaze Status GUI
A simple GUI application to monitor Backblaze backup status
"""

import os
import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import ttk

from backblaze_client import BackblazeClient
from backlog_analysis import AnalysisCancelled, BacklogAnalyzer


class BackblazeStatusGUI:
    MAX_DISPLAY_ROWS = 2000

    def __init__(self, root, debug=False):
        self.root = root
        self.debug = debug
        self.root.title("Backblaze Backup Status Monitor")
        self.root.geometry("1050x850")

        self.bz_client = BackblazeClient()
        self.refresh_interval = 10000  # 10 seconds
        self.size_fetch_active = False  # Track if size fetching is active
        self.file_size_cache = {}  # Cache file sizes by path
        self._report_signature = None
        self._refresh_after = None
        self._refresh_active = False
        self._events = queue.Queue()
        self._analysis_cancel = threading.Event()
        self._analysis_active = False
        self._analysis_result = None
        self._sample_files = []
        self._sample_report = {}
        self._work_files = []
        self._work_report = {}
        self._sort_column = None
        self._sort_reverse = False
        self._all_files = []  # Selected source; the tree shows a filtered view.
        self._last_status_info = {}
        self._testimony = {}  # Backblaze's own backlog totals (see parse_host_testimony)
        self._tree_paths = {}
        self._page = 0
        self._selected_source = None
        self._query_generation = 0
        self._query_active = False
        self._query_after = None
        self._analyzer = BacklogAnalyzer(self.bz_client.bz_data_path) if self.bz_client.bz_data_path else None

        self.setup_ui()
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self._poll_after = self.root.after(100, self._poll_events)
        threading.Thread(target=self._load_cached_worker, daemon=True).start()
        self.update_status()

    def setup_ui(self):
        """Setup the user interface"""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(2, weight=1)

        # Status Section
        status_frame = ttk.LabelFrame(main_frame, text="Current Status", padding="10")
        status_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N), pady=(0, 10))
        status_frame.columnconfigure(1, weight=1)

        # Status labels
        ttk.Label(status_frame, text="Client Status:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.status_label = ttk.Label(status_frame, text="Unknown", font=('Arial', 10, 'bold'))
        self.status_label.grid(row=0, column=1, sticky=tk.W, pady=2)

        ttk.Label(status_frame, text="Activity:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.activity_label = ttk.Label(status_frame, text="None", foreground="blue")
        self.activity_label.grid(row=1, column=1, sticky=tk.W, pady=2)

        ttk.Label(status_frame, text="Current File:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.current_file_label = ttk.Label(status_frame, text="None", wraplength=600, justify=tk.LEFT)
        self.current_file_label.grid(row=2, column=1, sticky=tk.W, pady=2)

        ttk.Label(status_frame, text="Progress:").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.progress_label = ttk.Label(status_frame, text="0%")
        self.progress_label.grid(row=3, column=1, sticky=tk.W, pady=2)

        ttk.Label(status_frame, text="Total Pending:").grid(row=4, column=0, sticky=tk.W, pady=2)
        self.pending_label = ttk.Label(status_frame, text="0 files")
        self.pending_label.grid(row=4, column=1, sticky=tk.W, pady=2)

        ttk.Label(status_frame, text="App Refreshed:").grid(row=5, column=0, sticky=tk.W, pady=2)
        self.last_update_label = ttk.Label(status_frame, text="Never")
        self.last_update_label.grid(row=5, column=1, sticky=tk.W, pady=2)

        ttk.Label(status_frame, text="Backblaze Reports:").grid(row=6, column=0, sticky=tk.NW, pady=2)
        self.report_age_label = ttk.Label(status_frame, text="Unavailable", wraplength=800, justify=tk.LEFT)
        self.report_age_label.grid(row=6, column=1, sticky=tk.W, pady=2)

        self.volume_tree = ttk.Treeview(status_frame, columns=('drive', 'files', 'bytes', 'analyzed'),
                                        show='headings', height=4, selectmode='none')
        for column, title, width in [('drive', 'Drive', 160), ('files', 'Remaining files', 180),
                                      ('bytes', 'Remaining size', 180),
                                      ('analyzed', 'Filtered snapshot files', 180)]:
            self.volume_tree.heading(column, text=title)
            self.volume_tree.column(column, width=width)
        self.volume_tree.grid(row=7, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(6, 0))

        # Control buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))

        self.refresh_button = ttk.Button(button_frame, text="Refresh Now", command=self.manual_refresh)
        self.refresh_button.pack(side=tk.LEFT, padx=5)

        self.auto_refresh_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(button_frame, text="Auto-refresh",
                       variable=self.auto_refresh_var).pack(side=tk.LEFT, padx=5)

        # Refresh interval selector
        ttk.Label(button_frame, text="Interval:").pack(side=tk.LEFT, padx=(10, 2))
        self.interval_var = tk.StringVar(value="10s")
        interval_combo = ttk.Combobox(button_frame, textvariable=self.interval_var,
                                     values=["5s", "10s", "30s", "1m", "5m", "10m"],
                                     width=8, state="readonly")
        interval_combo.pack(side=tk.LEFT, padx=2)
        interval_combo.bind("<<ComboboxSelected>>", self.on_interval_changed)

        # File-watch mode
        self.file_watch_mode = tk.BooleanVar(value=True)
        ttk.Checkbutton(button_frame, text="Only on file change",
                       variable=self.file_watch_mode).pack(side=tk.LEFT, padx=5)

        # Files list section
        files_frame = ttk.LabelFrame(main_frame, text="Backup Work List and Diagnostics", padding="10")
        files_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        files_frame.columnconfigure(0, weight=1)
        files_frame.rowconfigure(4, weight=1)

        source_frame = ttk.Frame(files_frame)
        source_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 5))
        ttk.Label(source_frame, text="Show:").pack(side=tk.LEFT, padx=(0, 5))
        self.source_var = tk.StringVar(value="Backblaze work list")
        source_combo = ttk.Combobox(source_frame, textvariable=self.source_var, state='readonly',
                                    values=["Backblaze work list", "Backblaze sample", "Reconstructed candidates"], width=28)
        source_combo.pack(side=tk.LEFT)
        source_combo.bind('<<ComboboxSelected>>', self._select_source)
        self.analyze_button = ttk.Button(source_frame, text="Reconstruct backlog",
                                         command=self.start_analysis, state='disabled')
        self.analyze_button.pack(side=tk.LEFT, padx=(15, 5))
        self.cancel_button = ttk.Button(source_frame, text="Cancel analysis",
                                        command=self.cancel_analysis, state='disabled')
        self.cancel_button.pack(side=tk.LEFT, padx=5)
        self.analysis_progress = ttk.Progressbar(source_frame, mode='indeterminate', length=80)
        self.analysis_progress.pack(side=tk.LEFT, padx=5)
        self.source_label = ttk.Label(files_frame, text="", wraplength=980, justify=tk.LEFT)
        self.source_label.grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(0, 4))
        self.analysis_label = ttk.Label(files_frame, text="Loading cached analysis...", wraplength=980,
                                        justify=tk.LEFT)
        self.analysis_label.grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))

        # Search / filter box
        search_frame = ttk.Frame(files_frame)
        search_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 5))
        search_frame.columnconfigure(1, weight=1)

        ttk.Label(search_frame, text="Search:").grid(row=0, column=0, padx=(0, 5))
        self.search_var = tk.StringVar()
        self.search_var.trace_add('write', self._on_search_changed)
        self.search_entry = ttk.Entry(search_frame, textvariable=self.search_var)
        self.search_entry.grid(row=0, column=1, sticky=(tk.W, tk.E))
        self.search_entry.bind('<Escape>', lambda e: self.search_var.set(''))
        ttk.Button(search_frame, text="Clear", width=6,
                   command=lambda: self.search_var.set('')).grid(row=0, column=2, padx=(5, 0))
        self.filter_label = ttk.Label(search_frame, text="", foreground="gray")
        self.filter_label.grid(row=0, column=3, padx=(8, 0))

        # Ctrl+F from anywhere jumps to the search box
        self.root.bind('<Control-f>', lambda e: (self.search_entry.focus_set(),
                                                 self.search_entry.select_range(0, tk.END)))

        # Create Treeview for files
        columns = ('filename', 'size', 'status')
        self.tree = ttk.Treeview(files_frame, columns=columns, show='headings', height=15)

        self.tree.heading('filename', text='File Path', command=lambda: self._sort_tree('filename'))
        self.tree.heading('size', text='Size', command=lambda: self._sort_tree('size'))
        self.tree.heading('status', text='Status', command=lambda: self._sort_tree('status'))

        self.tree.column('filename', width=500)
        self.tree.column('size', width=100)
        self.tree.column('status', width=150)

        # Scrollbars
        vsb = ttk.Scrollbar(files_frame, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(files_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.tree.grid(row=4, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        vsb.grid(row=4, column=1, sticky=(tk.N, tk.S))
        hsb.grid(row=5, column=0, sticky=(tk.W, tk.E))

        page_frame = ttk.Frame(files_frame)
        page_frame.grid(row=6, column=0, columnspan=2, sticky=tk.W, pady=(5, 0))
        self.previous_page_button = ttk.Button(page_frame, text="Previous page", state='disabled',
                                               command=lambda: self._change_page(-1))
        self.previous_page_button.pack(side=tk.LEFT)
        self.next_page_button = ttk.Button(page_frame, text="Next page", state='disabled',
                                           command=lambda: self._change_page(1))
        self.next_page_button.pack(side=tk.LEFT, padx=5)
        self.page_label = ttk.Label(page_frame, text="")
        self.page_label.pack(side=tk.LEFT, padx=5)

        # Copy support
        self.tree.bind('<Control-c>', lambda e: self._copy_selected_paths())
        self._context_menu = tk.Menu(self.tree, tearoff=0)
        self._context_menu.add_command(label="Copy path(s)", command=self._copy_selected_paths)
        self.tree.bind('<Button-3>', self._show_context_menu)

        # Status bar
        self.status_bar = ttk.Label(main_frame, text="Ready", relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(5, 0))

    def format_size(self, size_bytes):
        """Format file size in human-readable format"""
        if size_bytes is None:
            return "Unknown"

        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size_bytes < 1024.0:
                fmt = ".0f" if unit in ('B', 'KB') else ".2f"
                return f"{size_bytes:{fmt}} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.2f} PB"

    def on_interval_changed(self, event=None):
        """Handle refresh interval change"""
        interval_str = self.interval_var.get()
        # Parse interval string
        if interval_str.endswith('s'):
            seconds = int(interval_str[:-1])
        elif interval_str.endswith('m'):
            seconds = int(interval_str[:-1]) * 60
        else:
            seconds = 10  # Default

        self.refresh_interval = seconds * 1000  # Convert to milliseconds

    def should_refresh(self):
        """Check if we should refresh based on file-watch mode"""
        if not self.file_watch_mode.get():
            return True  # Normal auto-refresh mode

        bzlist_path = os.path.join(
            self.bz_client.bz_data_path or 'C:\\ProgramData\\Backblaze',
            'bzdata', 'bzreports', 'bzlist_filesremaining.txt'
        )

        try:
            stat = os.stat(bzlist_path)
            signature = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return True  # Fetch again so missing/inaccessible reports remain explicit.
        changed = signature != self._report_signature
        self._report_signature = signature
        return changed

    def _schedule_refresh(self):
        if self._refresh_after is not None:
            self.root.after_cancel(self._refresh_after)
        self._refresh_after = self.root.after(self.refresh_interval, self.update_status)

    def update_status(self, force=False):
        """Update the status display"""
        if self._refresh_after is not None:
            self.root.after_cancel(self._refresh_after)
            self._refresh_after = None
        if self._refresh_active:
            return
        if not force and not self.auto_refresh_var.get():
            self._schedule_refresh()
            return

        # In file-watch mode, status always refreshes; only the file list is gated
        full_refresh = force or self.should_refresh()

        self._refresh_active = True
        self.status_bar.config(text="Updating...")
        self.refresh_button.config(state='disabled')

        # Run update in separate thread to avoid blocking UI
        thread = threading.Thread(target=self.fetch_and_update, args=(full_refresh,), daemon=True)
        thread.start()

    def fetch_and_update(self, full_refresh=True):
        """Fetch data from Backblaze and update UI"""
        try:
            # Always fetch status and totals; only fetch file list on full refresh
            status_info = self.bz_client.get_status()
            testimony = self.bz_client.parse_host_testimony()
            pending_files = self.bz_client.get_pending_files() if full_refresh else None
            work_queue = self.bz_client.get_work_queue(testimony)

            self._events.put(('refresh', (status_info, pending_files, testimony,
                                          dict(self.bz_client.pending_report), work_queue)))

        except Exception as e:
            self._events.put(('refresh_error', str(e)))

    def update_ui(self, status_info, pending_files, testimony=None, sample_report=None, work_queue=None):
        """Update UI elements with fetched data"""
        try:
            upload_changed = any(
                self._last_status_info.get(key) != status_info.get(key)
                for key in ('current_file', 'current_file_name')
            )
            self._testimony = testimony or {}
            self._last_status_info = status_info
            if sample_report is not None:
                self._sample_report = sample_report
            if pending_files is not None:
                self._sample_files = pending_files
            if work_queue is not None:
                self._work_files = (work_queue['files'] if work_queue.get('active') else [
                    dict(entry, status='Saved snapshot (not live)') for entry in work_queue['files']
                ])
                self._work_report = work_queue
            if self.debug:
                print(f"[DEBUG UI] Received status_info: {status_info}")

            # Update status labels
            client_status = status_info.get('status', 'Unknown')
            self.status_label.config(text=client_status.replace('_', ' '))

            # Color code the status (normalize underscores so e.g. 'not_running' == 'not running')
            status_norm = client_status.lower().replace('_', ' ')
            if status_norm in ['running', 'backing up', 'transmitting', 'uploading part']:
                self.status_label.config(foreground='green')
            elif status_norm.startswith('paused') or status_norm in ['preparing', 'preparing large file']:
                self.status_label.config(foreground='orange')
            elif status_norm in ['not running'] or status_norm.startswith('error'):
                self.status_label.config(foreground='red')
            else:
                # idle, sleeping, throttled, unknown, etc. — service is up, just not actively uploading
                self.status_label.config(foreground='gray')

            # Update activity label (shows the current file name from overviewstatus)
            current_file_name = status_info.get('current_file_name', '')
            if self.debug:
                print(f"[DEBUG UI] current_file_name: '{current_file_name}'")
            if status_info.get('paused'):
                self.activity_label.config(text=self._format_pause_activity(status_info))
            elif current_file_name:
                self.activity_label.config(text=current_file_name)
            else:
                self.activity_label.config(text='None')

            # Update current file (shows full path)
            current_file = status_info.get('current_file', 'None')
            if self.debug:
                print(f"[DEBUG UI] current_file: '{current_file}'")
            if current_file and current_file != 'none':
                self.current_file_label.config(text=current_file)
            else:
                self.current_file_label.config(text='None')

            # Update progress
            progress = status_info.get('progress', 0)
            self.progress_label.config(text=f"{progress}%")

            # Update last updated time
            self.last_update_label.config(text=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

            self._update_reports()
            self._select_source(rebuild=upload_changed)
            errors = [report['error'] for report in (self._testimony, self._sample_report, self._work_report)
                      if report.get('error')]
            if errors:
                self.show_error(' | '.join(errors))
            else:
                self.status_bar.config(text=f"Reports checked at {datetime.now().strftime('%H:%M:%S')}")
            if pending_files:
                self.fetch_file_sizes_async(pending_files)

        except Exception as e:
            self.show_error(f"Error updating UI: {str(e)}")
        finally:
            self.refresh_button.config(state='normal')
            self._refresh_active = False
            self._schedule_refresh()

    @staticmethod
    def _format_as_of(timestamp):
        if timestamp is None:
            return 'unavailable'
        age = max(0, int(time.time() - timestamp))
        if age >= 86400:
            elapsed = f'{age // 86400}d {(age % 86400) // 3600}h'
        elif age >= 3600:
            elapsed = f'{age // 3600}h {(age % 3600) // 60}m'
        elif age >= 60:
            elapsed = f'{age // 60}m'
        else:
            elapsed = f'{age}s'
        return f"{datetime.fromtimestamp(timestamp):%Y-%m-%d %H:%M:%S} ({elapsed} ago)"

    def _update_reports(self):
        totals = self._format_as_of(self._testimony.get('as_of'))
        sample = self._format_as_of(self._sample_report.get('as_of'))
        errors = [r['error'] for r in (self._testimony, self._sample_report) if r.get('error')]
        text = f"Totals: {totals} | {self._testimony.get('source', 'source unavailable')}\nPath sample: {sample}"
        if errors:
            text += '\n' + ' | '.join(errors)
        self.report_age_label.config(text=text, foreground='red' if errors else '')
        self.volume_tree.delete(*self.volume_tree.get_children())
        for volume in self._testimony.get('volumes', []):
            if volume['included']:
                analyzed = next((drive for drive in (self._analysis_result or {}).get('per_drive', [])
                                 if drive['drive'] == volume['drive']), None)
                self.volume_tree.insert('', tk.END, values=(
                    volume['drive'], f"{volume['remaining_files']:,}",
                    self.format_size(volume['remaining_bytes']),
                    f"{analyzed['candidate_files']:,}" if analyzed else '-'))

    def _select_source(self, event=None, rebuild=True):
        previous_files = self._all_files
        if self._selected_source != self.source_var.get():
            self._page = 0
            self._selected_source = self.source_var.get()
            self.tree.delete(*self.tree.get_children())
            self._tree_paths.clear()
        if self.source_var.get() == 'Reconstructed candidates':
            self._all_files = []
            if self._analysis_result:
                result = self._analysis_result
                text = (f"Exclusion-filtered snapshot: {result['candidate_count']:,} candidates "
                        f"({self.format_size(result['candidate_bytes'])}); analyzed "
                        f"{self._format_as_of(result['as_of'])}.\n"
                        f"Oldest finalized scan: {self._format_as_of(result['scan_oldest'])}. "
                        f"Applied installed rules and user exclusions; "
                        f"{sum(result.get('excluded_files', {}).values()):,} indexed files excluded. "
                        "Not a live queue: newer changes may differ.")
                reported = self._testimony.get('remaining_files')
                if reported is not None:
                    text += (f"\nBackblaze reports {reported:,} remaining; snapshot difference "
                             f"{result['candidate_count'] - reported:+,}.")
                reported_selected = self._testimony.get('selected_files')
                if reported_selected is not None and result.get('selected_files') is not None:
                    text += (f" Selected-file check: {result['selected_files']:,} reconstructed vs "
                             f"{reported_selected:,} reported.")
            else:
                text = ('No exclusion-filtered snapshot yet. Choose Reconstruct backlog to build one. '
                        'Old unfiltered results are no longer shown.')
        elif self.source_var.get() == 'Backblaze work list':
            self._all_files = self._work_files
            report = self._work_report
            if report.get('cleared_as_of') is not None:
                text = ("No files queued: Backblaze's newer local scheduler report confirms "
                        "0 files remaining.\n"
                        f"Reported {self._format_as_of(report['cleared_as_of'])}; "
                        "the saved work-list snapshot has been retired.")
            elif report.get('as_of') is not None:
                title = ("Backblaze's full work list" if report.get('active')
                         else 'Saved Backblaze work-list snapshot (not live)')
                text = (f"{title}: {len(self._work_files):,} files "
                        f"({self.format_size(report.get('queued_bytes'))}). Exclusions already applied by Backblaze.\n"
                        f"Generated {self._format_as_of(report['as_of'])}; "
                        f"{report.get('completed_files', 0):,} completed entries removed using this batch's upload log.")
                if not report.get('active'):
                    text += '\nSaved snapshot only: the active work-list file is no longer present.'
            else:
                text = ('No complete Backblaze work list is currently available. It appears during backup cycles. '
                        'Use the reported sample or run an exclusion-filtered reconstruction meanwhile.')
            if report.get('error'):
                text += '\n' + report['error']
        else:
            self._all_files = self._sample_files
            capped = 'truncated by Backblaze' if self._sample_report.get('truncated') else 'not guaranteed complete'
            text = (f"Backblaze report sample: {len(self._sample_files):,} paths ({capped}). "
                    f"Written {self._format_as_of(self._sample_report.get('as_of'))}. "
                    "Search covers only this sample, not the entire backlog.")
        self.source_label.config(text=text)
        if rebuild or previous_files != self._all_files:
            self._populate_tree()
        self._update_pending_label()

    def _load_cached_worker(self):
        try:
            result = self._analyzer.load_cached(include_files=False) if self._analyzer else None
            self._events.put(('cache_loaded', result))
        except Exception as exc:
            self._events.put(('cache_error', str(exc)))

    def start_analysis(self):
        if self._analysis_active or not self._analyzer:
            return
        self._analysis_active = True
        self._analysis_cancel.clear()
        self.analyze_button.config(state='disabled')
        self.cancel_button.config(state='normal')
        self.analysis_progress.start()
        self.analysis_label.config(text="Analyzing local indexes; the first run may read many GB. Backblaze data is read-only.",
                                   foreground='')
        threading.Thread(target=self._analysis_worker, daemon=True).start()

    def cancel_analysis(self):
        self._analysis_cancel.set()
        self.cancel_button.config(state='disabled')
        self.analysis_label.config(text="Cancelling analysis; previous snapshot will be kept...")

    def _analysis_worker(self):
        last_progress = 0

        def progress(text):
            nonlocal last_progress
            now = time.monotonic()
            if now - last_progress >= 0.25:
                self._events.put(('analysis_progress', text))
                last_progress = now

        try:
            testimony = self.bz_client.parse_host_testimony()
            if testimony.get('error'):
                raise ValueError(testimony['error'])
            result = self._analyzer.analyze(testimony.get('volumes', []), progress, self._analysis_cancel,
                                            include_files=False)
            self._events.put(('analysis_done', result))
        except AnalysisCancelled as exc:
            self._events.put(('analysis_cancelled', str(exc)))
        except Exception as exc:
            self._events.put(('analysis_error', str(exc)))

    def _poll_events(self):
        for _ in range(100):
            try:
                kind, value = self._events.get_nowait()
            except queue.Empty:
                break
            if kind == 'refresh':
                self.update_ui(*value)
            elif kind == 'refresh_error':
                self.show_error(value)
                self.refresh_button.config(state='normal')
                self._refresh_active = False
                self._schedule_refresh()
            elif kind == 'size':
                self._update_file_size_in_tree(*value)
            elif kind in ('candidate_page', 'candidate_error'):
                self._query_active = False
                generation, result = value
                if self.source_var.get() != 'Reconstructed candidates':
                    continue
                if generation != self._query_generation:
                    self._start_candidate_query()
                    continue
                if kind == 'candidate_error':
                    self.page_label.config(text=f'Cannot load candidates: {result}')
                    self.previous_page_button.config(state='disabled')
                    self.next_page_button.config(state='disabled')
                else:
                    self._analysis_result = result['summary']
                    self._page = result['page']
                    self._select_source(rebuild=False)
                    self._render_matches(result['files'], result['summary']['candidate_count'],
                                         result['matches'])
            elif kind in ('cache_loaded', 'cache_error'):
                self.analyze_button.config(state='normal' if self._analyzer else 'disabled')
                if kind == 'cache_error':
                    self.analysis_label.config(text=f'Cannot load cached analysis: {value}', foreground='red')
                else:
                    self._analysis_result = value
                    text = (f"Cached snapshot available: {value['candidate_count']:,} candidates. "
                            "Select Reconstructed candidates to inspect; Reconstruct backlog updates the cache."
                            if value else "Run analysis for an exclusion-filtered snapshot; existing upload history is reused.")
                    self.analysis_label.config(text=text)
                    self._select_source()
            elif kind == 'analysis_progress':
                if not self._analysis_cancel.is_set():
                    self.analysis_label.config(text=value)
            elif kind in ('analysis_done', 'analysis_cancelled', 'analysis_error'):
                self._analysis_active = False
                self.analysis_progress.stop()
                self.analyze_button.config(state='normal')
                self.cancel_button.config(state='disabled')
                if kind == 'analysis_done':
                    self._analysis_result = value
                    self._update_reports()
                    self.source_var.set('Reconstructed candidates')
                    self.analysis_label.config(
                        text=f"Analysis saved locally. {value['scanned_files']:,} indexed files compared; "
                             f"{self.format_size(value['history_bytes_read'])} of history read.",
                        foreground='')
                    self._select_source()
                else:
                    prefix = 'Analysis failed: ' if kind == 'analysis_error' else ''
                    self.analysis_label.config(text=prefix + value,
                                               foreground='red' if kind == 'analysis_error' else '')
        self._poll_after = self.root.after(100, self._poll_events)

    def close(self):
        self._analysis_cancel.set()
        self.analysis_progress.stop()
        self.root.after_cancel(self._poll_after)
        if self._refresh_after is not None:
            self.root.after_cancel(self._refresh_after)
        if self._query_after is not None:
            self.root.after_cancel(self._query_after)
        self.root.destroy()

    def _format_pause_activity(self, status_info):
        """Describe an active pause: when it lifts and how long that is from now"""
        until_millis = status_info.get('pause_until_millis') or 0
        if not until_millis:
            return 'Paused'

        remaining_s = until_millis / 1000.0 - time.time()
        resumes_at = datetime.fromtimestamp(until_millis / 1000.0).strftime('%H:%M:%S')

        if remaining_s <= 0:
            return f'Pause expired at {resumes_at}'

        minutes = int(remaining_s // 60)
        if minutes >= 60:
            left = f'{minutes // 60}h {minutes % 60}m'
        else:
            left = f'{minutes}m'

        text = f'Resumes at {resumes_at} ({left} left)'
        # 'action_pause_backup' is the plain user-pressed-pause case; anything else is
        # worth surfacing verbatim since we haven't seen the full vocabulary
        reason = status_info.get('pause_reason', '')
        if reason and reason != 'action_pause_backup':
            text += f' — {reason}'
        return text

    def _populate_tree(self):
        """Rebuild the tree from self._all_files, honouring the current search filter"""
        if self.source_var.get() == 'Reconstructed candidates' and self._analysis_result:
            self._query_generation += 1
            if self._query_after is not None:
                self.root.after_cancel(self._query_after)
            self._query_after = self.root.after(250, self._start_candidate_query)
            self.page_label.config(text='Loading candidate paths...')
            return

        # Every whitespace-separated term must appear in the path (case-insensitive)
        terms = self.search_var.get().lower().split()
        matches = [f for f in self._all_files if all(term in f['path'].lower() for term in terms)]
        if self._sort_column:
            def sort_key(file_info):
                path = file_info['path']
                if self._sort_column == 'size':
                    size = file_info.get('size')
                    return size if size is not None else self.file_size_cache.get(path, -1)
                return (path if self._sort_column == 'filename' else file_info.get('status', '')).lower()
            matches.sort(key=sort_key, reverse=self._sort_reverse)

        self._render_matches(matches, len(self._all_files))

    def _start_candidate_query(self):
        if self._query_after is not None:
            self.root.after_cancel(self._query_after)
            self._query_after = None
        if self._query_active or self.source_var.get() != 'Reconstructed candidates':
            return
        self._query_active = True
        generation = self._query_generation
        args = (tuple(self.search_var.get().lower().split()), self._sort_column,
                self._sort_reverse, self._page, self.MAX_DISPLAY_ROWS)
        threading.Thread(target=self._candidate_query_worker, args=(generation, args), daemon=True).start()

    def _candidate_query_worker(self, generation, args):
        try:
            result = self._analyzer.query_candidates(*args)
            self._events.put(('candidate_page', (generation, result)))
        except Exception as exc:
            self._events.put(('candidate_error', (generation, str(exc))))

    def _render_matches(self, matches, total, match_count=None):
        paged = match_count is not None
        count = match_count if paged else len(matches)
        current_uploading_file = self._last_status_info.get('current_file')
        current_file_name = self._last_status_info.get('current_file_name', '')
        self.tree.delete(*self.tree.get_children())
        self._tree_paths.clear()

        pages = (count + self.MAX_DISPLAY_ROWS - 1) // self.MAX_DISPLAY_ROWS
        self._page = min(max(0, self._page), max(0, pages - 1))
        start = self._page * self.MAX_DISPLAY_ROWS
        end = min(start + self.MAX_DISPLAY_ROWS, count)
        self.previous_page_button.config(state='normal' if self._page else 'disabled')
        self.next_page_button.config(state='normal' if self._page + 1 < pages else 'disabled')
        self.page_label.config(text=f"Page {self._page + 1} of {pages} | Rows {start + 1:,}-{end:,} of {count:,}"
                               if count else 'No matching paths')

        for file_info in (matches if paged else matches[start:end]):
            filename = file_info['path']
            # Use cached size if available, otherwise use what we have
            cached_size = self.file_size_cache.get(filename)
            current_size = file_info.get('size')

            # Prefer cached size if current is None; cache the file_info size if present
            if current_size is not None and self.source_var.get() == 'Backblaze sample':
                self.file_size_cache[filename] = current_size
            display_size = current_size if current_size is not None else cached_size
            size_str = self.format_size(display_size)

            file_status = file_info.get('status', 'Pending')

            # Update status if this file is currently being uploaded
            if current_uploading_file and filename == current_uploading_file:
                # Determine more specific status based on current activity
                if current_file_name.startswith('Part '):
                    file_status = f'⬆ {current_file_name}'
                elif current_file_name.startswith('Preparing '):
                    file_status = '📝 Preparing for upload'
                else:
                    file_status = '⬆ Uploading now'

            item = self.tree.insert('', tk.END, values=(filename, size_str, file_status))
            self._tree_paths[filename] = item

        if not total:
            self.tree.insert('', tk.END, values=('No paths available in this source; see source details above', '-', 'N/A'))
            self.filter_label.config(text="")
        elif not count:
            self.tree.insert('', tk.END, values=(f'No files match "{self.search_var.get()}"', '-', 'N/A'))
            self.filter_label.config(text=f"0 of {total}")
        elif self.search_var.get().strip():
            self.filter_label.config(text=f"{count:,} of {total:,}")
        else:
            self.filter_label.config(text="")

        self._update_pending_label()

    def _on_search_changed(self, *_):
        self._page = 0
        self._populate_tree()

    def _change_page(self, delta):
        self._page += delta
        self._populate_tree()

    def manual_refresh(self):
        """Manually trigger a refresh"""
        self.update_status(force=True)
        if self.source_var.get() == 'Reconstructed candidates' and self._analysis_result:
            self._populate_tree()

    def fetch_file_sizes_async(self, pending_files):
        """Fetch file sizes asynchronously in background thread"""
        if self.size_fetch_active:
            return  # Already fetching sizes

        self.size_fetch_active = True
        thread = threading.Thread(target=self._fetch_sizes_worker, args=(pending_files,), daemon=True)
        thread.start()

    def _fetch_sizes_worker(self, pending_files):
        """Worker thread to fetch file sizes"""
        try:
            for i, file_info in enumerate(pending_files):
                file_path = file_info.get('path')
                if file_path:
                    # Check if we need to fetch (no size or not in cache)
                    if file_info.get('size') is None:
                        try:
                            if os.path.exists(file_path):
                                size = os.path.getsize(file_path)
                                self._events.put(('size', (file_path, size)))
                        except:
                            # If we can't get size, just skip it
                            pass
        finally:
            self.size_fetch_active = False

    def _update_file_size_in_tree(self, file_path, size_bytes):
        """Update the size column for the tree item matching file_path"""
        self.file_size_cache[file_path] = size_bytes
        if self.source_var.get() == 'Backblaze sample':
            item_id = self._tree_paths.get(file_path)
            if item_id:
                self.tree.set(item_id, 'size', self.format_size(size_bytes))
            self._apply_sort()

    def _update_pending_label(self):
        """Update the Total Pending label with the real backlog size

        Only Backblaze's totals are authoritative; neither source's row count replaces them.
        """
        remaining = self._testimony.get('remaining_files')

        if remaining is not None:
            total_bytes = self._testimony.get('remaining_bytes')
            text = f"{remaining:,} files ({self.format_size(total_bytes)})"
            self.pending_label.config(text=text)
            return

        self.pending_label.config(text=f"Unavailable (report sample contains {len(self._sample_files):,} paths)")

    def _sort_tree(self, col):
        """Sort the file list by the given column, toggling direction on repeated clicks"""
        self._page = 0
        if self._sort_column == col:
            self._sort_reverse = not self._sort_reverse
        else:
            self._sort_column = col
            self._sort_reverse = False

        col_labels = {'filename': 'File Path', 'size': 'Size', 'status': 'Status'}
        for c, label in col_labels.items():
            if c == col:
                arrow = ' ▼' if self._sort_reverse else ' ▲'
                self.tree.heading(c, text=label + arrow)
            else:
                self.tree.heading(c, text=label)

        self._populate_tree()

    def _apply_sort(self):
        """Re-apply the current sort order to the tree"""
        if self._sort_column is None:
            return

        col = self._sort_column
        items = list(self.tree.get_children(''))

        if col == 'size':
            def size_key(k):
                filename = self.tree.set(k, 'filename')
                return self.file_size_cache.get(filename, -1)
            items.sort(key=size_key, reverse=self._sort_reverse)
        else:
            items.sort(key=lambda k: self.tree.set(k, col).lower(), reverse=self._sort_reverse)

        for index, k in enumerate(items):
            self.tree.move(k, '', index)

    def _copy_selected_paths(self):
        """Copy the file paths of selected rows to the clipboard"""
        selected = self.tree.selection()
        if not selected:
            return
        paths = [self.tree.set(item, 'filename') for item in selected]
        text = '\n'.join(paths)
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status_bar.config(text=f"Copied {len(paths)} path(s) to clipboard")

    def _show_context_menu(self, event):
        """Show right-click context menu on the tree"""
        # Select the row under the cursor if not already selected
        item = self.tree.identify_row(event.y)
        if item and item not in self.tree.selection():
            self.tree.selection_set(item)
        if self.tree.selection():
            self._context_menu.tk_popup(event.x_root, event.y_root)

    def show_error(self, error_msg):
        """Show error message"""
        self.status_bar.config(text=f"Error: {error_msg}")


def main():
    import sys
    debug = '--debug' in sys.argv

    # Set debug mode for BackblazeClient
    BackblazeClient.debug_mode = debug

    root = tk.Tk()
    app = BackblazeStatusGUI(root, debug=debug)
    root.mainloop()


if __name__ == "__main__":
    main()
