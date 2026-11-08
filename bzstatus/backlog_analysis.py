"""Read-only reconstruction of backlog candidates from Backblaze's local indexes."""

import hashlib
import itertools
import json
import ntpath
import os
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from backup_selection import BackupSelection


class AnalysisCancelled(Exception):
    pass


def scan_indexes(data_path):
    directory = Path(data_path) / 'bzdata' / 'bzfilelists'
    return {
        match.group(1): (path, match.group(2).upper() + ':')
        for path in directory.glob('*_filelist.dat')
        if (match := re.fullmatch(r'(v[0-9a-f]+)_([a-z])_+filelist\.dat', path.name, re.I))
    }


def path_key(path):
    # Keep path case: Windows can have case-sensitive directories.
    path = ntpath.normpath(path)
    drive, tail = ntpath.splitdrive(path)
    return drive.upper() + tail


def mtime_key(raw):
    value = int(raw, 16)
    if not 0 <= value < 2**64:
        raise ValueError('modification time is not a 64-bit value')
    # Backblaze can encode pre-epoch dates as unsigned two's-complement values.
    return value - 2**64 if value >= 2**63 else value


class BacklogAnalyzer:
    """Cache full-file upload acknowledgements, then compare finalized scan indexes."""

    SCHEMA_VERSION = 1
    BATCH_SIZE = 10000

    def __init__(self, data_path, cache_path=None):
        if not data_path:
            raise ValueError('Backblaze data directory was not found.')
        self.data_path = Path(data_path)
        if cache_path is None:
            cache_dir = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'bzstatus'
            identity = hashlib.sha256(str(self.data_path.resolve()).encode('utf-8')).hexdigest()[:16]
            cache_path = cache_dir / f'backlog-{identity}.sqlite3'
        self.cache_path = Path(cache_path)

    @staticmethod
    def _check_cancel(cancel):
        if cancel is not None and cancel.is_set():
            raise AnalysisCancelled('Backlog analysis cancelled; previous results were kept.')

    def _connect(self):
        db = sqlite3.connect(str(self.cache_path), timeout=1)
        try:
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0, self.SCHEMA_VERSION):
                raise ValueError(f'Unsupported backlog cache version: {version}')
            db.execute('PRAGMA journal_mode = WAL')
            db.executescript("""
                CREATE TABLE IF NOT EXISTS uploaded (
                    path TEXT PRIMARY KEY, mtime INTEGER, size INTEGER,
                    available INTEGER NOT NULL, event TEXT NOT NULL, hguid TEXT
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS sources (
                    name TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER,
                    digest TEXT
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS candidates (
                    path TEXT PRIMARY KEY, size INTEGER, status TEXT
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT);
            """)
            db.execute(f'PRAGMA user_version = {self.SCHEMA_VERSION}')
            db.execute('PRAGMA cache_size = -65536')
            return db
        except Exception:
            db.close()
            raise

    def load_cached(self, include_files=True):
        if not self.cache_path.exists():
            return None
        uri = self.cache_path.resolve().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
            db.execute('BEGIN')
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version != self.SCHEMA_VERSION:
                raise ValueError(f'Unsupported backlog cache version: {version}')
            return self._result(db, include_files)

    @staticmethod
    def _result(db, include_files=True):
        row = db.execute("SELECT value FROM metadata WHERE key = 'result'").fetchone()
        if row is None:
            return None
        result = json.loads(row[0])
        if result.get('selection_version') != 2:
            return None
        if include_files:
            result['files'] = [
                {'path': path, 'size': size, 'status': status}
                for path, size, status in db.execute('SELECT path, size, status FROM candidates ORDER BY path')
            ]
        return result

    def query_candidates(self, terms=(), sort=None, reverse=False, page=0, limit=2000):
        if page < 0 or limit <= 0:
            raise ValueError('Invalid candidate page or page size.')
        columns = {None: 'path', 'filename': 'path_lower(path)', 'size': 'size', 'status': 'status'}
        if sort not in columns:
            raise ValueError('Invalid candidate sort column.')
        uri = self.cache_path.resolve().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
            db.execute('BEGIN')
            summary = self._result(db, include_files=False)
            if summary is None:
                raise ValueError('No completed candidate snapshot is available.')
            terms = tuple(term.lower() for term in terms)
            db.create_function('path_contains', 1, lambda path: all(term in path.lower() for term in terms))
            db.create_function('path_lower', 1, str.lower)
            where = 'WHERE path_contains(path)' if terms else ''
            count = (db.execute(f'SELECT COUNT(*) FROM candidates {where}').fetchone()[0]
                     if terms else summary['candidate_count'])
            page = min(page, max(0, (count - 1) // limit))
            direction = 'DESC' if reverse else 'ASC'
            rows = db.execute(
                f'SELECT path, size, status FROM candidates {where} '
                f'ORDER BY {columns[sort]} {direction}, path {direction} LIMIT ? OFFSET ?',
                (limit, page * limit))
            return {
                'summary': summary, 'matches': count, 'page': page,
                'files': [{'path': path, 'size': size, 'status': status} for path, size, status in rows],
            }

    def _hash_prefix(self, path, size, cancel):
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            remaining = size
            while remaining:
                self._check_cancel(cancel)
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError(f'{path.name} shrank during analysis; retry after Backblaze finishes writing.')
                digest.update(chunk)
                remaining -= len(chunk)
        return digest

    @staticmethod
    def _signature(path):
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns

    @staticmethod
    def _history_record(line, name, number):
        fields = line.rstrip(b'\r\n').split(b'\t', 13)
        if not line.strip() or fields[0] == b'#':
            return None
        if len(fields) != 14 or fields[0] != b'5':
            raise ValueError(f'Unsupported upload-history format in {name}, line {number}.')
        action, kind = fields[1], fields[7][:2]
        if action == b'g' and fields[2] == b'uxe' and re.fullmatch(
                rb'[A-Za-z]:\\g\.g_rollback_change_uxe[0-9]{14}_rb[0-9]+d_g', fields[13]):
            return None  # Retention-setting marker, not a file upload.
        if action in (b'+', b'=') and kind == b'k5':
            return None  # A chunk is not a completed full file.
        if not (
            (action in (b'+', b'=') and kind == b'k0')
            or (action == b'!' and kind == b'k1')
            or action in (b'-', b'x')
        ):
            raise ValueError(f'Unsupported upload-history action in {name}, line {number}.')
        try:
            event = fields[3].decode('ascii')
            if len(event) != 14 or not event.isdigit():
                raise ValueError('invalid event timestamp')
            path = path_key(fields[13].decode('utf-8'))
            if not ntpath.isabs(path) or not ntpath.splitdrive(path)[0]:
                raise ValueError('invalid file path')
            mtime = (None if action == b'x' and fields[10] == b'----------------'
                     else mtime_key(fields[10]) if action != b'-' else 0)
            size = int(fields[12]) if action != b'-' else 0
            if not 0 <= size < 2**63:
                raise ValueError('file size is outside the supported range')
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f'Invalid upload-history record in {name}, line {number}: {exc}') from exc
        return action, path, mtime, size, event, fields[4].decode('ascii')

    @staticmethod
    def _write_history(db, records):
        # Preserve event order, including expunges of a specific older version.
        for is_expunge, group in itertools.groupby(records, key=lambda row: row[0] == b'x'):
            if is_expunge:
                db.executemany("""
                    UPDATE uploaded SET available = 0, event = ?
                    WHERE path = ? AND event <= ? AND (mtime = ? OR (? IS NULL AND hguid = ?))
                """, ((event, path, event, mtime, mtime, hguid)
                      for action, path, mtime, size, event, hguid in group))
            else:
                db.executemany("""
                    INSERT INTO uploaded VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(path) DO UPDATE SET
                        mtime=excluded.mtime, size=excluded.size,
                        available=excluded.available, event=excluded.event, hguid=excluded.hguid
                    WHERE excluded.event >= uploaded.event
                """, ((path, mtime, size, int(action != b'-'), event, hguid)
                      for action, path, mtime, size, event, hguid in group))

    def analyze(self, volumes, progress=None, cancel=None, include_files=True):
        """Publish results atomically; completed history indexing can be reused after a scan error."""
        progress = progress or (lambda text: None)
        selection = BackupSelection(self.data_path)
        indexes = scan_indexes(self.data_path)
        selected = [volume for volume in volumes if volume['included']]
        if not selected:
            raise ValueError('No selected volumes found in Backblaze testimony; cannot reconstruct backlog.')
        missing = [volume['drive'] for volume in selected if volume['guid'] not in indexes]
        if missing:
            raise ValueError('No finalized scan index for: ' + ', '.join(missing))
        scans = [indexes[volume['guid']][0] for volume in selected]
        history_dir = self.data_path / 'bzdata' / 'bzbackup' / 'bzdatacenter'
        history = sorted(history_dir.glob('bz_done_*.dat'), key=lambda p: (
            p.stem.rsplit('_', 1)[0], int(p.stem.rsplit('_', 1)[1])))
        if not history:
            raise ValueError('No bz_done upload history found; cannot reconstruct backlog.')
        signatures = {path.name: self._signature(path) for path in history}
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._check_cancel(cancel)

        with closing(self._connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            cached = {
                name: (size, mtime_ns, digest)
                for name, size, mtime_ns, digest in db.execute('SELECT * FROM sources')
            }
            rebuild = bool(cached.keys() - signatures.keys())
            offsets = {}
            hashers = {}
            for path in history:
                self._check_cancel(cancel)
                old = cached.get(path.name)
                size, mtime_ns = signatures[path.name]
                if old is None:
                    offsets[path.name] = 0
                elif (size, mtime_ns) == old[:2]:
                    offsets[path.name] = size
                elif size > old[0]:
                    progress(f'Checking appended history against cache: {path.name}')
                    digest = self._hash_prefix(path, old[0], cancel)
                    if digest.hexdigest() == old[2]:
                        offsets[path.name] = old[0]
                        hashers[path.name] = digest
                    else:
                        rebuild = True
                else:
                    rebuild = True
            if rebuild:
                progress('History was rewritten or removed; rebuilding the upload cache...')
                db.execute('DELETE FROM uploaded')
                db.execute('DELETE FROM sources')
                offsets = {path.name: 0 for path in history}
                hashers.clear()

            total_bytes = sum(signatures[p.name][0] - offsets[p.name] for p in history)
            processed = 0
            for path in history:
                self._check_cancel(cancel)
                size, mtime_ns = signatures[path.name]
                start = offsets[path.name]
                if start == size and path.name in cached and not rebuild:
                    continue
                records = []
                digest = hashers.get(path.name, hashlib.sha256())
                with path.open('rb') as stream:
                    stream.seek(start)
                    number = 0
                    position = start
                    while position < size:
                        self._check_cancel(cancel)
                        line = stream.readline()
                        position += len(line)
                        number += 1
                        if position > size or not line.endswith(b'\n'):
                            raise ValueError(f'{path.name} has an incomplete record; retry after Backblaze finishes writing.')
                        processed += len(line)
                        digest.update(line)
                        record = self._history_record(line, path.name, number)
                        if record:
                            records.append(record)
                        if number % self.BATCH_SIZE == 0:
                            self._write_history(db, records)
                            records.clear()
                            progress(f'Indexing upload history: {processed / max(1, total_bytes):.0%} ({path.name})')
                    self._write_history(db, records)
                current = self._signature(path)
                if current != (size, mtime_ns):
                    raise ValueError(f'{path.name} changed during analysis; retry when Backblaze is less active.')
                db.execute('INSERT OR REPLACE INTO sources VALUES (?, ?, ?, ?)',
                           (path.name, size, mtime_ns, digest.hexdigest()))

            if {p.name: self._signature(p) for p in history_dir.glob('bz_done_*.dat')} != signatures:
                raise ValueError('Upload history changed during indexing; retry when Backblaze is less active.')
            self._check_cancel(cancel)
            db.commit()
            db.execute('BEGIN IMMEDIATE')
            scan_signatures = {path: self._signature(path) for path in scans}
            db.execute('CREATE TEMP TABLE scanned (path TEXT PRIMARY KEY, mtime INTEGER, size INTEGER) WITHOUT ROWID')
            scanned_count = 0
            skipped_links = 0
            excluded = Counter()
            selected_count = 0
            selected_bytes = 0
            per_drive = {}
            for volume in selected:
                path, drive = indexes[volume['guid']]
                records = []
                drive_totals = {
                    'drive': drive, 'selected_files': 0, 'selected_bytes': 0,
                    'reported_selected_files': volume.get('selected_files'),
                    'reported_selected_bytes': volume.get('selected_bytes'),
                    'reported_remaining_files': volume.get('remaining_files'),
                    'reported_remaining_bytes': volume.get('remaining_bytes'),
                }
                per_drive[drive] = drive_totals
                progress(f'Reading finalized scan index: {path.name}')
                with path.open('r', encoding='utf-8-sig') as stream:
                    for number, line in enumerate(stream, 1):
                        self._check_cancel(cancel)
                        if line.startswith('#') or not line.strip():
                            continue
                        try:
                            kind, mtime, size, filename = line.rstrip('\r\n').split('\t', 3)
                            if kind == 's':
                                skipped_links += 1
                                continue
                            if kind != 'f' or not ntpath.isabs(filename):
                                raise ValueError('unsupported file record')
                            record = (path_key(filename), mtime_key(mtime), int(size))
                            if not 0 <= record[2] < 2**63:
                                raise ValueError('file size is outside the supported range')
                        except ValueError as exc:
                            raise ValueError(f'Invalid scan index {path.name}, line {number}: {exc}') from exc
                        scanned_count += 1
                        reason = selection.excluded_reason(record[0], record[2])
                        if reason:
                            excluded[reason] += 1
                            continue
                        selected_count += 1
                        selected_bytes += record[2]
                        drive_totals['selected_files'] += 1
                        drive_totals['selected_bytes'] += record[2]
                        records.append(record)
                        if len(records) >= self.BATCH_SIZE:
                            db.executemany('INSERT OR REPLACE INTO scanned VALUES (?, ?, ?)', records)
                            records.clear()
                            progress(f'Reading scan indexes: {scanned_count:,} files')
                    db.executemany('INSERT OR REPLACE INTO scanned VALUES (?, ?, ?)', records)
                if self._signature(path) != scan_signatures[path]:
                    raise ValueError(f'{path.name} changed during analysis; retry after the scan completes.')

            self._check_cancel(cancel)
            progress('Comparing scan indexes with completed uploads...')
            db.execute('DELETE FROM candidates')
            db.execute("""
                INSERT INTO candidates
                SELECT s.path, s.size,
                    CASE WHEN u.path IS NULL THEN 'Candidate: no upload found'
                         WHEN u.available = 0 THEN 'Candidate: deleted/expunged'
                         ELSE 'Candidate: changed' END
                FROM scanned s LEFT JOIN uploaded u ON s.path = u.path
                WHERE u.path IS NULL OR u.available = 0
                    OR (u.mtime >= 0 AND (s.mtime < 0 OR s.mtime > u.mtime))
                    OR (u.mtime < 0 AND s.mtime < 0 AND s.mtime > u.mtime)
            """)
            for drive, totals in per_drive.items():
                count, size = db.execute(
                    'SELECT COUNT(*), COALESCE(SUM(size), 0) FROM candidates WHERE substr(path, 1, 2) = ?',
                    (drive,)).fetchone()
                totals['candidate_files'] = count
                totals['candidate_bytes'] = size
            if {p.name: self._signature(p) for p in history_dir.glob('bz_done_*.dat')} != signatures:
                raise ValueError('Upload history changed during analysis; retry when Backblaze is less active.')
            for path, signature in scan_signatures.items():
                if self._signature(path) != signature:
                    raise ValueError('Scan indexes changed during analysis; retry after the scan completes.')
            selection.check_unchanged()
            self._check_cancel(cancel)
            result = {
                'as_of': time.time(),
                'scan_oldest': min(signature[1] for signature in scan_signatures.values()) / 1e9,
                'scan_newest': max(signature[1] for signature in scan_signatures.values()) / 1e9,
                'scanned_files': scanned_count,
                'selection_version': 2,
                'selected_files': selected_count,
                'selected_bytes': selected_bytes,
                'excluded_files': dict(excluded),
                'per_drive': list(per_drive.values()),
                'skipped_links': skipped_links,
                'history_bytes_read': total_bytes,
                'candidate_count': db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0],
                'candidate_bytes': db.execute('SELECT COALESCE(SUM(size), 0) FROM candidates').fetchone()[0],
            }
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('result', ?)", (json.dumps(result),))
            if include_files:
                result['files'] = self._result(db)['files']
            self._check_cancel(cancel)
            return result
