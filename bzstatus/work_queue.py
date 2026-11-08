"""Read Backblaze's complete, already-filtered scheduler work list when present."""

import hashlib
import json
import ntpath
import os
import tempfile
import time
from pathlib import Path

from backlog_analysis import BacklogAnalyzer, path_key


class BackblazeWorkQueue:
    def __init__(self, data_path, cache_path=None):
        if not data_path:
            raise ValueError('Backblaze data directory was not found.')
        self.directory = Path(data_path) / 'bzdata' / 'bzbackup' / 'bzdatacenter'
        if cache_path is None:
            identity = hashlib.sha256(str(Path(data_path).resolve()).encode('utf-8')).hexdigest()[:16]
            cache_path = (Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'bzstatus'
                          / f'work-queue-{identity}.json')
        self.cache_path = Path(cache_path)
        self._signature = None
        self._result = None

    @staticmethod
    def _signatures(paths):
        return {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in paths}

    def read(self, totals=None):
        tasks = sorted(self.directory.glob('bz_todo_*.dat'))
        if not tasks:
            if self._result is None and self.cache_path.exists():
                with self.cache_path.open('r', encoding='utf-8') as stream:
                    self._result = json.load(stream)
            self._signature = None
            result = dict(self._result or {'files': [], 'queued_files': 0, 'queued_bytes': 0})
            result['active'] = False
            # Only a newer local scheduler report can retire a saved queue.
            remaining_as_of = (totals or {}).get('remaining_as_of')
            if (not (totals or {}).get('error')
                    and (totals or {}).get('remaining_files') == 0
                    and (totals or {}).get('remaining_bytes') == 0
                    and remaining_as_of is not None
                    and remaining_as_of >= max(result.get('as_of', 0), result.get('checked_at', 0))
                    and not result.get('cleared_as_of')):
                result.update(files=[], queued_files=0, queued_bytes=0,
                              cleared_as_of=remaining_as_of)
                self._save(result)
            self._result = result
            return result
        done = [path.with_name(path.name.replace('bz_todo_', 'bz_done_', 1)) for path in tasks]
        done = [path for path in done if path.exists()]
        signature = self._signatures(tasks + done)
        if self._signature == signature:
            return self._result
        entries = {}
        for path in tasks:
            with path.open('r', encoding='utf-8-sig') as stream:
                for number, line in enumerate(stream, 1):
                    if not line.strip() or line.startswith('#'):
                        continue
                    fields = line.rstrip('\r\n').split('\t', 5)
                    if len(fields) != 6 or fields[:2] != ['1', '+']:
                        raise ValueError(f'Unsupported work-list record in {path.name}, line {number}.')
                    _, _, file_id, mtime, size, filename = fields
                    int(file_id, 16)
                    int(mtime, 16)
                    size = int(size)
                    if size < 0 or not ntpath.isabs(filename) or not ntpath.splitdrive(filename)[0]:
                        raise ValueError(f'Invalid work-list file in {path.name}, line {number}.')
                    key = (file_id, mtime, size, path_key(filename))
                    entries[key] = {'path': filename, 'size': size, 'status': 'Queued by Backblaze'}
        listed = len(entries)
        for path in done:
            with path.open('rb') as stream:
                for number, line in enumerate(stream, 1):
                    record = BacklogAnalyzer._history_record(line, path.name, number)
                    if record is None or record[0] not in (b'+', b'=', b'!'):
                        continue
                    fields = line.rstrip(b'\r\n').split(b'\t', 13)
                    key = (fields[6].decode('ascii'), fields[10].decode('ascii'),
                           record[3], record[1])
                    entries.pop(key, None)
        if self._signatures(tasks + done) != signature or sorted(self.directory.glob('bz_todo_*.dat')) != tasks:
            raise ValueError('Backblaze work list changed while reading; it will be retried on refresh.')
        result = {
            'files': sorted(entries.values(), key=lambda entry: entry['path']),
            'as_of': min(signature[str(path)][1] for path in tasks) / 1e9,
            'checked_at': time.time(), 'active': True,
            'queued_files': len(entries), 'queued_bytes': sum(entry['size'] for entry in entries.values()),
            'listed_files': listed, 'completed_files': listed - len(entries),
        }
        self._save(result)
        self._result = result
        self._signature = signature
        return result

    def _save(self, result):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.cache_path.parent,
                                             prefix='work-queue-', suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(result, stream)
            os.replace(temporary, self.cache_path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
