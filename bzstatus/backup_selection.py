"""Backblaze's installed Windows filename rules and user backup selection."""

import ntpath
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


class BackupSelection:
    RULE_FIELDS = {
        'plat', 'osVers', 'ruleIsOptional', 'skipFirstCharThenStartsWith',
        'contains_1', 'contains_2', 'doesNotContain', 'endsWith', 'hasFileExtension',
    }

    def __init__(self, data_path, os_version=None):
        self.directory = Path(data_path) / 'bzdata'
        self.paths = [self.directory / name for name in (
            'bzinfo.xml', 'bzexcluderules_mandatory.xml', 'bzexcluderules_editable.xml')]
        self.signatures = {path: self._signature(path) for path in self.paths}
        if os_version is None:
            if sys.platform != 'win32':
                raise ValueError('Windows backup selection requires a Windows OS version.')
            version = sys.getwindowsversion()
            os_version = ('eleven' if version.build >= 22000 else 'ten' if version.major >= 10
                          else 'eight' if version.minor >= 2 else 'seven')
        config = ET.parse(self.paths[0]).getroot()
        global_excludes = config.find('globalexcludes')
        backup = config.find('do_backup')
        drives = config.find('hard_drives_to_backup')
        if global_excludes is None or backup is None or drives is None:
            raise ValueError('Backup selection settings are missing from bzinfo.xml.')
        self.extensions = {
            extension.strip().lower().lstrip('.')
            for extension in global_excludes.get('excludefiletypes', '').split(',')
            if extension.strip()
        }
        self.max_size = int(backup.attrib['max_filesize_mb']) * 1024 * 1024
        if self.max_size < 0:
            raise ValueError('Unsupported negative backup size limit.')
        self.drives = {ntpath.normpath(volume.attrib['mountPointPath']).lower()
                       for volume in drives.findall('bzvolume')}
        self.directories = {}
        for directory in config.iter('bzdirfilter'):
            action = directory.attrib['whichfiles']
            if action not in ('all', 'none'):
                raise ValueError(f'Unsupported directory selection action: {action}')
            # Backblaze applies folder exclusions to the same path on every volume.
            key = ntpath.splitdrive(ntpath.normpath(directory.attrib['dir']))[1].lower().rstrip('\\') + '\\'
            if self.directories.get(key) != 'none':
                self.directories[key] = action
        self.rules = []
        for path in self.paths[1:]:
            root = ET.parse(path).getroot()
            if root.tag != 'bzexclusions':
                raise ValueError(f'Unsupported exclusion file: {path.name}')
            patterns = {}
            for rule in root:
                if rule.tag != 'excludefname_rule':
                    raise ValueError(f'Unsupported exclusion rule in {path.name}: {rule.tag}')
                if rule.get('plat') != 'win':
                    continue
                if set(rule.attrib) - (self.RULE_FIELDS | {'bzmergeblock'}):
                    raise ValueError(f'Unknown exclusion conditions in {path.name}')
                if self.RULE_FIELDS - set(rule.attrib):
                    raise ValueError(f'Incomplete exclusion rule in {path.name}')
                if rule.get('osVers') not in ('*', os_version):
                    continue
                prefix = rule.attrib['skipFirstCharThenStartsWith'].lower()
                if '*' in prefix and prefix != '*':
                    raise ValueError(f'Unsupported partial wildcard in exclusion prefix: {prefix}')
                conditions = ''
                for field in ('contains_1', 'contains_2'):
                    value = rule.attrib[field].lower()
                    if value != '*':
                        conditions += '(?=.*' + self._alternatives(value) + ')'
                value = rule.attrib['doesNotContain'].lower()
                if value != '*':
                    conditions += '(?!.*' + self._alternatives(value) + ')'
                value = rule.attrib['endsWith'].lower()
                if value != '*':
                    conditions += '(?=.*' + self._alternatives(value) + r'\Z)'
                value = rule.attrib['hasFileExtension'].lower()
                if value != '*':
                    conditions += r'(?=.*\.' + self._alternatives(value) + r'\Z)'
                patterns.setdefault(prefix, []).append(conditions)
            groups = []
            for prefix, conditions in patterns.items():
                start = '' if prefix == '*' else '(?=.' + re.escape(prefix) + ')'
                groups.append(start + '(?:' + '|'.join(conditions) + ')')
            compiled = re.compile(r'\A(?:' + '|'.join(groups) + ')', re.DOTALL) if groups else None
            self.rules.append((path.name, compiled))
        self._directory_cache = {}
        self.check_unchanged()

    @staticmethod
    def _alternatives(value):
        if '*' in value:
            raise ValueError(f'Unsupported partial wildcard in exclusion condition: {value}')
        return '(?:' + '|'.join(re.escape(part) for part in value.split('|')) + ')'

    @staticmethod
    def _signature(path):
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns

    def check_unchanged(self):
        if any(self._signature(path) != signature for path, signature in self.signatures.items()):
            raise ValueError('Backup selection changed during analysis; run analysis again.')

    def excluded_reason(self, path, size):
        path = path.lower()
        drive = ntpath.splitdrive(path)[0] + '\\'
        if drive not in self.drives:
            return 'Unselected drive'
        relative = ntpath.splitdrive(path)[1]
        directory = relative[:relative.rfind('\\') + 1]
        if directory not in self._directory_cache:
            current = directory
            action = 'all'
            while current:
                if current in self.directories:
                    action = self.directories[current]
                    break
                parent = ntpath.dirname(current.rstrip('\\')).rstrip('\\') + '\\'
                if parent in ('\\', current):
                    break
                current = parent
            if len(self._directory_cache) >= 100000:
                self._directory_cache.clear()
            self._directory_cache[directory] = action == 'none'
        if self._directory_cache[directory]:
            return 'User-excluded directory'
        _, dot, extension = ntpath.basename(path).rpartition('.')
        extension = extension if dot else ''
        if extension in self.extensions:
            return 'User-excluded extension'
        if self.max_size and size > self.max_size:
            return 'File size limit'
        for name, rules in self.rules:
            if rules is not None and rules.match(path):
                return name
        return None
