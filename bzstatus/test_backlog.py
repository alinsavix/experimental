import sqlite3
import tempfile
import threading
import time
import tkinter as tk
import unittest
import xml.etree.ElementTree as ET
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from backblaze_client import BackblazeClient
from backlog_analysis import AnalysisCancelled, BacklogAnalyzer
from backup_selection import BackupSelection
from bzstatus_gui import BackblazeStatusGUI
from work_queue import BackblazeWorkQueue


GUID = 'v000abc'


def history_line(path, mtime=100, size=20, action='+', kind='k0_n00000',
                 event='20261028010000'):
    fields = ['5', action, '---', event, 'hguid', 'u--', 'fileid', kind,
              'checksum', '0000000000000000', f'{mtime:016x}', '-', str(size), path]
    return '\t'.join(fields) + '\n'


class BacklogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.reports = self.base / 'bzdata' / 'bzreports'
        self.indexes = self.base / 'bzdata' / 'bzfilelists'
        self.history = self.base / 'bzdata' / 'bzbackup' / 'bzdatacenter'
        for directory in (self.reports, self.indexes, self.history):
            directory.mkdir(parents=True)
        (self.base / 'bzdata' / 'bzinfo.xml').write_text("""
            <bzinfo><globalexcludes excludefiletypes=""/>
            <do_backup max_filesize_mb="1000000000"/>
            <hard_drives_to_backup><bzvolume mountPointPath="C:\\"/></hard_drives_to_backup>
            </bzinfo>
        """, encoding='utf-8')
        for name in ('bzexcluderules_mandatory.xml', 'bzexcluderules_editable.xml'):
            (self.base / 'bzdata' / name).write_text('<bzexclusions/>', encoding='utf-8')
        self.scan = self.indexes / f'{GUID}_c____filelist.dat'
        self.done = self.history / 'bz_done_20261028_0.dat'
        self.analyzer = BacklogAnalyzer(self.base, self.base / 'cache' / 'backlog.sqlite3')
        self.volumes = [{'guid': GUID, 'drive': 'C:', 'included': True}]
        with patch.object(BackblazeClient, 'find_bz_executable', return_value=None), \
                patch.object(BackblazeClient, 'find_bz_data_path', return_value=str(self.base)):
            self.client = BackblazeClient()

    def write_scan(self, records):
        self.scan.write_text('# scan header\n' + ''.join(
            f'f\t{mtime:016x}\t{size}\t{path}\n' for path, mtime, size in records
        ), encoding='utf-8')

    def write_rule(self, name='bzexcluderules_editable.xml', **conditions):
        root = ET.Element('bzexclusions')
        fields = {
            'plat': 'win', 'osVers': '*', 'ruleIsOptional': 't',
            'skipFirstCharThenStartsWith': '*', 'contains_1': '*', 'contains_2': '*',
            'doesNotContain': '*', 'endsWith': '*', 'hasFileExtension': '*',
        }
        fields.update(conditions)
        ET.SubElement(root, 'excludefname_rule', fields)
        ET.ElementTree(root).write(self.base / 'bzdata' / name, encoding='utf-8')

    def test_selection_user_directories_extensions_size_and_volume(self):
        path = self.base / 'bzdata' / 'bzinfo.xml'
        root = ET.parse(path).getroot()
        root.find('globalexcludes').set('excludefiletypes', 'LOG, tmp')
        root.find('do_backup').set('max_filesize_mb', '1')
        for directory, action in [('C:\\Excluded\\', 'none'), ('C:\\Excluded\\Keep\\', 'all')]:
            ET.SubElement(root, 'bzdirfilter', {'dir': directory, 'whichfiles': action})
        ET.ElementTree(root).write(path, encoding='utf-8')
        selection = BackupSelection(self.base, os_version='eleven')
        cases = [
            ('C:\\excluded\\deep\\a.txt', 1, 'User-excluded directory'),
            ('C:\\ExcludedSibling\\a.txt', 1, None),
            ('C:\\Excluded\\Keep\\a.txt', 1, None),
            ('C:\\a.LOG', 1, 'User-excluded extension'),
            ('C:\\log', 1, None),
            ('C:\\a.txt', 1024**2, None),
            ('C:\\a.txt', 1024**2 + 1, 'File size limit'),
            ('D:\\a.txt', 1, 'Unselected drive'),
        ]
        for filename, size, expected in cases:
            with self.subTest(filename=filename, size=size):
                self.assertEqual(selection.excluded_reason(filename, size), expected)

    def test_user_folder_exclusions_are_volumeless_and_keep_path_boundaries(self):
        path = self.base / 'bzdata' / 'bzinfo.xml'
        root = ET.parse(path).getroot()
        ET.SubElement(root.find('hard_drives_to_backup'), 'bzvolume', {'mountPointPath': 'D:\\'})
        ET.SubElement(root, 'bzdirfilter', {'dir': 'V:\\zTEMP\\', 'whichfiles': 'none'})
        ET.SubElement(root, 'bzdirfilter', {'dir': 'C:\\Steam Library\\', 'whichfiles': 'none'})
        ET.ElementTree(root).write(path, encoding='utf-8')
        selection = BackupSelection(self.base, os_version='eleven')
        self.assertEqual(selection.excluded_reason('C:\\ztemp\\cache\\a.png', 20), 'User-excluded directory')
        self.assertEqual(selection.excluded_reason('D:\\Steam Library\\a.png', 20), 'User-excluded directory')
        self.assertIsNone(selection.excluded_reason('D:\\Other\\Steam Library\\a.png', 20))
        self.assertIsNone(selection.excluded_reason('D:\\ztemp2\\a.png', 20))

    def test_selection_rule_conditions_and_alternative_exceptions(self):
        self.write_rule(
            skipFirstCharThenStartsWith=':\\Users\\', contains_1='\\Cache\\',
            contains_2='\\Browser\\', doesNotContain='bookmarks|preferences',
            endsWith='.data', hasFileExtension='data')
        selection = BackupSelection(self.base, os_version='eleven')
        self.assertEqual(selection.excluded_reason('C:\\Users\\Me\\Browser\\Cache\\A.DATA', 1),
                         'bzexcluderules_editable.xml')
        for filename in (
            'C:\\Users\\Me\\Browser\\Cache\\bookmarks.data',
            'C:\\Users\\Me\\Browser\\Cache\\PREFERENCES.data',
            'C:\\Users\\Me\\Other\\Cache\\a.data', 'C:\\Users\\Me\\Browser\\Cache\\a.data.txt',
            'C:\\NotUsers\\Me\\Browser\\Cache\\a.data',
        ):
            with self.subTest(filename=filename):
                self.assertIsNone(selection.excluded_reason(filename, 1))

    def test_selection_mandatory_rules_all_drives_and_os_restrictions(self):
        root_path = self.base / 'bzdata' / 'bzinfo.xml'
        root = ET.parse(root_path).getroot()
        ET.SubElement(root.find('hard_drives_to_backup'), 'bzvolume', {'mountPointPath': 'D:\\'})
        ET.ElementTree(root).write(root_path, encoding='utf-8')
        self.write_rule('bzexcluderules_mandatory.xml', skipFirstCharThenStartsWith=':\\Windows\\')
        selection = BackupSelection(self.base, os_version='eleven')
        for drive in ('C:', 'D:'):
            self.assertEqual(selection.excluded_reason(drive + '\\WINDOWS\\a.bin', 1),
                             'bzexcluderules_mandatory.xml')
        self.write_rule(plat='mac')
        self.assertIsNone(BackupSelection(self.base, os_version='eleven').excluded_reason('C:\\a.txt', 1))
        self.write_rule(osVers='xp')
        self.assertIsNone(BackupSelection(self.base, os_version='eleven').excluded_reason('C:\\a.txt', 1))
        self.assertEqual(BackupSelection(self.base, os_version='xp').excluded_reason('C:\\a.txt', 1),
                         'bzexcluderules_editable.xml')

    def test_exclusions_are_applied_before_upload_comparison_and_legacy_results_are_hidden(self):
        self.write_rule(contains_1='\\Cache\\')
        self.write_scan([('C:\\Cache\\a.txt', 100, 1000), ('C:\\new.txt', 100, 20)])
        self.done.write_text(history_line('C:\\other.txt'), encoding='utf-8')
        result = self.analyzer.analyze(self.volumes)
        self.assertEqual([f['path'] for f in result['files']], ['C:\\new.txt'])
        self.assertEqual(result['selected_files'], 1)
        self.assertEqual(result['selected_bytes'], 20)
        self.assertEqual(sum(result['excluded_files'].values()), 1)
        with closing(sqlite3.connect(self.analyzer.cache_path)) as db, db:
            db.execute("UPDATE metadata SET value = '{\"candidate_count\": 999999}' WHERE key='result'")
        self.assertIsNone(self.analyzer.load_cached())
        with self.assertRaisesRegex(ValueError, 'No completed candidate snapshot'):
            self.analyzer.query_candidates()

    def test_changed_or_unknown_selection_fails_instead_of_showing_unfiltered_paths(self):
        self.write_scan([('C:\\a.txt', 100, 20)])
        self.done.write_text(history_line('C:\\other.txt'), encoding='utf-8')
        previous = self.analyzer.analyze(self.volumes)

        def progress(text):
            if text.startswith('Comparing'):
                self.write_rule(contains_1='\\a.txt')

        with self.assertRaisesRegex(ValueError, 'Backup selection changed'):
            self.analyzer.analyze(self.volumes, progress)
        self.assertEqual(self.analyzer.load_cached(), previous)
        self.write_rule(unknownCondition='something')
        with self.assertRaisesRegex(ValueError, 'Unknown exclusion conditions'):
            self.analyzer.analyze(self.volumes)
        (self.base / 'bzdata' / 'bzinfo.xml').unlink()
        with self.assertRaises(FileNotFoundError):
            self.analyzer.analyze(self.volumes)

    def write_testimony(self):
        (self.reports / 'bzhost_testimony_x.xml').write_text(f"""
            <root><host_testimony tot_remaining_files_numfiles="19248"
                tot_remaining_files_numbytes="32210034501"/>
                <bzvolume bzVolumeGuid="{GUID}" mountPointNameHex="44726976655f31"
                    vol_is_included_in_backup="true" pervol_remaining_files_numfiles="15529"
                    pervol_remaining_files_numbytes="11567451830"/>
            </root>
        """, encoding='utf-8')
        self.write_scan([])

    def test_testimony_volumes_and_sample_metadata(self):
        self.write_testimony()
        (self.reports / 'bzlist_filesremaining.txt').write_text(
            'C:\\Program Files\\App\\data.txt\n...MORE_FILES...\n', encoding='utf-8')
        totals = self.client.parse_host_testimony()
        self.assertEqual(totals['remaining_files'], 19248)
        self.assertEqual(totals['volumes'][0]['drive'], 'C:')
        self.assertEqual(totals['volumes'][0]['remaining_files'], 15529)
        files = self.client.get_pending_files()
        self.assertEqual(len(files), 1)
        self.assertTrue(self.client.pending_report['truncated'])
        self.assertIn('as_of', self.client.pending_report)

    def test_empty_or_missing_report_does_not_fall_back_to_logs(self):
        report = self.reports / 'bzlist_filesremaining.txt'
        report.write_text('', encoding='utf-8')
        with patch.object(self.client, 'get_files_via_cli') as cli:
            self.assertEqual(self.client.get_pending_files(), [])
            cli.assert_not_called()
        report.unlink()
        self.assertEqual(self.client.get_pending_files(), [])
        self.assertIn('error', self.client.pending_report)

    def test_invalid_testimony_is_visible(self):
        (self.reports / 'bzhost_testimony_x.xml').write_text('<broken>', encoding='utf-8')
        self.assertIn('error', self.client.parse_host_testimony())

    def test_local_scheduler_reports_override_stale_testimony_even_when_export_is_rewritten(self):
        self.write_testimony()
        (self.reports / 'bzstat_remainingbackup.xml').write_text(f"""
            <contents><remaining remainingnumfilesforbackup="56666" remainingnumbytesforbackup="14136983964"/>
            <bzvolume bzVolumeGuid="{GUID}" pervol_remaining_files_numfiles="56666"
                pervol_remaining_files_numbytes="14136983964"/></contents>
        """, encoding='utf-8')
        (self.reports / 'bzstat_totalbackup.xml').write_text(f"""
            <contents><totals totnumfilesforbackup="4216603" totnumbytesforbackup="2731647259976"/>
            <bzvolume bzVolumeGuid="{GUID}" pervol_sel_for_backup_numfiles="4216603"
                pervol_sel_for_backup_numbytes="2731647259976"/></contents>
        """, encoding='utf-8')
        totals = self.client.parse_host_testimony()
        self.assertEqual(totals['remaining_files'], 56666)
        self.assertEqual(totals['selected_files'], 4216603)
        self.assertEqual(totals['volumes'][0]['remaining_files'], 56666)
        self.assertIn('local scheduler', totals['source'])
        self.assertEqual(totals['as_of'], (self.reports / 'bzstat_remainingbackup.xml').stat().st_mtime)

    def test_completed_deduplicated_changed_deleted_and_large_files(self):
        records = [
            ('C:\\backed.txt', 100, 20), ('C:\\dedup.txt', 100, 20),
            ('C:\\changed.txt', 101, 20), ('C:\\size.txt', 100, 21),
            ('C:\\new.txt', 100, 20), ('C:\\large.bin', 100, 40),
            ('C:\\partial.bin', 100, 40), ('C:\\deleted.txt', 100, 20),
            ('C:\\expunged.txt', 100, 20), ('C:\\retained.txt', 101, 20),
            ('C:\\caf\u00e9.txt', 100, 20),
        ]
        self.write_scan(records)
        self.done.write_text(
            history_line('C:\\backed.txt')
            + history_line('C:\\dedup.txt', action='=')
            + history_line('C:\\changed.txt')
            + history_line('C:\\size.txt')
            + history_line('C:\\large.bin', size=20, kind='k5_n00000')
            + history_line('C:\\large.bin', size=40, action='!', kind='k1_n00002')
            + history_line('C:\\partial.bin', kind='k5_n00000')
            + history_line('C:\\deleted.txt')
            + history_line('C:\\deleted.txt', action='-', event='20261028020000')
            + history_line('C:\\expunged.txt')
            + history_line('C:\\expunged.txt', action='x', event='20261028020000')
            + history_line('C:\\retained.txt', mtime=101)
            + history_line('C:\\retained.txt', mtime=100, action='x', event='20261028020000')
            + history_line('C:\\caf\u00e9.txt'), encoding='utf-8')
        result = self.analyzer.analyze(self.volumes)
        self.assertEqual({f['path'] for f in result['files']}, {
            'C:\\changed.txt', 'C:\\new.txt', 'C:\\partial.bin',
            'C:\\deleted.txt', 'C:\\expunged.txt',
        })
        self.assertEqual(result['candidate_count'], 5)
        self.assertEqual(result['candidate_bytes'], 120)
        self.assertEqual(self.analyzer.load_cached()['files'], result['files'])
        self.assertEqual(self.analyzer.analyze(self.volumes)['history_bytes_read'], 0)

    def test_append_rewrite_removal_and_new_scan(self):
        self.write_scan([('C:\\a.txt', 100, 20), ('C:\\b.txt', 100, 20)])
        self.done.write_text(history_line('C:\\a.txt'), encoding='utf-8')
        self.assertEqual(self.analyzer.analyze(self.volumes)['candidate_count'], 1)
        appended = history_line('C:\\b.txt')
        previous_size = self.done.stat().st_size
        with self.done.open('a', encoding='utf-8') as stream:
            stream.write(appended)
        result = self.analyzer.analyze(self.volumes)
        self.assertEqual(result['history_bytes_read'], self.done.stat().st_size - previous_size)
        self.assertEqual(result['candidate_count'], 0)
        self.done.write_text(history_line('C:\\b.txt'), encoding='utf-8')
        self.assertEqual(self.analyzer.analyze(self.volumes)['files'][0]['path'], 'C:\\a.txt')
        second = self.history / 'bz_done_20261029_0.dat'
        second.write_text(history_line('C:\\a.txt'), encoding='utf-8')
        self.assertEqual(self.analyzer.analyze(self.volumes)['candidate_count'], 0)
        self.done.unlink()
        self.assertEqual(self.analyzer.analyze(self.volumes)['files'][0]['path'], 'C:\\b.txt')
        self.write_scan([('C:\\a.txt', 101, 20)])
        self.assertEqual(self.analyzer.analyze(self.volumes)['files'][0]['status'], 'Candidate: changed')

    def test_cancellation_and_errors_keep_previous_snapshot_and_cache(self):
        self.write_scan([('C:\\a.txt', 100, 20)])
        self.done.write_text(history_line('C:\\other.txt'), encoding='utf-8')
        previous = self.analyzer.analyze(self.volumes)
        with self.done.open('a', encoding='utf-8') as stream:
            stream.write(history_line('C:\\a.txt'))
        cancel = threading.Event()

        def progress(text):
            if text.startswith('Reading finalized'):
                cancel.set()

        with self.assertRaises(AnalysisCancelled):
            self.analyzer.analyze(self.volumes, progress, cancel)
        self.assertEqual(self.analyzer.load_cached(), previous)
        resumed = self.analyzer.analyze(self.volumes)
        self.assertEqual(resumed['candidate_count'], 0)
        self.assertEqual(resumed['history_bytes_read'], 0)
        with self.done.open('a', encoding='utf-8') as stream:
            stream.write('invalid record\n')
        with self.assertRaisesRegex(ValueError, 'Unsupported upload-history format'):
            self.analyzer.analyze(self.volumes)
        self.assertEqual(self.analyzer.load_cached()['candidate_count'], 0)
        with closing(sqlite3.connect(self.analyzer.cache_path)) as db:
            cached_size = db.execute('SELECT size FROM sources').fetchone()[0]
        self.assertLess(cached_size, self.done.stat().st_size)

    def test_changed_sources_partial_records_and_missing_volumes_fail(self):
        self.write_scan([('C:\\a.txt', 100, 20)])
        self.done.write_text(history_line('C:\\a.txt'), encoding='utf-8')

        def progress(text):
            if text.startswith('Comparing'):
                with self.done.open('a', encoding='utf-8') as stream:
                    stream.write(history_line('C:\\b.txt'))

        with self.assertRaisesRegex(ValueError, 'changed during analysis'):
            self.analyzer.analyze(self.volumes, progress)
        self.assertIsNone(self.analyzer.load_cached())
        self.done.write_text(history_line('C:\\a.txt').rstrip('\n'), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'incomplete record'):
            self.analyzer.analyze(self.volumes)
        self.scan.rename(self.scan.with_suffix('.dat.future'))
        with self.assertRaisesRegex(ValueError, 'No finalized scan index'):
            self.analyzer.analyze(self.volumes)

    def test_expunged_records_without_mtime_match_object_identity(self):
        self.write_scan([('C:\\a.txt', 100, 20)])
        success = history_line('C:\\a.txt')
        expunged = history_line('C:\\a.txt', action='x', event='20261028020000')
        expunged = expunged.replace(f'{100:016x}', '----------------')
        self.done.write_text(success + expunged.replace('hguid', 'old-hguid'), encoding='utf-8')
        self.assertEqual(self.analyzer.analyze(self.volumes)['candidate_count'], 0)
        self.done.write_text(success + expunged, encoding='utf-8')
        self.assertEqual(self.analyzer.analyze(self.volumes)['candidate_count'], 1)

    def test_retention_settings_are_not_upload_records(self):
        marker = history_line(r'C:\g.g_rollback_change_uxe20240511180903_rb365d_g', action='g')
        marker = marker.replace('\t---\t', '\tuxe\t')
        self.assertIsNone(self.analyzer._history_record(marker.encode('utf-8'), 'history.dat', 1))
        with self.assertRaisesRegex(ValueError, 'Unsupported upload-history action'):
            self.analyzer._history_record(history_line('C:\\a.txt', action='?').encode('utf-8'),
                                          'history.dat', 1)

    def test_growing_file_with_rewritten_middle_forces_rebuild(self):
        self.write_scan([('C:\\target.txt', 100, 20)])
        before = history_line('C:\\padding.txt') * 1000
        after = history_line('C:\\padding.txt') * 1000
        original = before + history_line('C:\\target.txt') + after
        self.done.write_text(original, encoding='utf-8')
        self.assertEqual(self.analyzer.analyze(self.volumes)['candidate_count'], 0)
        rewritten = original.replace('C:\\target.txt', 'C:\\others.txt') + history_line('C:\\extra.txt')
        self.done.write_text(rewritten, encoding='utf-8')
        result = self.analyzer.analyze(self.volumes)
        self.assertEqual(result['candidate_count'], 1)
        self.assertEqual(result['history_bytes_read'], self.done.stat().st_size)

    def test_case_sensitive_paths_excluded_volumes_and_future_indexes(self):
        self.write_scan([('C:\\File.txt', 100, 20), ('C:\\file.txt', 100, 20)])
        self.done.write_text(history_line('C:\\File.txt'), encoding='utf-8')
        self.scan.with_suffix('.dat.future').write_text('unfinished data', encoding='utf-8')
        volumes = self.volumes + [{'guid': 'v999abc', 'drive': 'D:', 'included': False}]
        result = self.analyzer.analyze(volumes)
        self.assertEqual([f['path'] for f in result['files']], ['C:\\file.txt'])

    def test_completed_snapshot_can_be_loaded_while_cache_is_being_updated(self):
        self.write_scan([('C:\\a.txt', 100, 20)])
        self.done.write_text(history_line('C:\\other.txt'), encoding='utf-8')
        previous = self.analyzer.analyze(self.volumes)
        with closing(sqlite3.connect(self.analyzer.cache_path)) as writer:
            writer.execute('PRAGMA cache_size = 1')
            writer.execute('BEGIN IMMEDIATE')
            writer.execute('DELETE FROM candidates')
            writer.executemany('INSERT INTO candidates VALUES (?, ?, ?)',
                               [(f'C:\\padding\\{i}.txt', 20, 'Candidate: changed') for i in range(1000)])
            self.assertEqual(self.analyzer.load_cached(), previous)
            writer.rollback()

    def test_pre_epoch_timestamps_keep_all_64_bits_without_sqlite_overflow(self):
        mtime = int('fffff568cf5025b8', 16)
        self.write_scan([('C:\\old.txt', mtime, 20)])
        self.done.write_text(history_line('C:\\old.txt', mtime=mtime), encoding='utf-8')
        self.assertEqual(self.analyzer.analyze(self.volumes)['candidate_count'], 0)

    def test_backblaze_change_detection_uses_unsigned_newer_time_not_any_difference(self):
        self.write_scan([('C:\\older.txt', 99, 50), ('C:\\same.txt', 100, 50),
                         ('C:\\newer.txt', 101, 20), ('C:\\unsigned.txt', 100, 50)])
        self.done.write_text(
            history_line('C:\\older.txt') + history_line('C:\\same.txt') + history_line('C:\\newer.txt')
            + history_line('C:\\unsigned.txt', mtime=int('fffff568cf5025b8', 16)), encoding='utf-8')
        result = self.analyzer.analyze(self.volumes)
        self.assertEqual([entry['path'] for entry in result['files']], ['C:\\newer.txt'])

    def test_symbolic_links_are_skipped_and_queries_cover_all_candidates(self):
        self.write_scan([(f'C:\\file-{i:05}.txt', 100, i) for i in range(2010)]
                        + [('C:\\caf\u00e9%_.txt', 100, 1)])
        with self.scan.open('a', encoding='utf-8') as stream:
            stream.write('s\t0000000000000064\t0\tC:\\link.txt\n')
        self.done.write_text(history_line('C:\\other.txt'), encoding='utf-8')
        result = self.analyzer.analyze(self.volumes, include_files=False)
        self.assertNotIn('files', result)
        self.assertEqual(result['skipped_links'], 1)
        self.assertEqual(self.analyzer.load_cached(include_files=False), result)
        first = self.analyzer.query_candidates(sort='size', reverse=True)
        self.assertEqual(first['files'][0]['size'], 2009)
        self.assertEqual(len(first['files']), 2000)
        second = self.analyzer.query_candidates(sort='size', reverse=True, page=1)
        self.assertEqual(len(second['files']), 11)
        self.assertEqual(second['matches'], 2011)
        match = self.analyzer.query_candidates(terms=('CAF\u00c9%_', 'TXT'))
        self.assertEqual([f['path'] for f in match['files']], ['C:\\caf\u00e9%_.txt'])


class BacklogGUITests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.callback_errors = []
        self.root.report_callback_exception = lambda *args: self.callback_errors.append(args)
        with patch.object(BackblazeStatusGUI, 'update_status'), \
                patch.object(BackblazeStatusGUI, '_load_cached_worker'):
            self.gui = BackblazeStatusGUI(self.root)
        self.root.update_idletasks()
        self.addCleanup(self.gui.close)
        self.gui._testimony = {
            'remaining_files': 19248, 'remaining_bytes': 32210034501, 'as_of': time.time(),
            'volumes': [{'drive': 'C:', 'included': True, 'remaining_files': 15529,
                         'remaining_bytes': 11567451830}],
        }
        self.gui._sample_files = [{'path': 'C:\\sample.txt', 'size': 20, 'status': 'Reported pending'}]
        self.gui._sample_report = {'as_of': time.time() - 7200, 'truncated': True}
        self.result = {
            'files': [{'path': 'C:\\candidate.txt', 'size': 30, 'status': 'Candidate: changed'}],
            'as_of': time.time(), 'scan_oldest': time.time() - 86400,
            'candidate_count': 1, 'candidate_bytes': 30, 'scanned_files': 2, 'history_bytes_read': 0,
        }
        self.gui._analyzer = self.fake_analyzer(self.result)
        self.gui.source_var.set('Backblaze sample')

    @staticmethod
    def fake_analyzer(result):
        class FakeAnalyzer:
            def analyze(self, volumes, progress, cancel, **kwargs):
                progress('Comparing test indexes')
                if isinstance(result, Exception):
                    raise result
                return result

            def query_candidates(self, terms=(), sort=None, reverse=False, page=0, limit=2000):
                summary = result if isinstance(result, dict) else {}
                files = [f for f in summary.get('files', [])
                         if all(t in f['path'].lower() for t in terms)]
                return {'summary': {k: v for k, v in summary.items() if k != 'files'},
                        'files': files, 'matches': len(files), 'page': 0}
        return FakeAnalyzer()

    def wait_for_queries(self):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            self.root.update()
            if self.gui._query_after is None and not self.gui._query_active:
                break
            time.sleep(0.01)
        self.assertFalse(self.gui._query_active)
        self.assertIsNone(self.gui._query_after)
        self.assertFalse(self.callback_errors)

    def test_sources_ages_and_totals_remain_distinct(self):
        gui = self.gui
        gui._update_reports()
        self.assertIn('2h', gui.report_age_label['text'])
        self.assertEqual(len(gui.volume_tree.get_children()), 1)
        gui._select_source()
        self.assertIn('truncated by Backblaze', gui.source_label['text'])
        self.assertIn('19,248 files', gui.pending_label['text'])
        gui._analysis_result = self.result
        gui.source_var.set('Reconstructed candidates')
        gui._select_source()
        self.wait_for_queries()
        self.assertEqual(gui.tree.set(gui.tree.get_children()[0], 'filename'), 'C:\\candidate.txt')
        self.assertIn('Not a live queue', gui.source_label['text'])
        self.assertIn('19,248 files', gui.pending_label['text'])
        gui.update_ui({'current_file': 'C:\\candidate.txt'}, None, gui._testimony, gui._sample_report)
        self.wait_for_queries()
        self.assertEqual(gui._analysis_result['candidate_count'], 1)
        self.assertIn('Uploading now', gui.tree.set(gui.tree.get_children()[0], 'status'))
        selected = gui.tree.get_children()[0]
        gui.tree.selection_set(selected)
        gui.update_ui({'current_file': 'C:\\candidate.txt'}, None, gui._testimony, gui._sample_report)
        self.assertEqual(gui.tree.selection(), (selected,))
        gui.update_ui({}, None, {}, {'error': 'report unavailable'})
        self.assertIn('Unavailable', gui.pending_label['text'])
        self.assertIn('report unavailable', gui.report_age_label['text'])

    def test_real_work_list_is_distinct_from_sample_and_saved_snapshot_is_labelled(self):
        gui = self.gui
        work = {'files': [{'path': 'C:\\real.txt', 'size': 25, 'status': 'Queued by Backblaze'}],
                'as_of': time.time(), 'queued_bytes': 25, 'completed_files': 2, 'active': True}
        gui.source_var.set('Backblaze work list')
        gui.update_ui({}, None, gui._testimony, gui._sample_report, work)
        self.assertEqual(gui.tree.set(gui.tree.get_children()[0], 'filename'), 'C:\\real.txt')
        self.assertIn('Exclusions already applied by Backblaze', gui.source_label['text'])
        self.assertIn('2 completed', gui.source_label['text'])
        self.assertIn('19,248', gui.pending_label['text'])
        work['active'] = False
        gui.update_ui({}, None, gui._testimony, gui._sample_report, work)
        self.assertIn('Saved snapshot only', gui.source_label['text'])
        self.assertEqual(gui.tree.set(gui.tree.get_children()[0], 'status'), 'Saved snapshot (not live)')
        self.assertEqual(work['files'][0]['status'], 'Queued by Backblaze')
        work.update(files=[], queued_bytes=0, cleared_as_of=time.time())
        gui.update_ui({}, None, dict(gui._testimony, remaining_files=0, remaining_bytes=0),
                      gui._sample_report, work)
        self.assertEqual(gui._tree_paths, {})
        self.assertIn('No paths available', gui.tree.set(gui.tree.get_children()[0], 'filename'))
        self.assertIn('0 files remaining', gui.source_label['text'])
        self.assertIn('0 files', gui.pending_label['text'])

    def test_refresh_passes_current_totals_to_work_queue_reader(self):
        gui = self.gui
        with patch.object(gui.bz_client, 'get_status', return_value={}), \
                patch.object(gui.bz_client, 'parse_host_testimony', return_value=gui._testimony), \
                patch.object(gui.bz_client, 'get_work_queue', return_value={'files': []}) as reader:
            gui.fetch_and_update(full_refresh=False)
        reader.assert_called_once_with(gui._testimony)

    def test_search_and_sort_cover_all_candidates_before_display_cap(self):
        gui = self.gui
        gui._all_files = [
            {'path': f'C:\\file-{i:05}.txt', 'size': i, 'status': 'Candidate: changed'}
            for i in range(gui.MAX_DISPLAY_ROWS + 10)
        ]
        gui._populate_tree()
        self.assertEqual(len(gui.tree.get_children()), gui.MAX_DISPLAY_ROWS)
        self.assertIn('Page 1 of 2', gui.page_label['text'])
        gui.next_page_button.invoke()
        self.assertEqual(len(gui.tree.get_children()), 10)
        self.assertIn('Page 2 of 2', gui.page_label['text'])
        gui.previous_page_button.invoke()
        self.assertEqual(len(gui.tree.get_children()), gui.MAX_DISPLAY_ROWS)
        gui._sort_tree('size')
        gui._sort_tree('size')
        self.assertEqual(gui.tree.set(gui.tree.get_children()[0], 'filename'), 'C:\\file-02009.txt')
        gui.search_var.set('file-02009 TXT')
        self.assertEqual(len(gui.tree.get_children()), 1)
        self.assertEqual(gui.tree.set(gui.tree.get_children()[0], 'filename'), 'C:\\file-02009.txt')

    def test_manual_refresh_bypasses_auto_refresh_and_file_watch(self):
        gui = self.gui
        gui.auto_refresh_var.set(False)
        gui.file_watch_mode.set(True)
        with patch('bzstatus_gui.threading.Thread') as thread:
            gui.manual_refresh()
            self.assertEqual(thread.call_args.kwargs['args'], (True,))
            thread.return_value.start.assert_called_once()
            gui.manual_refresh()
            self.assertEqual(thread.call_count, 1)

    def test_worker_progress_success_errors_and_cancellation_reach_ui(self):
        gui = self.gui

        for outcome in (self.result, ValueError('unsupported history'),
                        AnalysisCancelled('cancelled; previous snapshot kept')):
            gui._analyzer = self.fake_analyzer(outcome)
            with patch.object(gui.bz_client, 'parse_host_testimony', return_value=gui._testimony):
                gui.start_analysis()
                deadline = time.monotonic() + 5
                while gui._analysis_active and time.monotonic() < deadline:
                    self.root.update()
                    time.sleep(0.01)
            self.assertFalse(gui._analysis_active)
            self.assertEqual(str(gui.analyze_button['state']), 'normal')
            self.assertEqual(str(gui.cancel_button['state']), 'disabled')
            self.assertFalse(self.callback_errors)
            self.wait_for_queries()
        self.assertEqual(gui._analysis_result['candidate_count'], self.result['candidate_count'])
        self.assertIn('cancelled', gui.analysis_label['text'])


class WorkQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.directory = self.base / 'bzdata' / 'bzbackup' / 'bzdatacenter'
        self.directory.mkdir(parents=True)
        self.todo = self.directory / 'bz_todo_20261029_0.dat'
        self.done = self.directory / 'bz_done_20261029_0.dat'
        self.reader = BackblazeWorkQueue(self.base, self.base / 'cache' / 'queue.json')

    @staticmethod
    def task(path, size=20, mtime=100):
        return f'1\t+\t0000000000000001\t{mtime:016x}\t{size}\t{path}\n'

    @staticmethod
    def completion(path, size=20, mtime=100, **kwargs):
        return history_line(path, size=size, mtime=mtime, **kwargs).replace(
            '\tfileid\t', '\t0000000000000001\t')

    def test_full_work_list_is_not_capped_or_refiltered_and_is_persisted(self):
        self.todo.write_text(''.join(self.task(f'C:\\Program Files\\file-{i}.txt') for i in range(2500)),
                             encoding='utf-8')
        result = self.reader.read()
        self.assertEqual(result['queued_files'], 2500)
        self.assertEqual(result['queued_bytes'], 50000)
        self.assertTrue(result['active'])
        self.assertEqual(self.reader.read(), result)
        self.todo.unlink()
        saved = BackblazeWorkQueue(self.base, self.reader.cache_path).read()
        self.assertEqual(saved['files'], result['files'])
        self.assertFalse(saved['active'])
        self.assertEqual(saved['as_of'], result['as_of'])

    def test_completed_files_removed_but_partial_or_different_versions_stay(self):
        self.todo.write_text(self.task('C:\\done.txt') + self.task('C:\\partial.bin')
                             + self.task('C:\\changed.txt') + self.task('C:\\large.bin'),
                             encoding='utf-8')
        self.done.write_text(
            self.completion('C:\\done.txt', action='=')
            + self.completion('C:\\partial.bin', kind='k5_n00000')
            + self.completion('C:\\changed.txt', mtime=99)
            + self.completion('C:\\large.bin', action='!', kind='k1_n00002'), encoding='utf-8')
        result = self.reader.read()
        self.assertEqual({entry['path'] for entry in result['files']}, {'C:\\partial.bin', 'C:\\changed.txt'})
        self.assertEqual(result['completed_files'], 2)
        with self.done.open('a', encoding='utf-8') as stream:
            stream.write(self.completion('C:\\changed.txt'))
        self.assertEqual(self.reader.read()['queued_files'], 1)

    def test_newer_zero_totals_retire_saved_queue_and_persist_across_restart(self):
        self.todo.write_text(self.task('C:\\done.txt'), encoding='utf-8')
        snapshot = self.reader.read()
        self.todo.unlink()
        totals = {'remaining_files': 0, 'remaining_bytes': 0,
                  'remaining_as_of': snapshot['checked_at'] + 10}
        reader = BackblazeWorkQueue(self.base, self.reader.cache_path)
        result = reader.read(totals)
        self.assertEqual(result['files'], [])
        self.assertEqual(result['queued_files'], 0)
        self.assertEqual(result['queued_bytes'], 0)
        self.assertFalse(result['active'])
        self.assertEqual(result['cleared_as_of'], totals['remaining_as_of'])
        self.assertEqual(BackblazeWorkQueue(self.base, self.reader.cache_path).read(), result)
        self.todo.write_text(self.task('C:\\new.txt'), encoding='utf-8')
        result = reader.read(totals)
        self.assertTrue(result['active'])
        self.assertEqual(result['queued_files'], 1)
        self.assertNotIn('cleared_as_of', result)

    def test_stale_nonzero_exported_or_unavailable_totals_keep_saved_queue(self):
        self.todo.write_text(self.task('C:\\pending.txt'), encoding='utf-8')
        snapshot = self.reader.read()
        self.todo.unlink()
        for totals in (
            None, {}, {'error': 'unavailable'},
            {'remaining_files': 0, 'remaining_bytes': 0, 'as_of': snapshot['checked_at'] + 10},
            {'remaining_files': 0, 'remaining_bytes': 0, 'remaining_as_of': snapshot['checked_at'] - 1},
            {'remaining_files': 1, 'remaining_bytes': 20, 'remaining_as_of': snapshot['checked_at'] + 10},
            {'remaining_files': 0, 'remaining_as_of': snapshot['checked_at'] + 10},
        ):
            with self.subTest(totals=totals):
                result = self.reader.read(totals)
                self.assertEqual(result['files'], snapshot['files'])
                self.assertFalse(result['active'])
                self.assertNotIn('cleared_as_of', result)

    def test_empty_missing_invalid_and_changing_work_lists(self):
        self.assertFalse(self.reader.read()['active'])
        self.todo.write_text('', encoding='utf-8')
        self.assertEqual(self.reader.read()['queued_files'], 0)
        self.assertTrue(self.reader.read()['active'])
        self.todo.write_text('not a work-list record\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Unsupported work-list record'):
            self.reader.read()
        self.todo.write_text(self.task('C:\\a.txt'), encoding='utf-8')
        with patch.object(self.reader, '_signatures', side_effect=[{'old': (1, 1)}, {'new': (2, 2)}]):
            with self.assertRaisesRegex(ValueError, 'changed while reading'):
                self.reader.read()


if __name__ == '__main__':
    unittest.main()
