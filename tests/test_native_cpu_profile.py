"""Adapted CPU-XRay trace_instructions contracts (MIT, Jason Titus 2026).

Raw PC versus tagged frame bias, timestamp/PID joins, missing observations,
conflicting duplicates, and blocked/stackshot exclusions remain consumer facts.
"""
import unittest

from metal_xray.native_cpu_profile import parse_cpu_samples


def table(name, columns, rows):
    return ('<trace-query-result><node><schema name="' + name + '">' +
            ''.join('<col><mnemonic>' + key + '</mnemonic><engineering-type>' + kind +
                    '</engineering-type></col>' for key, kind in columns) +
            '</schema>' + ''.join(rows) + '</node></trace-query-result>')


def fixture(events):
    raw, derived = [], []
    for event in events:
        time = event.get('time', 10)
        pid = event.get('pid', 42)
        tid = event.get('tid', 1)
        thread = '<thread><tid>' + str(tid) + '</tid><process><pid>' + str(pid) + '</pid></process></thread>'
        pc = event.get('pc', 0x104000080)
        stack = ('<kperf-bt><text-address>' + str(pc) + '</text-address><text-addresses>999999</text-addresses></kperf-bt>'
                 if pc is not None else '<sentinel/>')
        raw.append('<row><sample-time>' + str(time) + '</sample-time>' + thread +
                   '<thread-state>' + event.get('state', 'Running') + '</thread-state>' + stack +
                   '<time-sample-kind>' + str(event.get('kind', 0)) + '</time-sample-kind></row>')
        if not event.get('unjoined'):
            derived_thread = thread.replace('<pid>' + str(pid) + '</pid>',
                                            '<pid>' + str(event.get('derived_pid', pid)) + '</pid>')
            # CPU-XRay's key invariant: Instruments' tagged address differs from raw PC.
            derived.append('<row><sample-time>' + str(event.get('derived_time', time)) + '</sample-time>' +
                           derived_thread + '<tagged-backtrace><frame name="' + event.get('name', 'compute') +
                           '" addr="' + hex((pc or 0x104000080) + 1) + '"><binary name="renamed" '
                           'UUID="AD0C3029-8C77-3D77-A4BD-9430E4BE44FD" arch="arm64" '
                           'load-addr="0x104000000" path="/old/artifact"/></frame></tagged-backtrace></row>')
    return (table('time-sample', [('time', 'sample-time'), ('thread', 'thread'),
                                 ('thread-state', 'thread-state'), ('cp-user-callstack', 'kperf-bt'),
                                 ('sample-type', 'time-sample-kind')], raw),
            table('time-profile', [('time', 'sample-time'), ('thread', 'thread'), ('stack', 'tagged-backtrace')], derived))


class NativeCpuProfileTests(unittest.TestCase):
    def parse(self, events, window=(0, 100)):
        raw, derived = fixture(events)
        return parse_cpu_samples(raw, derived, 42, window)

    def test_exact_raw_pc_survives_biased_derived_address(self):
        result = self.parse([{'pc': 0x104000080}])
        self.assertEqual(result['observations'][0]['runtime_pc'], '0x104000080')
        self.assertEqual(result['pc_hotspots'][0]['runtime_pc'], '0x104000080')
        self.assertEqual(result['observations'][0]['matched_image_metadata']['load_address'], '0x104000000')
        self.assertEqual(result['observations'][0]['symbolization_status'], 'unverified_trace_labels')
        self.assertIn('unavailable', result['artifact_verification'])

    def test_cross_pid_timestamp_and_thread_identity_are_not_joined(self):
        result = self.parse([{'time': 10, 'derived_pid': 99}, {'time': 20, 'derived_time': 21},
                             {'time': 30, 'pid': 99}, {'time': 40, 'tid': 2}])
        self.assertEqual(result['sample_count'], 3)
        self.assertEqual(result['matched_image_metadata_samples'], 1)
        self.assertIsNone(result['observations'][0]['matched_image_metadata'])
        self.assertIsNone(result['observations'][1]['matched_image_metadata'])
        self.assertEqual(result['excluded_rows']['other_process'], 1)

    def test_duplicates_blocked_and_stackshot_rows_do_not_inflate_heat(self):
        event = {'time': 10}
        result = self.parse([event, event, {'time': 11, 'state': 'Blocked'}, {'time': 12, 'kind': 3}])
        self.assertEqual(result['sample_count'], 1)
        self.assertEqual(result['pc_hotspots'][0]['sample_count'], 1)
        self.assertEqual(result['excluded_rows']['not_running_periodic'], 2)

    def test_request_half_open_window_excludes_setup_and_late_work(self):
        result = self.parse([{'time': x} for x in (0, 10, 19, 20)], window=(10, 20))
        self.assertEqual([row['trace_timestamp_ns'] for row in result['observations']], [10, 19])
        self.assertEqual(result['excluded_rows']['outside_request_window'], 2)

    def test_unjoined_and_missing_raw_pcs_stay_in_denominator(self):
        result = self.parse([{'time': 1}, {'time': 2, 'unjoined': True}, {'time': 3, 'pc': None}])
        self.assertEqual(result['sample_count'], 3)
        self.assertEqual(result['missing_or_conflicting_pc_samples'], 1)
        self.assertAlmostEqual(result['pc_hotspots'][0]['sample_fraction'], 2 / 3)
        self.assertIsNone(result['observations'][2]['runtime_pc'])

    def test_conflicting_pcs_never_choose_last_duplicate(self):
        result = self.parse([{'time': 1, 'pc': 100}, {'time': 1, 'pc': 200}, {'time': 1, 'pc': 100}])
        self.assertEqual(result['sample_count'], 1)
        self.assertEqual(result['missing_or_conflicting_pc_samples'], 1)
        self.assertEqual(result['pc_hotspots'], [])
        self.assertEqual(result['observations'][0]['pc_status'], 'conflicting_raw_observations')

    def test_ambiguous_derived_labels_do_not_discard_valid_raw_pc(self):
        result = self.parse([{'time': 1, 'name': 'one'}, {'time': 1, 'name': 'two'}])
        self.assertEqual(result['sample_count'], 1)
        self.assertEqual(result['pc_hotspots'][0]['sample_count'], 1)
        self.assertIsNone(result['observations'][0]['matched_image_metadata'])

    def test_native_reference_cells_resolve_without_return_pc_substitution(self):
        raw, derived = fixture([{'time': 10}, {'time': 11}])
        raw = raw.replace('<text-address>4362076288</text-address>', '<text-address id="pc">4362076288</text-address>', 1)
        raw = raw.replace('<text-address>4362076288</text-address>', '<text-address ref="pc"/>')
        # The literal fixture PC is deliberately obtained from its integer value.
        self.assertIn('ref="pc"', raw)
        result = parse_cpu_samples(raw, derived, 42, (0, 100))
        self.assertEqual(result['pc_hotspots'][0]['runtime_pc'], '0x104000080')
        self.assertEqual(result['pc_hotspots'][0]['sample_count'], 2)
        with self.assertRaisesRegex(ValueError, 'missing or cyclic'):
            parse_cpu_samples(raw.replace('ref="pc"', 'ref="missing"'), derived, 42, (0, 100))

    def test_missing_image_sentinel_does_not_become_matched_metadata(self):
        raw, derived = fixture([{'time': 10}])
        start = derived.index('<binary ')
        end = derived.index('/>', start) + 2
        derived = derived[:start] + '<binary id="image" ref="absent"/>' + derived[end:]
        derived = derived.replace('</node>', '<sentinel id="absent"/></node>')
        result = parse_cpu_samples(raw, derived, 42, (0, 100))
        self.assertEqual(result['sample_count'], 1)
        self.assertEqual(result['matched_image_metadata_samples'], 0)
        self.assertIsNone(result['observations'][0]['matched_image_metadata'])
        self.assertEqual(result['pc_hotspots'][0]['runtime_pc'], '0x104000080')

    def test_raw_cpu_samples_remain_useful_without_derived_schema(self):
        raw, _ = fixture([{'time': 10}])
        result = parse_cpu_samples(raw, None, 42, (0, 100))
        self.assertEqual(result['sample_count'], 1)
        self.assertEqual(result['matched_image_metadata_samples'], 0)
        self.assertIsNone(result['observations'][0]['trace_stack_labels'])


if __name__ == '__main__':
    unittest.main()
