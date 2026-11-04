"""Memory units, process scope and isolation of resumed measurement windows."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from pb.multiomics.artifacts.io import save_json
from pb.multiomics.artifacts import resources


class ResourceLogTests(unittest.TestCase):
    def test_high_water_rss_uses_os_units_and_excludes_children(self):
        with patch.object(resources.resource, "getrusage", return_value=SimpleNamespace(ru_maxrss=123)) as get:
            for platform, expected in [("darwin",123),("linux",123*1024)]:
                with self.subTest(platform=platform),patch.object(resources.sys,"platform",platform):
                    self.assertEqual(resources.process_high_water_rss_bytes(),expected)
                    get.assert_called_with(resources.resource.RUSAGE_SELF)
            with patch.object(resources.sys,"platform","unsupported"):
                with self.assertRaises(NotImplementedError):resources.process_high_water_rss_bytes()

    def test_monitor_samples_current_pid_and_records_sampling_errors(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(resources.threading,"Thread"):
            log=resources.ResourceLog(Path(tmp))
            log.phase="fit"
            with patch.object(resources.subprocess,"check_output",return_value=" 42\n") as ps:
                with patch.object(log.stop,"wait",side_effect=lambda _:log.stop.set()):
                    log.monitor()
                self.assertEqual(ps.call_args.args[0],['ps','-o','rss=','-p',str(log.process_id)])
            self.assertEqual(log.samples[0]['rss_bytes'],42*1024)
            self.assertEqual(log.samples[0]['phase'],'fit')
            self.assertEqual(log.samples[0]['invocation_id'],log.invocation_id)
            log.stop.clear()
            with patch.object(resources.subprocess,"check_output",side_effect=OSError("ps unavailable")):
                with patch.object(log.stop,"wait",side_effect=lambda _:log.stop.set()):log.monitor()
            log.close()
            memory=json.loads((Path(tmp)/'memory.json').read_text())
            self.assertEqual(memory['rss_unit'],'bytes')
            self.assertIn('ps unavailable',memory['sampling_errors'][0])
            self.assertEqual(memory['memory_scope'],'individual_process_excluding_children')

    def test_resume_keeps_history_but_uses_only_current_samples_for_phase(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(resources.threading,"Thread"):
            folder=Path(tmp)
            # Future monotonic time represents a different boot, not this phase.
            history=[{'monotonic':1000.,'rss_bytes':9000,'phase':'old'}]
            save_json(folder/'memory.json',{'samples':history,'process_high_water_rss_bytes':9000,
                                            'sampling_errors':['old sampling error']})
            save_json(folder/'timing.json',[{'phase':'old','seconds':2.}])
            with patch.object(resources,'process_high_water_rss_bytes',return_value=5000):
                log=resources.ResourceLog(folder,resume=True)
                self.assertEqual(log.peak_rss_bytes,9000)
                log._invocation_samples=[{'monotonic':100.5,'rss_bytes':4000},
                                         {'monotonic':102.,'rss_bytes':8000}]
                with patch.object(resources.time,'perf_counter',side_effect=[100.,101.]):
                    with contextlib.redirect_stdout(io.StringIO()),log.measure('new'):
                        pass
                self.assertEqual(log.rows[-1]['sampled_peak_rss_bytes'],4000)
                self.assertEqual(log.rows[-1]['process_high_water_rss_bytes'],5000)
                self.assertEqual(log.rows[0]['phase'],'old')
                with contextlib.redirect_stdout(io.StringIO()),log.measure('too_short'):
                    pass
                self.assertIsNone(log.rows[-1]['sampled_peak_rss_bytes'])
                log.close();before=(folder/'memory.json').read_bytes();log.close()
                self.assertEqual((folder/'memory.json').read_bytes(),before)
            memory=json.loads(before)
            self.assertEqual(memory['samples'],history)
            self.assertEqual(memory['process_high_water_rss_bytes'],9000)
            self.assertTrue(memory['historical_samples_without_invocation_id'])
            self.assertEqual(len(memory['process_invocations']),1)
            self.assertEqual(memory['sampling_errors'],['old sampling error'])

    def test_resume_keeps_a_peak_from_timing_when_previous_attempt_did_not_close(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(resources.threading,"Thread"):
            folder=Path(tmp)
            save_json(folder/'timing.json',[{'phase':'interrupted','process_high_water_rss_bytes':12000}])
            with patch.object(resources,'process_high_water_rss_bytes',return_value=5000):
                log=resources.ResourceLog(folder,resume=True)
                log.close()
            memory=json.loads((folder/'memory.json').read_text())
            self.assertEqual(memory['process_high_water_rss_bytes'],12000)

    def test_failed_phase_still_records_time_and_releases_phase(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(resources.threading,"Thread"):
            log=resources.ResourceLog(tmp)
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaisesRegex(ValueError,'failed'):
                with log.measure('fit'):raise ValueError('failed')
            self.assertIsNone(log.phase)
            self.assertEqual(log.rows[-1]['phase'],'fit')
            self.assertGreaterEqual(log.rows[-1]['seconds'],0)
            log.close()


if __name__=='__main__':unittest.main()
