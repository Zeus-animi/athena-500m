import importlib.util
from pathlib import Path
import shutil
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('server',ROOT/'webui/server.py')
server=importlib.util.module_from_spec(spec);spec.loader.exec_module(server)

class WebTests(unittest.TestCase):
    def test_options(self):
        self.assertEqual(server.validate_options({})['threads'],2)
        for opts in [{'temp':float('nan')},{'threads':0},{'topk':1.5},{'nt':-1},{'qp':2}]:
            with self.assertRaises((ValueError,TypeError)):server.validate_options(opts)

    def test_path_rejected(self):
        events=[]
        server.stream_engine('../../etc/passwd','Oi',{},events.append)
        self.assertEqual(events[0]['type'],'error')

    def run_fake_engine(self, code, timeout=5):
        events=[]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'model_q80.bin').write_bytes(struct.pack('<Ii7i', 0x616b3432, 2, 64, 64, 1, 4, 4, 32000, 128))
            shutil.copyfile(ROOT / 'tokenizer.bin', root / 'tokenizer.bin')
            exe=root/'runq';exe.write_text('#!/usr/bin/env python3\n'+code);exe.chmod(0o755)
            with patch.object(server,'ROOT',d),patch.object(server,'ENGINE_TIMEOUT',timeout),patch.object(server,'log_event'),patch.object(server,'list_models',return_value=[{'id':'model_q80.bin'}]):
                server.stream_engine('model_q80.bin','Oi',server.validate_options({}),events.append)
        return events

    def test_utf8_and_large_stderr_no_deadlock(self):
        events=self.run_fake_engine('import os\nos.write(2,b"x"*200000)\nos.write(1,"Olá!".encode())\n')
        self.assertEqual(''.join(e.get('t','') for e in events),'Olá!')
        self.assertEqual(events[-1]['type'],'done')

    def test_stream_retracts_failed_attempt_and_preserves_utf8(self):
        events = self.run_fake_engine(
            'import os, time\nos.write(1, b"rascunho\\x1eOl\\xc3")\n'
            'time.sleep(0.05)\nos.write(1, b"\\xa1!")\n'
        )
        self.assertEqual([event['type'] for event in events], ['tok', 'reset', 'tok', 'tok', 'done'])
        self.assertEqual(''.join(event.get('t', '') for event in events[2:]), 'Olá!')

    def test_timeout(self):
        start=time.monotonic()
        events=self.run_fake_engine('import time\ntime.sleep(10)\n',timeout=0.1)
        self.assertLess(time.monotonic()-start,3)
        self.assertEqual(events[-1]['type'],'error')
        self.assertIn('limite',events[-1]['msg'])

    def test_failed_engine_never_reports_success(self):
        events=self.run_fake_engine('import sys\nsys.stderr.write("falha esperada")\nsys.exit(7)\n')
        self.assertEqual(events[-1]['type'],'error')
        self.assertFalse(any(e['type']=='done' for e in events))

if __name__=='__main__':unittest.main()
