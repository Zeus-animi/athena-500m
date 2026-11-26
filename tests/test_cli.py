from pathlib import Path
import os
import struct
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

class CliTests(unittest.TestCase):
    def invoke(self, engine, content, *flags):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.bin';path.write_bytes(content)
            return subprocess.run([str(ROOT/engine),str(path),*flags],capture_output=True,
                                  env=dict(os.environ,OMP_NUM_THREADS='2'),timeout=5)

    def test_invalid_dimensions(self):
        for cfg in [(0,64,1,4,4,32000,8),(64,64,1,0,4,32000,8),(64,64,1,4,3,32000,8)]:
            p=self.invoke('run',struct.pack('<7i',*cfg))
            self.assertNotEqual(p.returncode,0)
            self.assertIn(b'Invalid',p.stderr)

    def test_truncated_valid_fp32(self):
        p=self.invoke('run',struct.pack('<7i',64,64,1,4,4,32000,8))
        self.assertNotEqual(p.returncode,0);self.assertIn(b'Truncated',p.stderr)

    def test_invalid_q80_groups(self):
        for group in [0,-1,3,96,2147483647]:
            header=struct.pack('<Ii7iBi',0x616b3432,2,64,64,1,4,4,32000,8,1,group)
            p=self.invoke('runq',header)
            self.assertNotEqual(p.returncode,0);self.assertIn(b'Invalid',p.stderr)

    def test_truncated_valid_q80(self):
        header=struct.pack('<Ii7iBi',0x616b3432,2,64,64,1,4,4,32000,8,1,64)
        p=self.invoke('runq',header)
        self.assertNotEqual(p.returncode,0);self.assertIn(b'Truncated',p.stderr)

if __name__=='__main__':unittest.main()
