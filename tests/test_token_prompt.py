import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.conversation import conversation_tokens, get_tokenizer
from scripts.athena_runtime import MODEL_IDS

@unittest.skipUnless((ROOT/MODEL_IDS['q80']).exists(), 'requires local q80 checkpoint')
class TokenPromptTests(unittest.TestCase):
    def run_engine(self, *extra):
        return subprocess.run([str(ROOT/'runq'),str(ROOT/MODEL_IDS['q80']),
             '-z',str(ROOT/'tokenizer.bin'),'-s','1337','-Q','0','-n','64',*extra],
             capture_output=True,env=dict(os.environ,OMP_NUM_THREADS='2'),timeout=60)

    def test_sft_text_and_token_prompt_are_identical(self):
        tok=get_tokenizer(str(ROOT/'tokenizer.bin'))
        ids=conversation_tokens(tok,[],'Oi, Athena!',32)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'prompt.tokens';path.write_bytes(struct.pack(f'<{len(ids)}i',*ids))
            a=self.run_engine('-m','sft','-i','  Oi, Athena!\n')
            b=self.run_engine('-I',str(path))
            self.assertEqual(a.returncode,0,a.stderr)
            self.assertEqual(b.returncode,0,b.stderr)
            self.assertEqual(a.stdout,b.stdout)
            self.assertTrue(a.stdout.strip())

    def test_native_chat_matches_first_turn_and_stops_at_eof(self):
        for kind, engine in [("q80", "runq"), ("fp32", "run")]:
            path = ROOT / MODEL_IDS[kind]
            if not path.is_file():
                continue
            with self.subTest(engine=engine):
                cmd = [str(ROOT/engine), str(path), "-z", str(ROOT/"tokenizer.bin"),
                       "-s", "1337", "-Q", "0", "-n", "64", "-N", "6", "-e", "0",
                       "-i", "Qual é o seu nome?"]
                def invoke(*args):
                    return subprocess.run(cmd + list(args), input=b"", check=True, capture_output=True,
                                          env=dict(os.environ, OMP_NUM_THREADS="2"), timeout=60).stdout
                expected = invoke("-m", "sft").strip()
                output = invoke("-m", "chat", "-y", "")
                self.assertTrue(expected)
                self.assertEqual(output.count(b"Athena: "), 1)
                self.assertEqual(output.split(b"Athena: ")[1].split(b"User: ")[0].strip(), expected)

    def test_native_and_python_agree_on_missing_characters(self):
        prompt = "O meu papagaio se chama Tito…\r\n\nQual é o nome dele? 😊"
        ids = get_tokenizer(str(ROOT / "tokenizer.bin")).encode(prompt)
        with tempfile.TemporaryDirectory() as directory:
            token_file = Path(directory) / "prompt.tokens"
            token_file.write_bytes(struct.pack(f"<{len(ids)}i", *ids))
            for kind, engine in (("q80", "runq"), ("fp32", "run")):
                weights = ROOT / MODEL_IDS[kind]
                if not weights.is_file():
                    continue
                with self.subTest(engine=engine):
                    command = [str(ROOT / engine), str(weights), "-z", str(ROOT / "tokenizer.bin"),
                               "-s", "19", "-e", "0", "-Q", "0", "-A", "1", "-N", "8", "-n", "64"]
                    def generate(args):
                        return subprocess.run(command + args, check=True, capture_output=True, timeout=60,
                                              env=dict(os.environ, OMP_NUM_THREADS="2")).stdout
                    native = generate(["-m", "sft", "-i", prompt])
                    self.assertTrue(native.strip())
                    self.assertEqual(native, generate(["-I", str(token_file)]))

    def test_reject_bad_token_files(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'prompt.tokens'
            for contents in [b'',b'abc',struct.pack('<i',-1),struct.pack('<i',32000),struct.pack('<65i',*([1]*65))]:
                path.write_bytes(contents);p=self.run_engine('-I',str(path))
                self.assertNotEqual(p.returncode,0);self.assertIn(b'Invalid',p.stderr)

if __name__=='__main__':unittest.main()
