import sys
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.athena_runtime import MODEL_IDS, response_prompt
from scripts.conversation import conversation_tokens, get_tokenizer, context_length, conversation_budget, pack_conversation

class ConversationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.tok=get_tokenizer(str(ROOT/'tokenizer.bin'))

    def test_matches_training_turn_encoding(self):
        history=[{'role':'user','content':'Oi!'}, {'role':'bot','content':'Olá!'}]
        got=conversation_tokens(self.tok,history,'Tudo bem?',200)
        expected=self.tok.encode('Oi!',add_bos=True,add_eos=True)
        expected+=self.tok.encode('Olá!',add_bos=False,add_eos=True)
        expected+=self.tok.encode('Tudo bem?',add_bos=False,add_eos=True)
        self.assertEqual(got,expected)
        self.assertEqual(got[0],self.tok.bos_id);self.assertEqual(got[-1],self.tok.eos_id)

    def test_drops_whole_pairs_preserving_latest(self):
        history=[{'role':'user','content':'Gosto de música.'},{'role':'bot','content':'Que legal!'},
                 {'role':'user','content':'Também gosto de cinema.'},{'role':'bot','content':'Qual filme?'}]
        latest=conversation_tokens(self.tok,history[2:],'Ainda não escolhi.',200)
        self.assertEqual(conversation_tokens(self.tok,history,'Ainda não escolhi.',len(latest)),latest)
        current=conversation_tokens(self.tok,[],'Ainda não escolhi.',200)
        self.assertEqual(conversation_tokens(self.tok,history,'Ainda não escolhi.',len(current)),current)

    def test_oversized_current_turn_and_invalid_history(self):
        with self.assertRaises(ValueError):conversation_tokens(self.tok,[],'Oi!',2)
        with self.assertRaises(ValueError):conversation_tokens(self.tok,'invalid','Oi!',200)

    def test_window_and_response_budget(self):
        self.assertEqual(conversation_budget(1024), (960, 64))
        self.assertEqual(conversation_budget(256, 4096), (192, 64))
        self.assertEqual(conversation_budget(1024, 200), (150, 50))

    def test_real_checkpoint_context_headers(self):
        installed = [ROOT / path for path in MODEL_IDS.values() if (ROOT / path).is_file()]
        if not installed:
            self.skipTest("requer pelo menos um modelo Athena instalado")
        for model in installed:
            with self.subTest(model=model.name):
                self.assertEqual(context_length(model), 1024)

    @unittest.skipUnless((ROOT / MODEL_IDS["q80"]).is_file(), "requer v4-B Q80")
    def test_room_for_history_with_large_output_request(self):
        history = [
            {"role": "user", "content": "Eu estava pensando em chamar meu papagaio de Nico."},
            {"role": "assistant", "content": "Entendi."},
            {"role": "user", "content": "O meu papagaio se chama Tito."},
            {"role": "assistant", "content": "Anotado."},
        ]
        prompt = "Qual é o nome do meu papagaio?"
        expected = conversation_tokens(self.tok, history, prompt, 64)
        model = ROOT / MODEL_IDS["q80"]
        for requested, available in ((64, 22), (16, 16)):
            ids, reserve = response_prompt(model, ROOT / "tokenizer.bin", history, prompt, 64, requested)
            self.assertEqual(ids, expected)
            self.assertEqual(len(ids), 43)
            self.assertEqual(reserve, available)
            self.assertLessEqual(len(ids) + reserve - 1, 64)

    def test_full_current_turn_omits_whole_history(self):
        history = [{"role": "user", "content": "Oi!"}, {"role": "bot", "content": "Olá!"}]
        prompt = "Qual é o seu nome?"
        current = self.tok.encode(prompt)
        packed = pack_conversation(self.tok, history, prompt, len(current), answer_floor=4)
        self.assertEqual(packed.tokens, current)
        self.assertEqual((packed.included_pairs, packed.omitted_pairs), (0, 1))
        with self.assertRaises(ValueError):
            pack_conversation(self.tok, history, prompt, len(current) - 1, answer_floor=4)

    def test_missing_characters_use_real_vocabulary(self):
        tok = self.tok
        self.assertEqual(tok.encode("A\r\n\nB"), tok.encode("A B"))
        self.assertEqual(tok.encode("A\tB"), tok.encode("A B"))
        self.assertEqual(tok.encode("A…B"), tok.encode("A...B"))
        self.assertEqual(tok.encode("😊"), [tok.bos_id, tok.token_to_id[" "], tok.unk_id, tok.eos_id])

if __name__=='__main__':unittest.main()
