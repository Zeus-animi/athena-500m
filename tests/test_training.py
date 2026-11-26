import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from model import ModelArgs, Transformer
import finetune
import pretok
from llama2c_io import export_model
from tokenizer_bpe import Tokenizer

torch.set_num_threads(1)

class TrainingTests(unittest.TestCase):
    def test_masked_projection_loss_and_gradients(self):
        torch.manual_seed(42)
        args = ModelArgs(dim=32, hidden_dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
                         vocab_size=320, max_seq_len=16, dropout=0)
        a, b = Transformer(args), Transformer(args)
        b.load_state_dict(a.state_dict())
        x = torch.randint(0, 320, (2, 16)); y = torch.randint(0,320,(2,16))
        y[:,:8] = -1; y[1,13:] = -1
        a(x,y);a.last_loss.backward()
        b(x,y,loss_only=True);b.last_loss.backward()
        torch.testing.assert_close(a.last_loss,b.last_loss,atol=1e-6,rtol=1e-6)
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-5)
        with self.assertRaises(ValueError): b(x,torch.full_like(y,-1),loss_only=True)

    def test_depth_expansion_preserves_existing_predictions(self):
        args = ModelArgs(dim=32, hidden_dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
                         vocab_size=320, max_seq_len=32)
        model = Transformer(args).eval()
        ids = torch.randint(0, 320, (2, 19))
        with torch.no_grad():
            expected = model(ids)
            finetune.expand_depth(model, 5)
            torch.testing.assert_close(model(ids), expected, atol=0, rtol=0)
        self.assertEqual(model.n_layers, 5)
        self.assertEqual([block.layer_id for block in model.layers], list(range(5)))
        model(ids).square().sum().backward()
        self.assertGreater(model.layers[1].attention.wo.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.layers[1].feed_forward.w2.weight.grad.abs().sum().item(), 0)

    def test_memory_labels_supervise_only_final_answer(self):
        tok = Tokenizer(str(ROOT / 'tokenizer.bin'))
        messages = [
            {'role': 'user', 'content': 'Escolhi azul.'},
            {'role': 'assistant', 'content': 'Anotado.'},
            {'role': 'user', 'content': 'Que cor escolhi?'},
            {'role': 'assistant', 'content': 'Azul.'},
        ]
        row = {'messages': messages, 'last_assistant_only': True}
        x, y = pretok.encode_sft(row, tok, 1024)
        expected = tok.encode('Azul.', add_bos=False, add_eos=True)
        self.assertEqual([token for token in y if token != -1], expected)
        data = [(torch.tensor(x), torch.tensor(y))]
        ids, labels = finetune.crop_batch(data)
        self.assertLess(ids.shape[-1], 1024)
        self.assertEqual(labels[0, labels[0] != -1].tolist(), expected)

    def test_memmap_validation_and_limit(self):
        with tempfile.TemporaryDirectory() as d:
            x,y=Path(d)/'x.dat',Path(d)/'y.dat'
            np.zeros((3,8),np.int16).tofile(x);np.zeros((3,8),np.int16).tofile(y)
            self.assertEqual(len(finetune.MemmapDataset(x,y,8,max_examples=2)),2)
            y.write_bytes(b'bad')
            with self.assertRaises(ValueError):finetune.MemmapDataset(x,y,8)

    def test_pretok_matches_lazy(self):
        tok=Tokenizer(str(ROOT/'tokenizer.bin'));pretok._tok=tok
        examples=[{'instruction':'Quanto é 2 + 2?', 'output':'4.'},
                  {'messages':[{'role':'user','content':'Olá!'}, {'role':'assistant','content':'Olá, tudo bem?'}]}]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'data.jsonl';path.write_text('\n'.join(json.dumps(e) for e in examples))
            ds=finetune.SFTDataset(path,tok)
            for i,e in enumerate(examples):
                x,y=pretok._enc(e);a,b=ds[i]
                np.testing.assert_array_equal(x,a.numpy());np.testing.assert_array_equal(y,b.numpy())
            self.assertIsNone(pretok._enc({'messages':[{'role':'user','content':'Sem resposta'}]}))
            with self.assertRaises(json.JSONDecodeError):pretok.work(b'bad json')

    def test_partial_accumulation_small_cpu_training(self):
        cfg=dict(dim=32,hidden_dim=64,n_layers=1,n_heads=4,n_kv_heads=4,vocab_size=32000,seq_len=32)
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);src=d/'base.bin';data=d/'train.jsonl';out=d/'out'
            model=Transformer(ModelArgs(dim=32,hidden_dim=64,n_layers=1,n_heads=4,n_kv_heads=4,vocab_size=32000,max_seq_len=32))
            export_model(model,src,cfg)
            data.write_text('\n'.join(json.dumps({'instruction':'Oi','output':'Olá!'}) for _ in range(5)))
            # Stale legacy cache must not override the requested JSONL dataset.
            (d/'x.dat').write_bytes(b'bad');(d/'y.dat').write_bytes(b'bad')
            argv=['finetune.py','--model',str(src),'--data',str(data),'--tokenizer',str(ROOT/'tokenizer.bin'),
                  '--out_dir',str(out),'--epochs','1','--batch_size','2','--grad_accum','2','--device','cpu','--workers','0']
            with patch.object(finetune,'CFG',cfg),patch.object(sys,'argv',argv):finetune.main()
            ck=torch.load(out/'ckpt_epoch1.pt',map_location='cpu',weights_only=True)
            self.assertEqual(ck['step'],2)
            self.assertTrue(all(torch.isfinite(v).all() for v in ck['model'].values()))
            self.assertTrue((out/'final_model_sft.bin').exists())

if __name__=='__main__':unittest.main()
