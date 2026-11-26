"""Bounded conversation prompts in the same turn format as SFTDataset.

No role-name text is injected: the training data uses BOS + content/EOS per turn.
Old complete user/assistant pairs are dropped together when context fills.
"""
from dataclasses import dataclass
from functools import lru_cache
import struct
from .tokenizer_bpe import Tokenizer


@lru_cache(maxsize=1)
def get_tokenizer(path):
    return Tokenizer(path)


def context_length(model_path):
    with open(model_path, 'rb') as f:
        header = f.read(36)
    offset = 8 if header[:4] == struct.pack('<I', 0x616b3432) else 0
    if len(header) < offset + 28:
        raise ValueError('Cabecalho do modelo incompleto')
    length = struct.unpack_from('<7i', header, offset)[6]
    if length < 4:
        raise ValueError('Contexto do modelo invalido')
    return length


def conversation_budget(window, requested=0):
    limit = min(requested or window, window)
    reserve = min(64, max(1, limit // 4))
    return limit - reserve, reserve


@dataclass
class ConversationContext:
    tokens: list[int]
    included_pairs: int
    omitted_pairs: int


def pack_conversation(tok, history, prompt, window, answer_floor=1):
    if not isinstance(history, list):
        raise ValueError('Historico deve ser uma lista de mensagens')
    if window < 2:
        raise ValueError('Aumente o limite de tokens para usar memoria')
    pairs, pending = [], None
    for message in history:
        if not isinstance(message, dict) or not isinstance(message.get('content'), str):
            raise ValueError('Mensagem de historico invalida')
        role, content = message.get('role'), message['content'].strip()
        if role == 'user':
            pending = content or None
        elif role in ('assistant', 'bot') and pending and content:
            pairs.append((pending, content)); pending = None
    current = tok.encode(prompt.strip(), add_bos=True, add_eos=True)
    if len(current) > window:
        raise ValueError(f'Mensagem tem {len(current)} tokens; cabem {window} na janela')
    # The first response token comes from the logits at the last input position.
    # A nearly full current message still gets its remaining response capacity.
    budget = max(len(current), window - answer_floor + 1)
    # Each prior turn uses an independent dummy prefix, exactly as in SFTDataset.
    suffix, used = [], len(current)
    for user, assistant in reversed(pairs):
        ids = tok.encode(user, add_bos=False, add_eos=True)
        ids += tok.encode(assistant, add_bos=False, add_eos=True)
        if used + len(ids) > budget:
            break
        suffix.append(ids); used += len(ids)
    result = [tok.bos_id]
    for ids in reversed(suffix):
        result.extend(ids)
    result.extend(current[1:])
    return ConversationContext(result, len(suffix), len(pairs) - len(suffix))


def conversation_tokens(tok, history, prompt, budget):
    return pack_conversation(tok, history, prompt, budget).tokens
