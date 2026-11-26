"""
Tokenizer BPE correto (portado do run.c do llama2.c).
Compativel com o modelo pre-treinado.
"""
import heapq
import struct


class Tokenizer:
    def __init__(self, path, vocab_size=32000):
        self.vocab_size = vocab_size
        with open(path, "rb") as f:
            self.max_token_length = int.from_bytes(f.read(4), "little")
            self.vocab = []
            self.vocab_scores = []
            for i in range(vocab_size):
                score = struct.unpack("f", f.read(4))[0]
                length = int.from_bytes(f.read(4), "little")
                token = f.read(length).decode("utf-8", errors="replace")
                self.vocab.append(token)
                self.vocab_scores.append(score)
        
        # Mapa string -> id (para lookup rapido)
        self.token_to_id = {tok: i for i, tok in enumerate(self.vocab)}

        # Cache de pares (a,b) -> id da fusao (ou -2 se nao funde)
        self._pcache = {}

        # Some Athena vocabularies use IDs 3..258 for Portuguese subwords.
        self.byte_ids = {b: self.token_to_id[f"<0x{b:02X}>"] for b in range(256)
                         if f"<0x{b:02X}>" in self.token_to_id}
        self.id_to_byte = {idx: b for b, idx in self.byte_ids.items()}
        self.bos_id = 1
        self.eos_id = 2
        self.unk_id = 0
    
    def _str_lookup(self, s):
        """Retorna id do token ou -1."""
        return self.token_to_id.get(s, -1)
    
    def encode(self, text, add_bos=True, add_eos=True):
        """Encode BPE correto (igual ao run.c)."""
        tokens = []
        
        if add_bos:
            tokens.append(self.bos_id)
        
        # dummy prefix (add_dummy_prefix = true)
        if text:
            dummy = self._str_lookup(" ")
            if dummy != -1:
                tokens.append(dummy)
        
        previous_missing_space = False
        for char in text:
            idx = self.token_to_id.get(char)
            if idx is not None:
                tokens.append(idx)
            else:
                raw = char.encode("utf-8")
                if self.byte_ids and all(b in self.byte_ids for b in raw):
                    tokens.extend(self.byte_ids[b] for b in raw)
                elif char.isspace():
                    if not previous_missing_space:
                        tokens.append(self.token_to_id[" "])
                    previous_missing_space = True
                    continue
                elif char == "…" and "." in self.token_to_id:
                    tokens.extend([self.token_to_id["."]] * 3)
                else:
                    tokens.append(self.unk_id)
            previous_missing_space = False

        tokens = self._merge(tokens)
        if add_eos:
            tokens.append(self.eos_id)
        
        return tokens
    
    def _merge(self, tokens):
        """Aplica os mesmos merges, com prioridade por score e posição original."""
        count = len(tokens)
        following = list(range(1, count)) + [-1]
        previous = list(range(-1, count - 1))
        revisions = [0] * count
        queue = []
        cache = self._pcache
        vocab = self.vocab
        lookup = self.token_to_id
        scores = self.vocab_scores

        def update(left):
            right = following[left]
            revisions[left] += 1
            if right == -1:
                return
            a, b = tokens[left], tokens[right]
            key = (a, b)
            merged = cache.get(key)
            if merged is None:
                merged = lookup.get(vocab[a] + vocab[b], -2)
                cache[key] = merged
            if merged >= 0 and scores[merged] > -1e10:
                heapq.heappush(queue, (-scores[merged], left, revisions[left], merged))

        for index in range(count - 1):
            update(index)
        while queue:
            _, left, revision, merged = heapq.heappop(queue)
            if revision != revisions[left]:
                continue
            right = following[left]
            tokens[left] = merged
            following[left] = following[right]
            if following[left] >= 0:
                previous[following[left]] = left
            revisions[right] += 1
            update(left)
            if previous[left] >= 0:
                update(previous[left])

        merged_tokens = []
        index = 0 if count else -1
        while index >= 0:
            merged_tokens.append(tokens[index])
            index = following[index]
        return merged_tokens

    def decode(self, ids):
        """Decode ordinary pieces and any real byte-fallback pieces in sequence."""
        text = bytearray()
        for value in ids:
            idx = int(value)
            if idx in (self.bos_id, self.eos_id):
                continue
            if idx in self.id_to_byte:
                text.append(self.id_to_byte[idx])
            else:
                text.extend(self.vocab[idx].encode("utf-8"))
        return text.decode("utf-8", errors="replace")


if __name__ == "__main__":
    import sys
    tok = Tokenizer(sys.argv[1] if len(sys.argv) > 1 else "tokenizer.bin")
    
    tests = [
        "O que é fotossíntese?",
        "letícia andou sobre o asfalto",
        "Pergunta: Como fazer café?",
    ]
    for text in tests:
        ids = tok.encode(text, add_bos=True, add_eos=False)
        decoded = tok.decode(ids)
        print(f"Texto: {text!r}")
        print(f"  Token IDs ({len(ids)}): {ids[:20]}")
        print(f"  Tokens: {[tok.vocab[i] for i in ids[:20]]}")
        print(f"  Decode: {decoded!r}")
        print()
