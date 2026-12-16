"""Tokenizer-only GGUF access: preview tokens without loading model weights."""
import ctypes as C
import llama_cpp.llama_cpp as L


class Tokenizer:
    def __init__(self, path):
        L.llama_backend_init()
        params = L.llama_model_default_params()
        params.vocab_only = True
        params.n_gpu_layers = 0
        self.model = L.llama_model_load_from_file(str(path).encode(), params)
        if not self.model:
            raise ValueError('Could not load the GGUF tokenizer.')
        self.vocab = L.llama_model_get_vocab(self.model)

    def close(self):
        if self.model:
            L.llama_model_free(self.model)
            self.model = None

    def tokenize(self, prompt):
        if not isinstance(prompt, str) or len(prompt.encode()) > 32768:
            raise ValueError('Prompt must be at most 32 KiB.')
        text = prompt.encode()
        buffer = (L.llama_token * (len(text) + 16))()
        count = L.llama_tokenize(self.vocab, text, len(text), buffer, len(buffer), True, False)
        if count < 0:
            raise ValueError('Tokenizer output exceeds its buffer.')
        return self.describe([int(t) for t in buffer[:count]])

    def piece(self, token):
        piece = C.create_string_buffer(256)
        size = L.llama_token_to_piece(self.vocab, token, piece, len(piece), 0, True)
        if size < 0:
            piece = C.create_string_buffer(-size)
            size = L.llama_token_to_piece(self.vocab, token, piece, len(piece), 0, True)
        return piece.raw[:max(0, size)].decode('utf-8', errors='replace')

    def is_eog(self, token):
        return L.llama_vocab_is_eog(self.vocab, token)

    def describe(self, ids):
        vocabulary = L.llama_vocab_n_tokens(self.vocab)
        if not isinstance(ids, list) or len(ids)>8192 or any(type(t) is not int or not 0<=t<vocabulary for t in ids):
            raise ValueError('Token cells must contain valid integer vocabulary IDs.')
        array = (L.llama_token*len(ids))(*ids)
        size = L.llama_detokenize(self.vocab,array,len(ids),None,0,True,False)
        buffer = C.create_string_buffer(max(1,abs(size)+1))
        size = L.llama_detokenize(self.vocab,array,len(ids),buffer,len(buffer),True,False)
        if size<0:
            raise ValueError('Could not decode this token chain.')
        return {'tokens':[{'id':t,'text':self.piece(t)} for t in ids],
                'text':buffer.raw[:size].decode('utf-8',errors='replace'),
                'context_limit':512,'vocabulary':vocabulary}
