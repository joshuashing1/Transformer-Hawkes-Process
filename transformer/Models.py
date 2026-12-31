import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import transformer.Constants as Constants
from transformer.Layers import EncoderLayer

# models.py is the baseline script for the transformer model

def get_non_pad_mask(seq):
    """ Get the non-padding positions. """

    assert seq.dim() == 2
    return seq.ne(Constants.PAD).type(torch.float).unsqueeze(-1)


def transform_claim_size(claim_size):
    """
    Claim sizes are non-negative and typically heavy-tailed, so the model works with
    log(1 + c). Padded positions (c = 0) stay 0.
    """

    return torch.log1p(claim_size)


def size_factor(claim_size):
    """
    g(c) = 1 + log(1 + c) >= 1, the factor that scales the embedding of the event type:
    the entry of the type of event j in the matrix Y~ is g(c_j) instead of 1.
    The offset 1 keeps the type information of events with a small claim (g(0) = 1).
    Padded positions (c = 0) get 1, but their type embedding is 0 anyway.
    """

    return 1.0 + transform_claim_size(claim_size)


def get_attn_key_pad_mask(seq_k, seq_q):
    """ For masking out the padding part of key sequence. """

    # expand to fit the shape of key query attention matrix
    len_q = seq_q.size(1)
    padding_mask = seq_k.eq(Constants.PAD)
    padding_mask = padding_mask.unsqueeze(1).expand(-1, len_q, -1)  # b x lq x lk
    return padding_mask


def get_subsequent_mask(seq):
    """ For masking out the subsequent info, i.e., masked self-attention. """

    sz_b, len_s = seq.size()
    subsequent_mask = torch.triu(
        torch.ones((len_s, len_s), device=seq.device, dtype=torch.uint8), diagonal=1)
    subsequent_mask = subsequent_mask.unsqueeze(0).expand(sz_b, -1, -1)  # b x ls x ls
    return subsequent_mask


# how the claim size enters the input X of the self-attention:
#   scale: X = (U Y~ + Z)^T,      Y~[k, j] = g(c_j) 1{k = k_j}         (no extra parameters)
#   add:   X = (U Y + Z + C)^T,   C = MLP(log(1 + c))                  (additive claim size embedding)
#   both:  X = (U Y~ + Z + C)^T
SIZE_EMBED_MODES = ('scale', 'add', 'both')


class ClaimSizeEmbedding(nn.Module):
    """ Additive claim size embedding: R_+ -> R^d_model, via log(1 + c) and a small MLP. """

    def __init__(self, d_model, d_size):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, d_size),
            nn.Tanh(),
            nn.Linear(d_size, d_model),
        )

    def forward(self, claim_size, non_pad_mask):
        """
        Input: claim_size: batch*seq_len (raw claim sizes).
        Output: batch*seq_len*d_model.
        """

        out = self.net(transform_claim_size(claim_size).unsqueeze(-1))
        return out * non_pad_mask


class Encoder(nn.Module):
    """ A encoder model with self attention mechanism. """

    def __init__(
            self,
            num_types, d_model, d_inner,
            n_layers, n_head, d_k, d_v, dropout,
            use_claim_size=False, d_size=16, size_embed='scale'):
        super().__init__()

        assert size_embed in SIZE_EMBED_MODES, 'size_embed must be one of {}'.format(SIZE_EMBED_MODES)

        self.d_model = d_model
        self.size_embed = size_embed if use_claim_size else None

        # position vector, used for temporal encoding; a buffer so that it follows .to(device)
        self.register_buffer('position_vec', torch.tensor(
            [math.pow(10000.0, 2.0 * (i // 2) / d_model) for i in range(d_model)]))

        # event type embedding
        self.event_emb = nn.Embedding(num_types + 1, d_model, padding_idx=Constants.PAD)

        # additive claim size embedding C, only for size_embed 'add' and 'both'
        # (size_embed 'scale' has no extra parameters: X = (U Y~ + Z)^T with Y~[k, j] = g(c_j) 1{k = k_j})
        self.size_emb = None
        if self.size_embed in ('add', 'both'):
            self.size_emb = ClaimSizeEmbedding(d_model, d_size)

        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=False)
            for _ in range(n_layers)])

    def temporal_enc(self, time, non_pad_mask):
        """
        Input: batch*seq_len.
        Output: batch*seq_len*d_model.
        """

        result = time.unsqueeze(-1) / self.position_vec
        result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
        return result * non_pad_mask

    def forward(self, event_type, event_time, non_pad_mask, claim_size=None):
        """ Encode event sequences via masked self-attention. """

        # slf_attn_mask is where we cannot look, i.e., the future and the padding
        slf_attn_mask_subseq = get_subsequent_mask(event_type)
        slf_attn_mask_keypad = get_attn_key_pad_mask(seq_k=event_type, seq_q=event_type)
        slf_attn_mask_keypad = slf_attn_mask_keypad.type_as(slf_attn_mask_subseq)
        slf_attn_mask = (slf_attn_mask_keypad + slf_attn_mask_subseq).gt(0)

        # NOTE: edit claim size accordingly to the event type embedding.
        tem_enc = self.temporal_enc(event_time, non_pad_mask)
        enc_output = self.event_emb(event_type)  # U k_j for every event

        if self.size_embed is not None:
            assert claim_size is not None, 'the model uses claim sizes, but none were given'

            # scaled embedding: U k~_j = g(c_j) U k_j, i.e. X = (U Y~ + Z)^T
            if self.size_embed in ('scale', 'both'):
                enc_output = enc_output * size_factor(claim_size).unsqueeze(-1)

            # additive embedding: X = (U Y + Z + C)^T
            if self.size_embed in ('add', 'both'):
                enc_output = enc_output + self.size_emb(claim_size, non_pad_mask)

        for enc_layer in self.layer_stack:
            enc_output += tem_enc
            enc_output, _ = enc_layer(
                enc_output,
                non_pad_mask=non_pad_mask,
                slf_attn_mask=slf_attn_mask)
        return enc_output


class Predictor(nn.Module):
    """ Prediction of next event type. """

    def __init__(self, dim, num_types):
        super().__init__()

        self.linear = nn.Linear(dim, num_types, bias=False)
        nn.init.xavier_normal_(self.linear.weight) # weight initialization for event types and times prediction

    def forward(self, data, non_pad_mask):
        out = self.linear(data)
        out = out * non_pad_mask
        return out


class RNN_layers(nn.Module):
    """
    Optional recurrent layers. This is inspired by the fact that adding
    recurrent layers on top of the Transformer helps language modeling.
    """

    def __init__(self, d_model, d_rnn):
        super().__init__()

        self.rnn = nn.LSTM(d_model, d_rnn, num_layers=1, batch_first=True)
        self.projection = nn.Linear(d_rnn, d_model)

    def forward(self, data, non_pad_mask):
        lengths = non_pad_mask.squeeze(2).long().sum(1).cpu()
        pack_enc_output = nn.utils.rnn.pack_padded_sequence(
            data, lengths, batch_first=True, enforce_sorted=False)
        temp = self.rnn(pack_enc_output)[0]
        out = nn.utils.rnn.pad_packed_sequence(temp, batch_first=True)[0]

        out = self.projection(out)
        return out


class Transformer(nn.Module):
    """ A sequence to sequence model with attention mechanism. """

    def __init__(
            self,
            num_types, d_model=256, d_rnn=128, d_inner=1024,
            n_layers=4, n_head=4, d_k=64, d_v=64, dropout=0.1,
            use_claim_size=False, d_size=16, size_embed='scale'):
        super().__init__()

        self.encoder = Encoder(
            num_types=num_types,
            d_model=d_model,
            d_inner=d_inner,
            n_layers=n_layers,
            n_head=n_head,
            d_k=d_k,
            d_v=d_v,
            dropout=dropout,
            use_claim_size=use_claim_size,
            d_size=d_size,
            size_embed=size_embed,
        )

        self.num_types = num_types
        self.use_claim_size = use_claim_size

        # convert hidden vectors into a scalar
        self.linear = nn.Linear(d_model, num_types)

        # parameter for the weight of time difference
        self.alpha = nn.Parameter(torch.tensor(-0.1))

        # parameter for the softplus function
        self.beta = nn.Parameter(torch.tensor(1.0))

        # OPTIONAL recurrent layer, this sometimes helps
        self.rnn = RNN_layers(d_model, d_rnn)

        # prediction of next time stamp
        self.time_predictor = Predictor(d_model, 1)

        # prediction of next event type
        self.type_predictor = Predictor(d_model, num_types)

        if use_claim_size:
            # direct effect of the claim size on the intensity of each type (gamma_k in the paper);
            # zero initialization: training starts from the model without this term
            self.gamma = nn.Parameter(torch.zeros(num_types))

            # prediction of next claim size, on the log(1 + c) scale
            self.size_predictor = Predictor(d_model, 1)

    def hidden_score(self, data, claim_size=None):
        """
        Argument of the softplus in the intensity of every type:
        w_k^T h + b_k, plus gamma_k * log(1 + c) if claim sizes are used.
        Input: data: batch*seq_len*model_dim; claim_size: batch*seq_len.
        Output: batch*seq_len*num_types.
        """

        score = self.linear(data)
        if self.use_claim_size and claim_size is not None:
            score = score + self.gamma * transform_claim_size(claim_size).unsqueeze(-1)
        return score

    def forward(self, event_type, event_time, claim_size=None):
        """
        Return the hidden representations and predictions.
        For a sequence (l_1, l_2, ..., l_N), we predict (l_2, ..., l_N, l_{N+1}).
        Input: event_type: batch*seq_len;
               event_time: batch*seq_len;
               claim_size: batch*seq_len (only used if the model was built with use_claim_size).
        Output: enc_output: batch*seq_len*model_dim;
                type_prediction: batch*seq_len*num_classes (not normalized);
                time_prediction: batch*seq_len;
                size_prediction: batch*seq_len*1, log(1 + c) scale (None without claim sizes).
        """

        non_pad_mask = get_non_pad_mask(event_type)

        enc_output = self.encoder(
            event_type, event_time, non_pad_mask,
            claim_size if self.use_claim_size else None)
        enc_output = self.rnn(enc_output, non_pad_mask)

        time_prediction = self.time_predictor(enc_output, non_pad_mask)

        type_prediction = self.type_predictor(enc_output, non_pad_mask)

        size_prediction = None
        if self.use_claim_size:
            size_prediction = self.size_predictor(enc_output, non_pad_mask)

        return enc_output, (type_prediction, time_prediction, size_prediction)
