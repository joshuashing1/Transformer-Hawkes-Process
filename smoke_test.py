"""
Quick check of the claim size code (runs on CPU in a few seconds):  python smoke_test.py

It simulates a small MSPD dataset, builds a tiny model for each way of using the claim size
(-size_embed scale / add / both) and checks shapes, finite losses, gradients and that the model does not
look into the future. It also checks that the model without claim sizes ignores them, that the scaled
embedding with a constant claim size is the original THP with U replaced by g(c) U, and that the row-wise
implementation equals the matrix form X = (U Y~ + Z)^T of the paper.
"""

import numpy as np
import torch

import Utils
import transformer.Constants as Constants
from preprocess.Dataset import get_dataloader
from preprocess.simulate_mspd import simulate_dataset
from transformer.Models import Transformer, size_factor


def build(num_types, size_embed):
    """ size_embed: None (model without claim sizes), 'scale', 'add' or 'both'. """
    torch.manual_seed(0)
    model = Transformer(
        num_types=num_types, d_model=16, d_rnn=8, d_inner=32, n_layers=2, n_head=2,
        d_k=8, d_v=8, dropout=0.0, use_claim_size=size_embed is not None, d_size=8,
        size_embed=size_embed or 'scale')
    model.eval()
    return model


def check_mode(size_embed, num_types, loader, event_type, event_time, claim_size, non_pad):
    batch, length = event_type.shape
    model = build(num_types, size_embed)
    enc, (type_pred, time_pred, size_pred) = model(event_type, event_time, claim_size)
    assert enc.shape == (batch, length, 16)
    assert type_pred.shape == (batch, length, num_types)
    assert size_pred.shape == (batch, length, 1)

    event_ll, non_event_ll = Utils.log_likelihood(model, enc, event_time, event_type, claim_size)
    size_se = Utils.size_loss(size_pred, event_type, claim_size)
    means = Utils.type_size_means(loader, num_types)
    base_se = Utils.size_baseline_loss(event_type, claim_size, means)
    for name, value in [('event_ll', event_ll), ('non_event_ll', non_event_ll),
                        ('size_se', size_se), ('base_se', base_se)]:
        assert torch.isfinite(value).all(), name

    # gradients reach the claim size parameters (gamma starts at 0, but its gradient is not 0)
    loss = -torch.sum(event_ll - non_event_ll) + size_se
    loss.backward()
    assert model.gamma.grad is not None and model.gamma.grad.abs().sum() > 0
    assert model.size_predictor.linear.weight.grad.abs().sum() > 0
    assert model.encoder.event_emb.weight.grad.abs().sum() > 0
    if size_embed == 'scale':
        assert model.encoder.size_emb is None  # no extra parameters in the input
    else:
        assert model.encoder.size_emb.net[0].weight.grad.abs().sum() > 0

    # the hidden state depends on the claim sizes of the past ...
    n0 = int(non_pad[0].sum())
    assert n0 >= 3
    changed = claim_size.clone()
    changed[0, 0] *= 10
    enc2, _ = model(event_type, event_time, changed)
    assert not torch.allclose(enc[0, 1:n0], enc2[0, 1:n0], atol=1e-6), 'past claim size has no effect'

    # ... but never on the claim sizes of the future
    changed = claim_size.clone()
    changed[0, n0 - 1] *= 10
    enc3, _ = model(event_type, event_time, changed)
    assert torch.allclose(enc[0, :n0 - 1], enc3[0, :n0 - 1], atol=1e-6), 'the model looks into the future'
    return model, enc, changed


def main():
    num_types = 3
    data, _ = simulate_dataset(num_types, 32, horizon=20.0, max_events=40, dependence=1.0, seed=0)
    loader = get_dataloader(data, 8, shuffle=False, size_key='claim_size')
    event_time, _, event_type, claim_size = next(iter(loader))
    non_pad = event_type.ne(Constants.PAD)

    assert claim_size.shape == event_type.shape
    assert (claim_size[~non_pad] == 0).all() and (claim_size[non_pad] > 0).all()

    # ---- models with claim sizes: scale X=(U Y~+Z)^T, add X=(U Y+Z+C)^T, both ----
    for size_embed in ['scale', 'add', 'both']:
        model, enc, changed = check_mode(
            size_embed, num_types, loader, event_type, event_time, claim_size, non_pad)
        print('[Info] size_embed={}: ok'.format(size_embed))
        if size_embed == 'scale':
            scaled_model, scaled_enc = model, enc

    # ---- model without claim sizes: the sizes passed in must be ignored ----
    plain = build(num_types, None)
    out_a, pred_a = plain(event_type, event_time, claim_size)
    out_b, pred_b = plain(event_type, event_time, claim_size * 10)
    assert torch.allclose(out_a, out_b) and pred_a[2] is None
    ll_a = Utils.log_likelihood(plain, out_a, event_time, event_type, claim_size)
    ll_b = Utils.log_likelihood(plain, out_a, event_time, event_type)
    assert torch.allclose(ll_a[0], ll_b[0])

    # ---- scaled embedding with constant claim size c0: the factor g(c0) is absorbed into U ----
    # (the model without sizes, with U replaced by g(c0) U, must give the same hidden states)
    c0 = 3.0
    const_size = torch.where(non_pad, torch.full_like(claim_size, c0), torch.zeros_like(claim_size))
    enc_const, _ = scaled_model(event_type, event_time, const_size)
    plain.load_state_dict(scaled_model.state_dict(), strict=False)
    with torch.no_grad():
        plain.encoder.event_emb.weight.mul_(float(size_factor(torch.tensor(c0))))
    enc_plain, _ = plain(event_type, event_time)
    assert torch.allclose(enc_const, enc_plain, atol=1e-4), 'scaled embedding with c = const is not U -> g(c) U'

    # ---- the matrix form X = (U Y~ + Z)^T of the paper equals the row-wise implementation ----
    emb = scaled_model.encoder.event_emb.weight[1:].t()  # M x K, the matrix U (column k = type k)
    Y_tilde = torch.zeros(num_types, event_type.shape[1])
    ids = event_type[0]
    for j in range(event_type.shape[1]):
        if ids[j] != Constants.PAD:
            Y_tilde[ids[j] - 1, j] = size_factor(claim_size[0, j])
    rows = scaled_model.encoder.event_emb(event_type)[0] * size_factor(claim_size[0]).unsqueeze(-1)
    assert torch.allclose((emb @ Y_tilde).t(), rows, atol=1e-6)

    # ---- information only: does the likelihood of event j see its own claim size? ----
    ll_own = Utils.log_likelihood(scaled_model, scaled_enc, event_time, event_type, claim_size)[0]
    enc4, _ = scaled_model(event_type, event_time, changed)
    ll_chg = Utils.log_likelihood(scaled_model, enc4, event_time, event_type, changed)[0]
    print('[Info] event log-likelihood of the last event depends on its own claim size:',
          not torch.allclose(ll_own[0], ll_chg[0]))

    print('smoke test passed')


if __name__ == '__main__':
    main()
