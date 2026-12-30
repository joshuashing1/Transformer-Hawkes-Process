"""
Simulate marked multivariate Hawkes processes in which the excitation depends on the claim size,
i.e., a multivariate self-exciting process with dependencies (MSPD), with exponential kernels:

    lambda_k(t) = mu_k + sum_{j: t_j < t} alpha[k, k_j] * exp(-beta * (t - t_j)) * b_{k_j}(c_j),
    c_j ~ LogNormal(size_mu[k_j], size_sigma[k_j]),
    b_k(c) = (1 - s) + s * c / E[c_k],

where E[c_k] is the mean claim size of type k and s = `dependence` in [0, 1].
  * s = 0: the claim size has no effect on the intensity (a compound Hawkes process);
  * s = 1: the excitation is proportional to the claim size.
Since E[b_k(c)] = 1 for every s, the branching matrix is alpha / beta whatever s is, so the processes
with different s are comparable (the average number of offspring does not change, only how it
depends on the size of the parent).

The output follows the format read by Main.py: one pickle per split, each a dictionary
{'dim_process': K, '<split>': [sequence, ...]}, where a sequence is a list of dictionaries with
time_since_start, time_since_last_event, type_event (0-based) and claim_size.

Example:
    python -m preprocess.simulate_mspd -out data/mspd_s1/ -dependence 1.0
    python -m preprocess.simulate_mspd -out data/mspd_s0/ -dependence 0.0
and then train with -data data/mspd_s1/ -use_claim_size.
"""

import argparse
import os
import pickle

import numpy as np


def make_params(num_types, rng, branching=0.6):
    """ Random parameters; the spectral radius of the branching matrix alpha / beta is `branching`. """

    mu = rng.uniform(0.1, 0.3, size=num_types)
    beta = 1.0
    alpha = rng.uniform(0.0, 1.0, size=(num_types, num_types))
    alpha *= branching * beta / np.max(np.abs(np.linalg.eigvals(alpha)))

    size_mu = rng.uniform(-0.5, 0.5, size=num_types)
    size_sigma = np.full(num_types, 0.75)
    size_mean = np.exp(size_mu + 0.5 * size_sigma ** 2)
    return {'mu': mu, 'alpha': alpha, 'beta': beta,
            'size_mu': size_mu, 'size_sigma': size_sigma, 'size_mean': size_mean}


def simulate_sequence(rng, params, horizon, max_events, dependence):
    """ Ogata's thinning; the total intensity decreases between events, so it is its own bound. """

    mu, alpha, beta = params['mu'], params['alpha'], params['beta']
    num_types = len(mu)

    events = []
    t = 0.0
    last = 0.0
    excite = np.zeros(num_types)  # excitation of every type at time t
    while len(events) < max_events:
        bound = (mu + excite).sum()
        wait = rng.exponential(1.0 / bound)
        t_new = t + wait
        if t_new > horizon:
            break

        excite = excite * np.exp(-beta * wait)
        t = t_new
        rate = mu + excite
        if rng.uniform() * bound <= rate.sum():
            k = rng.choice(num_types, p=rate / rate.sum())
            c = rng.lognormal(params['size_mu'][k], params['size_sigma'][k])
            b = (1.0 - dependence) + dependence * c / params['size_mean'][k]
            excite = excite + alpha[:, k] * b
            events.append({'time_since_start': t,
                           'time_since_last_event': t - last,
                           'type_event': int(k),
                           'claim_size': float(c)})
            last = t
    return events


def simulate_dataset(num_types, num_seq, horizon=50.0, max_events=100, dependence=1.0,
                     branching=0.6, min_events=3, seed=0, params=None):
    """ Returns (list of sequences, parameters). Sequences with fewer than min_events are redrawn. """

    rng = np.random.RandomState(seed)
    if params is None:
        params = make_params(num_types, rng, branching)

    sequences = []
    while len(sequences) < num_seq:
        seq = simulate_sequence(rng, params, horizon, max_events, dependence)
        if len(seq) >= min_events:
            sequences.append(seq)
    return sequences, params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-out', required=True, help='output folder, e.g. data/mspd_s1/')
    parser.add_argument('-num_types', type=int, default=3)
    parser.add_argument('-num_train', type=int, default=2000)
    parser.add_argument('-num_dev', type=int, default=200)
    parser.add_argument('-num_test', type=int, default=500)
    parser.add_argument('-horizon', type=float, default=50.0)
    parser.add_argument('-max_events', type=int, default=100)
    parser.add_argument('-dependence', type=float, default=1.0,
                        help='s in [0, 1]: 0 = claim size does not affect the intensity, 1 = proportional')
    parser.add_argument('-branching', type=float, default=0.6,
                        help='spectral radius of the branching matrix, must be < 1')
    parser.add_argument('-seed', type=int, default=0)
    opt = parser.parse_args()

    assert 0.0 <= opt.dependence <= 1.0, '-dependence must be in [0, 1]'
    assert 0.0 < opt.branching < 1.0, '-branching must be in (0, 1)'

    os.makedirs(opt.out, exist_ok=True)

    # the parameters are shared by the three splits, which only differ in the random seed
    params = make_params(opt.num_types, np.random.RandomState(opt.seed), opt.branching)
    for offset, (name, num) in enumerate([('train', opt.num_train), ('dev', opt.num_dev),
                                          ('test', opt.num_test)]):
        sequences, _ = simulate_dataset(
            opt.num_types, num, opt.horizon, opt.max_events, opt.dependence, opt.branching,
            seed=opt.seed + 1 + offset, params=params)
        with open(os.path.join(opt.out, name + '.pkl'), 'wb') as f:
            pickle.dump({'dim_process': opt.num_types, name: sequences}, f)

        lengths = [len(s) for s in sequences]
        sizes = [e['claim_size'] for s in sequences for e in s]
        print('[Info] {}: {} sequences, {:.1f} events per sequence, mean claim size {:.2f}'
              .format(name, num, float(np.mean(lengths)), float(np.mean(sizes))))

    with open(os.path.join(opt.out, 'params.pkl'), 'wb') as f:
        pickle.dump(params, f)


if __name__ == '__main__':
    main()
