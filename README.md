# Transformer Hawkes Process

Source code for [Transformer Hawkes Process (ICML 2020)](https://arxiv.org/abs/2002.09291).

# Run the code

### Dependencies
* Python 3.7.
* [Anaconda](https://www.anaconda.com/) contains all the required packages.
* [PyTorch](https://pytorch.org/) version 1.4.0.

### Instructions
1. Put the data folder inside the root folder, modify the **data** entry in **run.sh** accordingly. The datasets are available [here](https://drive.google.com/drive/folders/0BwqmV0EcoUc8UklIR1BKV25YR1U?resourcekey=0-OrlU87jyc1m-dVMmY5aC4w&usp=sharing).
2. **bash run.sh** to run the code.

### Note
* Right now the code only supports single GPU training, but an extension to support multiple GPUs should be easy.
* The reported event time prediction RMSE and the time stamps provided in the datasets are not of the same unit, i.e., the provided time stamps can be in minutes, but the reported results are in hours.
* There are several factors that can be changed, beside the ones in **run.sh**:
  * In **Main.py**, function **train\_epoch**, the event time prediction squared error needs to be properly scaled to stabilize training. In the meantime, also scale the **diff** variable in function **time\_loss** in **Utils.py**.
  * In **Utils.py**, function **log_likelihood**, users can select whether to use numerical integration or Monte Carlo integration.
  * In **transformer/Models.py**, class **Transformer**, there is an optional recurrent layer. This  is inspired by the fact that additional recurrent layers can better capture the sequential context, as suggested in [this paper](https://arxiv.org/pdf/1904.09408.pdf). In reality, this may or may not help, depending on the dataset.

# Claim sizes

Every event can carry a claim size `c >= 0` (the loss amount of a claim, the severity of an incident, ...), as in the multivariate self-exciting processes with dependencies (MSPD) of [Hillairet, Peyrat and Reveillac (2025)](https://arxiv.org/abs/2503.15958). The sizes of past events then modulate how strongly they excite future events. This is optional and off by default; without `-use_claim_size` the code behaves as before.

### Data format
Each event dictionary gets one more entry, e.g. `'claim_size': 3.2` (the name is set by `-size_key`, default `claim_size`):
```
{'time_since_start': 1.7, 'time_since_last_event': 0.4, 'type_event': 1, 'claim_size': 3.2}
```
Without `-use_claim_size` the entry is ignored (all sizes are treated as 1). With it, a missing entry or a negative size raises an error.

### What changes in the model (`-use_claim_size`)
* **Input** (`-size_embed`, default `scale`):
  * `scale`: `X = (U Y~ + Z)^T`, where `Y~[k, j] = g(c_j) * 1{k = k_j}` is the one-hot type matrix with the claim size factor `g(c) = 1 + log(1 + c)` in place of the 1. So the claim size scales the embedding of the event type, `g(c_j) U k_j`, and no parameters are added. The offset 1 keeps the type of an event with a small claim (`g(0) = 1`, which gives back the original THP). `g` is in `size_factor` in `transformer/Models.py`.
  * `add`: `X = (U Y + Z + C)^T`, where `C` is a small MLP (`-d_size` hidden units) applied to `log(1 + c)` (`ClaimSizeEmbedding`).
  * `both`: `X = (U Y~ + Z + C)^T`.

  The two forms are not nested (scaling only stretches the type direction, adding gives an arbitrary shape in the size but no interaction with the type at the input), so which one is better is an empirical question. If the claim sizes are on a very large scale (the factor `g` then reaches 10 or more, while the temporal encoding has amplitude 1), divide them by a typical size, e.g. the mean, in the data.
* **Intensity**: the argument of the softplus of type `k` gets a direct term `gamma_k * log(1 + c)` (`Transformer.hidden_score`; `gamma` is initialized at 0). Its sign tells whether large claims excite (`> 0`) or inhibit (`< 0`) events of type `k`. The sizes of all past events also act through the hidden states.
* **Prediction**: a head predicts the next claim size on the `log(1 + c)` scale. Its squared error is added to the loss with weight `-size_weight`. The log reports the RMSE of this prediction (log scale) and, next to it, the RMSE of the baseline that predicts the mean `log(1 + c)` of the true next type. If sizes are independent of the past given the type, nothing can do much better than this baseline, so a clear gain over it means that sizes depend on the history.

### Try it on simulated data
`preprocess/simulate_mspd.py` simulates a marked Hawkes process whose excitation depends on the claim size with strength `-dependence` (0: no dependence, 1: proportional to the size):
```
python -m preprocess.simulate_mspd -out data/mspd_s1/ -dependence 1.0
python Main.py -data data/mspd_s1/ -use_claim_size -size_embed scale -batch_size 16 -d_model 64 -d_inner_hid 128 -d_k 16 -d_v 16
```
`python smoke_test.py` runs a quick consistency check on CPU (shapes, gradients, no look-ahead into future claim sizes).

### Notes
* With constant claim sizes `c_j = c`, the scaled input is the original input with `U` replaced by `g(c) U`, so the model is the original THP up to a reparametrization (`smoke_test.py` checks this).
* The code now falls back to the CPU if there is no GPU (`position_vec` in `transformer/Models.py` is a buffer instead of a tensor created on CUDA).
* Claim sizes follow the indexing already used for the event types, which is unchanged from the original code: the intensity at event `j` is computed from the hidden state of event `j` (see `log_likelihood` in `Utils.py`), which has already seen the type and the claim size of event `j`. The paper's `lambda(t_j | H_j)` uses the strict history instead.

# Reference

Please cite the following paper if you use this code.

```
@article{zuo2020transformer,
  title={Transformer Hawkes Process},
  author={Zuo, Simiao and Jiang, Haoming and Li, Zichong and Zhao, Tuo and Zha, Hongyuan},
  journal={arXiv preprint arXiv:2002.09291},
  year={2020}
}
```
