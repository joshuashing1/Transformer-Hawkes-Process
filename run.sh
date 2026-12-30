device=0
data=data_hawkes/
batch=4
n_head=4 # each encoder layer has n_h attention heads
n_layers=4 # n_l encoder layers
d_model=512
d_rnn=64
d_inner=1024
d_k=512
d_v=512
dropout=0.1
lr=1e-4
smooth=0.1
epoch=100
log=log.txt

# claim sizes (optional): set claim=1 if every event in the data has a claim size entry (see README)
claim=0
size_key=claim_size
size_embed=scale   # scale: X=(U Y~+Z)^T (default), add: X=(U Y+Z+C)^T, both
d_size=16          # only used for size_embed=add or both
size_weight=1.0
size_args=""
if [ "$claim" -eq 1 ]; then
    size_args="-use_claim_size -size_key $size_key -size_embed $size_embed -d_size $d_size -size_weight $size_weight"
fi

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$device python Main.py -data $data -batch $batch -n_head $n_head -n_layers $n_layers -d_model $d_model -d_rnn $d_rnn -d_inner $d_inner -d_k $d_k -d_v $d_v -dropout $dropout -lr $lr -smooth $smooth -epoch $epoch -log $log $size_args
