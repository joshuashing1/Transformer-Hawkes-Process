import argparse
import numpy as np
import pickle
import time
import torch
import torch.nn as nn
import torch.optim as optim
import os
import csv

import transformer.Constants as Constants
import Utils

from preprocess.Dataset import get_dataloader
from transformer.Models import Transformer, SIZE_EMBED_MODES
from tqdm import tqdm


def prepare_dataloader(opt):
    """ Load data and prepare dataloader. """

    # FIXME: to edit function relevant to pickle file format
    def load_data(name, dict_name):
        with open(name, 'rb') as f:
            data = pickle.load(f, encoding='latin-1')
            num_types = data['dim_process']
            data = data[dict_name]
            return data, int(num_types)

    print('[Info] Loading train data...')
    train_data, num_types = load_data(opt.data + 'train.pkl', 'train')
    print('[Info] Loading dev data...')
    dev_data, _ = load_data(opt.data + 'dev.pkl', 'dev')
    print('[Info] Loading test data...')
    test_data, _ = load_data(opt.data + 'test.pkl', 'test')

    # claim sizes are only read from the data if requested
    size_key = opt.size_key if opt.use_claim_size else None
    trainloader = get_dataloader(train_data, opt.batch_size, shuffle=True, size_key=size_key)
    testloader = get_dataloader(test_data, opt.batch_size, shuffle=False, size_key=size_key)
    return trainloader, testloader, num_types


def train_epoch(model, training_data, optimizer, pred_loss_func, opt):
    """ Epoch operation in training phase. """

    model.train()

    total_event_ll = 0  # cumulative event log-likelihood
    total_time_se = 0  # cumulative time prediction squared-error
    total_event_rate = 0  # cumulative number of correct prediction
    total_num_event = 0  # number of total events
    total_num_pred = 0  # number of predictions
    total_size_se = 0  # cumulative claim size prediction squared-error (log(1 + c) scale)
    for batch in tqdm(training_data, mininterval=2,
                      desc='  - (Training)   ', leave=False):
        """ prepare data """
        event_time, time_gap, event_type, claim_size = map(lambda x: x.to(opt.device), batch)

        """ forward """
        optimizer.zero_grad()

        enc_out, prediction = model(event_type, event_time, claim_size)

        """ backward """
        # negative log-likelihood
        event_ll, non_event_ll = Utils.log_likelihood(model, enc_out, event_time, event_type, claim_size)
        event_loss = -torch.sum(event_ll - non_event_ll)

        # type prediction
        pred_loss, pred_num_event = Utils.type_loss(prediction[0], event_type, pred_loss_func)

        # time prediction
        se = Utils.time_loss(prediction[1], event_time)

        # SE is usually large, scale it to stabilize training
        scale_time_loss = 100
        loss = event_loss + pred_loss + se / scale_time_loss

        # claim size prediction
        if opt.use_claim_size:
            size_se = Utils.size_loss(prediction[2], event_type, claim_size)
            loss = loss + opt.size_weight * size_se
            total_size_se += size_se.item()

        loss.backward()

        """ update and print parameters """
        optimizer.step()

        """ note keeping """
        total_event_ll += -event_loss.item()
        total_time_se += se.item()
        total_event_rate += pred_num_event.item()
        total_num_event += event_type.ne(Constants.PAD).sum().item()
        # we do not predict the first event
        total_num_pred += event_type.ne(Constants.PAD).sum().item() - event_time.shape[0]

    rmse = np.sqrt(total_time_se / total_num_pred)
    size_rmse = np.sqrt(total_size_se / total_num_pred) if opt.use_claim_size else None
    return total_event_ll / total_num_event, total_event_rate / total_num_pred, rmse, size_rmse


def eval_epoch(model, validation_data, pred_loss_func, opt, size_means=None):
    """ Epoch operation in evaluation phase. """

    model.eval()

    total_event_ll = 0  # cumulative event log-likelihood
    total_time_se = 0  # cumulative time prediction squared-error
    total_event_rate = 0  # cumulative number of correct prediction
    total_num_event = 0  # number of total events
    total_num_pred = 0  # number of predictions
    total_size_se = 0  # cumulative claim size prediction squared-error (log(1 + c) scale)
    total_base_se = 0  # same for the baseline that predicts the type-wise mean claim size
    with torch.no_grad():
        for batch in tqdm(validation_data, mininterval=2,
                          desc='  - (Validation) ', leave=False):
            """ prepare data """
            event_time, time_gap, event_type, claim_size = map(lambda x: x.to(opt.device), batch)

            """ forward """
            enc_out, prediction = model(event_type, event_time, claim_size)

            """ compute loss """
            event_ll, non_event_ll = Utils.log_likelihood(model, enc_out, event_time, event_type, claim_size)
            event_loss = -torch.sum(event_ll - non_event_ll)
            _, pred_num = Utils.type_loss(prediction[0], event_type, pred_loss_func)
            se = Utils.time_loss(prediction[1], event_time)

            if opt.use_claim_size:
                total_size_se += Utils.size_loss(prediction[2], event_type, claim_size).item()
                total_base_se += Utils.size_baseline_loss(event_type, claim_size, size_means).item()

            """ note keeping """
            total_event_ll += -event_loss.item()
            total_time_se += se.item()
            total_event_rate += pred_num.item()
            total_num_event += event_type.ne(Constants.PAD).sum().item()
            total_num_pred += event_type.ne(Constants.PAD).sum().item() - event_time.shape[0]

    rmse = np.sqrt(total_time_se / total_num_pred)
    size_rmse, base_rmse = None, None
    if opt.use_claim_size:
        size_rmse = np.sqrt(total_size_se / total_num_pred)
        base_rmse = np.sqrt(total_base_se / total_num_pred)
    return total_event_ll / total_num_event, total_event_rate / total_num_pred, rmse, size_rmse, base_rmse


def train(model, training_data, validation_data, optimizer, scheduler, pred_loss_func, opt, size_means=None):
    """ Start training. """

    valid_event_losses = []  # validation log-likelihood
    valid_pred_losses = []  # validation event type prediction accuracy
    valid_rmse = []  # validation event time prediction RMSE
    for epoch_i in range(opt.epoch):
        epoch = epoch_i + 1
        print('[ Epoch', epoch, ']')

        start = time.time()
        train_event, train_type, train_time, train_size = train_epoch(
            model, training_data, optimizer, pred_loss_func, opt)
        print('  - (Training)    loglikelihood: {ll: 8.5f}, '
              'accuracy: {type: 8.5f}, RMSE: {rmse: 8.5f}, '
              'elapse: {elapse:3.3f} min'
              .format(ll=train_event, type=train_type, rmse=train_time, elapse=(time.time() - start) / 60))
        if opt.use_claim_size:
            print('                  claim size RMSE (log scale): {size: 8.5f}'.format(size=train_size))

        start = time.time()
        valid_event, valid_type, valid_time, valid_size, valid_base = eval_epoch(
            model, validation_data, pred_loss_func, opt, size_means)
        print('  - (Testing)     loglikelihood: {ll: 8.5f}, '
              'accuracy: {type: 8.5f}, RMSE: {rmse: 8.5f}, '
              'elapse: {elapse:3.3f} min'
              .format(ll=valid_event, type=valid_type, rmse=valid_time, elapse=(time.time() - start) / 60))
        if opt.use_claim_size:
            print('                  claim size RMSE (log scale): {size: 8.5f}, '
                  'type-mean baseline: {base: 8.5f}'.format(size=valid_size, base=valid_base))

        valid_event_losses += [valid_event]
        valid_pred_losses += [valid_type]
        valid_rmse += [valid_time]
        print('  - [Info] Maximum ll: {event: 8.5f}, '
              'Maximum accuracy: {pred: 8.5f}, Minimum RMSE: {rmse: 8.5f}'
              .format(event=max(valid_event_losses), pred=max(valid_pred_losses), rmse=min(valid_rmse)))

        # logging
        with open(opt.log, 'a') as f:
            f.write('{epoch}, {ll: 8.5f}, {acc: 8.5f}, {rmse: 8.5f}'
                    .format(epoch=epoch, ll=valid_event, acc=valid_type, rmse=valid_time))
            if opt.use_claim_size:
                f.write(', {size: 8.5f}, {base: 8.5f}'.format(size=valid_size, base=valid_base))
            f.write('\n')

        scheduler.step()


def main():
    """ Main function. """

    parser = argparse.ArgumentParser()

    parser.add_argument('-data', required=True)

    parser.add_argument('-epoch', type=int, default=30)
    parser.add_argument('-batch_size', type=int, default=16)

    parser.add_argument('-d_model', type=int, default=64)
    parser.add_argument('-d_rnn', type=int, default=256)
    parser.add_argument('-d_inner_hid', type=int, default=128)
    parser.add_argument('-d_k', type=int, default=16)
    parser.add_argument('-d_v', type=int, default=16)

    parser.add_argument('-n_head', type=int, default=4)
    parser.add_argument('-n_layers', type=int, default=4)

    parser.add_argument('-dropout', type=float, default=0.1)
    parser.add_argument('-lr', type=float, default=1e-4)
    parser.add_argument('-smooth', type=float, default=0.1)

    parser.add_argument('-log', type=str, default='log.txt')

    # claim sizes (optional)
    parser.add_argument('-use_claim_size', action='store_true',
                        help='use the claim size of every event as an input of the model')
    parser.add_argument('-size_key', type=str, default='claim_size',
                        help='name of the claim size entry of each event in the data')
    parser.add_argument('-size_embed', type=str, default='scale', choices=SIZE_EMBED_MODES,
                        help="how the claim size enters the input: 'scale' (X = (U Y~ + Z)^T, the claim size "
                             "scales the type embedding), 'add' (X = (U Y + Z + C)^T, additive embedding C) "
                             "or 'both'")
    parser.add_argument('-d_size', type=int, default=16,
                        help="hidden width of the additive claim size embedding network ('add' and 'both' only)")
    parser.add_argument('-size_weight', type=float, default=1.0,
                        help='weight of the claim size prediction loss')

    opt = parser.parse_args()

    # default device is CUDA, fall back to CPU if there is none
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # setup the log file
    with open(opt.log, 'w') as f:
        f.write('Epoch, Log-likelihood, Accuracy, RMSE')
        if opt.use_claim_size:
            f.write(', Size-RMSE, Size-baseline-RMSE')
        f.write('\n')

    print('[Info] parameters: {}'.format(opt))

    """ prepare dataloader """
    trainloader, testloader, num_types = prepare_dataloader(opt)

    """ prepare model """
    model = Transformer(
        num_types=num_types,
        d_model=opt.d_model,
        d_rnn=opt.d_rnn,
        d_inner=opt.d_inner_hid,
        n_layers=opt.n_layers,
        n_head=opt.n_head,
        d_k=opt.d_k,
        d_v=opt.d_v,
        dropout=opt.dropout,
        use_claim_size=opt.use_claim_size,
        d_size=opt.d_size,
        size_embed=opt.size_embed,
    )
    model.to(opt.device)

    """ optimizer and scheduler """
    optimizer = optim.Adam(filter(lambda x: x.requires_grad, model.parameters()),
                           opt.lr, betas=(0.9, 0.999), eps=1e-05)
    scheduler = optim.lr_scheduler.StepLR(optimizer, 10, gamma=0.5)

    """ prediction loss function, either cross entropy or label smoothing """
    if opt.smooth > 0:
        pred_loss_func = Utils.LabelSmoothingLoss(opt.smooth, num_types, ignore_index=-1)
    else:
        pred_loss_func = nn.CrossEntropyLoss(ignore_index=-1, reduction='none')

    """ number of parameters """
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('[Info] Number of parameters: {}'.format(num_params))

    """ mean claim size of every type on the training data, for the baseline of the size prediction """
    size_means = None
    if opt.use_claim_size:
        size_means = Utils.type_size_means(trainloader, num_types).to(opt.device)

    """ train the model """
    train(model, trainloader, testloader, optimizer, scheduler, pred_loss_func, opt, size_means)


if __name__ == '__main__':
    main()
