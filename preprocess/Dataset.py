import numpy as np
import torch
import torch.utils.data

from transformer import Constants


class EventData(torch.utils.data.Dataset):
    """ Event stream dataset. """

    def __init__(self, data, size_key=None):
        """
        Data should be a list of event streams; each event stream is a list of dictionaries;
        each dictionary contains: time_since_start, time_since_last_event, type_event

        Claim sizes (optional): if size_key is given (e.g. 'claim_size'), each dictionary must
        also contain a non-negative claim size under that key. If size_key is None, every event
        gets claim size 1, i.e., the data are treated as unmarked.
        """
        self.time = [[elem['time_since_start'] for elem in inst] for inst in data]
        self.time_gap = [[elem['time_since_last_event'] for elem in inst] for inst in data]
        # plus 1 since there could be event type 0, but we use 0 as padding
        self.event_type = [[elem['type_event'] + 1 for elem in inst] for inst in data]

        if size_key is None:
            self.claim_size = [[1.0 for _ in inst] for inst in data]
        else:
            try:
                self.claim_size = [[float(elem[size_key]) for elem in inst] for inst in data]
            except KeyError:
                raise KeyError("claim sizes requested, but some events have no '{}' entry; "
                               "add it to the data or change -size_key".format(size_key))
            smallest = min((min(inst) for inst in self.claim_size if len(inst) > 0), default=0.0)
            if smallest < 0:
                raise ValueError('claim sizes must be non-negative (found {})'.format(smallest))

        self.length = len(data)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        """ Each returned element is a list, which represents an event stream """
        return self.time[idx], self.time_gap[idx], self.event_type[idx], self.claim_size[idx]


def pad_time(insts):
    """ Pad the instance to the max seq length in batch. """

    max_len = max(len(inst) for inst in insts)

    batch_seq = np.array([
        inst + [Constants.PAD] * (max_len - len(inst))
        for inst in insts])

    return torch.tensor(batch_seq, dtype=torch.float32)


def pad_type(insts):
    """ Pad the instance to the max seq length in batch. """

    max_len = max(len(inst) for inst in insts)

    batch_seq = np.array([
        inst + [Constants.PAD] * (max_len - len(inst))
        for inst in insts])

    return torch.tensor(batch_seq, dtype=torch.long)


def collate_fn(insts):
    """ Collate function, as required by PyTorch. """

    time, time_gap, event_type, claim_size = list(zip(*insts))
    time = pad_time(time)
    time_gap = pad_time(time_gap)
    event_type = pad_type(event_type)
    # padded positions get claim size 0 (they are masked out downstream)
    claim_size = pad_time(claim_size)
    return time, time_gap, event_type, claim_size


def get_dataloader(data, batch_size, shuffle=True, size_key=None):
    """ Prepare dataloader. size_key: name of the claim size entry of each event, or None. """

    ds = EventData(data, size_key=size_key)
    dl = torch.utils.data.DataLoader(
        ds,
        num_workers=2,
        batch_size=batch_size,
        collate_fn=collate_fn,
        shuffle=shuffle
    )
    return dl
