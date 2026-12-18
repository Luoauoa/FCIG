from torch.utils.data import DataLoader

from data_provider.data_loader import (
    Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom,
    Dataset_Lorenz63, Dataset_VanDerPol,
)


data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'Lorenz63': Dataset_Lorenz63,
    'Vander': Dataset_VanDerPol,
}


def data_provider(args, flag, pred_len=None, seed=None):
    """Preserve the original benchmark loader order and dropped batches.

    Benchmark validation shuffles and drops the incomplete final batch, as
    training does. Test includes every window. The runner seeds the global RNG.
    """
    if flag not in ('train', 'val', 'test'):
        raise ValueError(f'Unsupported split: {flag}')
    if pred_len is None:
        pred_len = args.pred_len
    data_set = data_dict[args.data](
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, pred_len],
        features=args.features,
        target=args.target,
        timeenc=0 if args.embed != 'timeF' else 1,
        freq=args.freq,
    )
    data_loader = DataLoader(
        data_set,
        batch_size=args.batch_size,
        shuffle=flag != 'test',
        num_workers=args.num_workers,
        drop_last=flag != 'test',
    )
    if len(data_loader) == 0:
        raise ValueError(f'{flag} split is too short for the configured window and batch size.')
    return data_set, data_loader
