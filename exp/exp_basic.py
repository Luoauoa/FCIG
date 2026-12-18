import torch


class Exp_Basic:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(f'cuda:{args.gpu}' if args.use_gpu else 'cpu')
        print(f'Use device: {self.device}')
