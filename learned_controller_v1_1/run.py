import argparse
import shutil
import torch
from torch import nn
from learned_controller_v1.train import targets, masked_argmax, train as original_train
from .common import *
from .prepare import prepare
from .train import train, compare_original


def correctness():
    class Fixed(nn.Module):
        def __init__(self,values):super().__init__();self.register_buffer('values',torch.tensor(values,dtype=torch.float32))
        def forward(self,x):return self.values.expand(len(x),-1)
    online=Fixed([1,5,100]);target=Fixed([10,2,500]);states=torch.zeros(2,61)
    masks=torch.tensor([[True,True,False],[False,False,False]])
    result=targets(online,target,states,masks,torch.tensor([3.,4.]),torch.tensor([False,True]))
    assert result.tolist()==[5.,4.], 'DDQN selects online legal argmax then target value; terminal never bootstraps'
    assert masked_argmax(torch.zeros(1,3),torch.ones(1,3,dtype=torch.bool)).item()==0
    write(OUT/'unit_checks.json',{'status':'pass','checks':['Double-DQN online choice versus target maximum',
        'illegal high Q excluded','terminal empty mask and no bootstrap','REPORT wins equal scores']})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','pilot','train','all'],default='all')
    parser.add_argument('--coefficient',type=float,choices=COEFFICIENTS);parser.add_argument('--seed',type=int,choices=SEEDS)
    args=parser.parse_args();prepare();correctness()
    if args.stage=='prepare':return
    runtime=Runtime()
    if args.stage in ('pilot','all'):
        tr=partitions()['train'][:12];va=partitions()['validation'][:4]
        original_train(runtime,tr,va,2000,RHO,BUFFER,OUT/'pilot/original_reference',epochs=2)
        for c in COEFFICIENTS:train(runtime,c,2026,True)
        compare_original(run_folder(.02,2026,True),OUT/'pilot/original_reference','pilot_reproduction')
        write(OUT/'pilot_complete.json',{'status':'pass','coefficients':COEFFICIENTS,'train':len(tr),'validation':len(va),'epochs':2})
    if args.stage in ('train','all'):
        assert (OUT/'pilot_complete.json').exists()
        for c in [args.coefficient] if args.coefficient is not None else COEFFICIENTS:
            for seed in [args.seed] if args.seed is not None else SEEDS:
                train(runtime,c,seed)
                if c==.02 and seed==2026:
                    compare_original(run_folder(c,seed),ORIGINAL/'training','original_reproduction')


if __name__=='__main__':main()
