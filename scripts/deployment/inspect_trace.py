"""Offline accounting and unchanged boundary scoring for a saved streaming trace."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from . import ROOT
from final_evaluation.core import read,event_counts
from public_controller_evaluation.run import annotations
from score_usb_traces import score,summarize


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trace',type=Path)
    p.add_argument('--annotations',type=Path);a=p.parse_args();trace=read(a.trace)
    assert trace['status']=='pass',trace.get('error')
    frames=trace['frames'];assert len(frames)==5*len(trace['feature_packets'])
    assert all(r['frame']==i for i,r in enumerate(frames))
    assert np.all(np.diff([r['host_report_ms'] for r in frames])>=0)
    assert trace['pcm_wire_bytes']<=9000 and len(trace['refinements'])<=1
    assert trace['pcm_wire_bytes']==sum(r['wire_bytes'] for r in trace['refinements'])
    result={'status':'pass','policy':trace['policy'],'seed':trace['seed'],'summary':trace['summary'],
            'time_origin':trace['time_origin'],'model_compute_ms':{}}
    for kind in sorted({r['kind'] for r in trace['model_compute_ms']}):
        values=[r['duration_ms'] for r in trace['model_compute_ms'] if r['kind']==kind]
        result['model_compute_ms'][kind]={'mean':float(np.mean(values)),'p95':float(np.quantile(values,.95))}
    result['controller_ms']={'mean':float(np.mean(trace['controller_ms'])),
                             'p95':float(np.quantile(trace['controller_ms'],.95))}
    if a.annotations:
        labels=annotations(a.annotations)[trace['clip']]
        result['boundary_scores']={}
        for clock in ('host_report_ms','board_aligned_report_ms'):
            scored=copy.deepcopy(trace)
            for event in scored['events']:event['host_report_ms']=event[clock]
            result['boundary_scores'][clock]={k:summarize(*v) for k,v in score(scored,labels,2000).items()}
        result['event_counts']=event_counts(trace['events'],labels,trace['coverage_samples'])[0]
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
