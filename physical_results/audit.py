"""Independently recount hardware traces/wire payloads and frozen model decisions."""
import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from streaming_integration import ROOT
from streaming_integration.engine import AudioModels
from streaming_integration.policies import FrozenNetwork
from streaming_integration.verify_wire import verify
from pcm_usb_probe import fixture_array
from usb_detect import CLASSES, CHECKPOINT, MODEL, EventReporter, load_detector
from replay_controller_eval import usb_bytes


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def stats(values):
    a=np.asarray(values,float)
    return {'n':len(a),'mean':float(a.mean()),'p95':float(np.quantile(a,.95)),
            'min':float(a.min()),'max':float(a.max())} if len(a) else None


def audit_run(folder,fixtures,audio,networks,config):
    trace=read(folder/'trace.json');wire=[json.loads(x) for x in (folder/'wire.jsonl').read_text().splitlines()]
    fixture=folder.name.split('-')[0];expected,pcm=fixtures[fixture]
    errors=[]
    def check(condition,message):
        if not condition:errors.append(message)
    feature=[p for p in wire if p['kind']=='feature'];ends=[p for p in wire if p['kind']=='end']
    starts=[p for p in wire if p['kind']=='start'];requests=[p for p in wire if p['kind']=='read_command']
    row={'run':folder.name,'fixture':fixture,'policy':trace['policy'],'seed':trace['seed'],
         'refine_enabled':trace['refine_enabled'],'saved_status':trace['status'],'saved_error':trace['error'],
         'trace_sha256':sha(folder/'trace.json'),'wire_sha256':sha(folder/'wire.jsonl'),
         'wire_packets':len(wire),'frames':len(trace['frames']),'batches':len(feature)}
    check(trace['transport_kind']=='SerialTransport' and trace['clock_kind']=='LiveClock','Not a physical serial clock/transport trace')
    check(trace['audio_source']=='physical Nano USB stream','Unexpected source designation')
    check(trace['deadline_ms']==2000 and trace['pcm_budget_bytes']==9000,'Changed resource limits')
    counters=Counter();payloads={}
    for packet in wire:
        payload=base64.b64decode(packet.get('payload_base64',''),validate=True)
        counter='tx_pcm_bytes' if packet['kind']=='read_command' else packet['kind']+'_bytes'
        counters[counter]+=packet['wire_bytes']
        # printk expands LF to CRLF (sometimes CRCRLF); parser strips trailing
        # whitespace. Preserve recorded header lengths; bound the terminator gap.
        minimum=len(packet['header'].encode('ascii'))+1+len(payload)
        check(0<=packet['wire_bytes']-minimum<=4,'Invalid header/payload byte length')
        if packet['kind']=='pcm_data':payloads.setdefault(packet['request_id'],bytearray()).extend(payload)
    pcm_bytes=sum(counters[k] for k in ('tx_pcm_bytes','pcm_data_bytes','pcm_end_bytes'))
    protocol_bytes=sum(counters[k] for k in ('start_bytes','end_bytes','feature_bytes'))+pcm_bytes
    total_bytes=sum(counters.values())
    check(pcm_bytes==trace['pcm_wire_bytes'] and pcm_bytes<=9000,'PCM byte recount mismatch/cap')
    for k,v in counters.items():check(trace['wire_counters'].get(k)==v,'Counter mismatch '+k)
    check(total_bytes==trace['summary']['total_application_bytes'],'Total byte recount mismatch')
    check(protocol_bytes==trace['summary']['stream_protocol_bytes'],'Protocol byte recount mismatch')
    row.update(communication={'compact_payload':sum(len(base64.b64decode(p['payload_base64'])) for p in feature),
             'feature_protocol':counters['feature_bytes'],'pcm_payload':sum(len(v) for v in payloads.values()),
             'pcm_protocol':pcm_bytes,'stream_protocol':protocol_bytes,'startup':total_bytes-protocol_bytes,
             'total_application':total_bytes},request_count=len(requests))
    if trace['status']!='pass':
        check(not trace['frames'] and not wire,'Failure includes data; requires partial-run analysis')
        row.update(audit_status='consistent failure' if not errors else 'mismatch',errors=errors,
                   latency=None,wire_correctness='no data; correctness not established')
        return row
    check(len(starts)==1 and len(ends)==1 and ends[0]['status']=='PASS','Missing/unhealthy stream markers')
    check(len(feature)*640==len(expected),'Incorrect fixture coverage')
    check(len(trace['frames'])==len(feature)*5,'Frame coverage')
    try:row['wire_correctness']=verify(wire,expected,pcm)
    except Exception as exc:errors.append('Independent fixture comparison failed: '+repr(exc))
    if (folder/'wire_verification.json').exists():
        check(read(folder/'wire_verification.json')==row.get('wire_correctness'),'Saved wire verification differs')
    origin=starts[0]['received_ms']
    check(origin==trace['stream_origin_monotonic_ms'],'Clock origin mismatch')
    check([p['first'] for p in feature]==[4096+5120*i for i in range(len(feature))],'Feature order/gaps')
    check(all(b['received_ms']>=a['received_ms'] and b['ready_ms']>=a['ready_ms'] and b['captured']>=a['captured']
              for a,b in zip(feature,feature[1:])),'Regressing feature metadata')
    actions=Counter(('REPORT','LOOKAHEAD','REFINE')[f['action']] for f in trace['frames'])
    check(dict(actions)==trace['actions'],'Action recount mismatch')
    delays=[f['host_report_ms']-(f['audio_sample']+1024)/16 for f in trace['frames']]
    conservative=[f['board_aligned_report_ms']-(f['audio_sample']+1024)/16 for f in trace['frames']]
    for key,actual in [('mean_frame_delay_ms',np.mean(delays)),('p95_frame_delay_ms',np.quantile(delays,.95))]:
        check(abs(trace['summary'][key]-actual)<1e-7,'Delay summary mismatch '+key)
    check(sum(d>2000 for d in delays)==trace['summary']['late_frames'],'Deadline recount mismatch')
    check(all(b['host_report_ms']>=a['host_report_ms'] for a,b in zip(trace['frames'],trace['frames'][1:])),'Reports reordered')
    check(len(requests)<=1 and len(trace['refinements'])==len(requests),'One-request/completion constraint')
    batches=[torch.from_numpy((np.frombuffer(base64.b64decode(p['payload_base64']),np.int8).reshape(5,128).astype(np.float32)
                -config['output_zero_point'])*config['output_scale']) for p in feature]
    replacement=None;refined=-1
    if trace['refinements']:
        request=trace['refinements'][0];refined=request['frame']
        replacement=audio.replacement(bytes(payloads[request['id']]),refined,request['first'])
    cache={}
    def probabilities(n,r):
        key=n,r
        if key not in cache:cache[key]=audio.probabilities(batches[:n],r,replacement if r>=0 else None)
        return cache[key]
    reporter=EventReporter(CLASSES);expected_events=[];max_obs=max_scores=max_q=0.;decisions=trace['decisions']
    check(len(decisions)==len(trace['frames']),'Missing decisions')
    network=networks.get(trace['policy'])
    if network:check(network.spec['checkpoint_sha256']==trace['frozen_spec']['checkpoint_sha256'],'Checkpoint identity mismatch')
    for i,(frame,d) in enumerate(zip(trace['frames'],decisions)):
        check(frame['frame']==d['frame']==i and frame['audio_sample']==4096+1024*i,'Chronological index mismatch')
        n=d['received_batches_at_selection'];r=refined if 0<=refined<i else -1
        pred=probabilities(n,r);p=pred[i];t=d['observation_aligned_ms'];end=(4096+(i+1)*1024)/16
        latest=feature[n-1];host_at=d['observation_host_ms']
        check(latest['received_ms']-origin<=host_at+.001,'Observation uses unreceived feature')
        x=np.array(d['observation61'],np.float32);mask=np.array(d['mask'],bool)
        first=2048+i*1024;elapsed=max(0.,t-latest['ready_ms'])
        available=first>=latest['captured']+int(np.ceil((elapsed+100)*16))-32000 and first+4096<=latest['captured']
        lifetime=(first+32000-latest['captured'])/16-elapsed-100
        next_wait=max(0.,max(latest['received_ms']-origin,latest['ready_ms'])+320-t)/1000
        eof_received=ends[0]['received_ms']-origin<=host_at+.001
        # EOF processing is not separately logged. Admit only histories consistent
        # with an already received end marker, never use its future occurrence.
        eof=bool(eof_received and not mask[1] and abs(float(x[52]))<1e-8)
        expected_x=np.concatenate([p,reporter.active,p-np.where(reporter.active,.3,.5),
            p-pred[i-1] if i else np.zeros(10),pred[i+1]-p if i+1<n*5 else np.zeros(10),
            [(t-end)/1000,(end+2000-t)/1000,0 if eof else next_wait,.105421,(i%5)/4,(n*5-i)/5,
             (9000-d['pcm_bytes_before'])/9000,lifetime/1000,available,i>0,i+1<n*5]]).astype(np.float32)
        max_obs=max(max_obs,float(np.max(np.abs(x-expected_x))))
        expected_mask=np.array([True,end+2000-t>=335 and not eof,
            trace['refine_enabled'] and end+2000-t>=125 and available and r<0 and i+1<=65535
            and 9000-d['pcm_bytes_before']>=9000 and 9000-d['pcm_bytes_before']>=usb_bytes(i,first)])
        check(np.array_equal(mask,expected_mask),'Selection legality mismatch at '+str(i))
        check(mask[d['selected_action']] and d['execution_mask'][d['action']],'Illegal selected/executed action')
        check(d['action']==frame['action'],'Executed action differs from report')
        if network:
            a=network.select(x,mask);max_q=max(max_q,float(np.max(np.abs(network.last_scores-np.array(d['controller_scores'])))))
            check(a==d['selected_action'],'Frozen argmax mismatch at '+str(i))
        report_r=refined if 0<=refined<=i else -1
        report_scores=probabilities(frame['received_batches'],report_r)[i]
        max_scores=max(max_scores,float(np.max(np.abs(report_scores-np.array(frame['scores'])))))
        for event in reporter.accept(report_scores,frame['audio_sample']):expected_events.append(event)
    stored_events=[{k:v for k,v in e.items() if k not in ('host_report_ms','board_aligned_report_ms')} for e in trace['events']]
    check(expected_events==stored_events,'Committed hysteresis reports differ from causal reconstruction')
    check(max_obs<2e-6 and max_scores<2e-6 and max_q<2e-6,'Model/observation numerical parity exceeds 2e-6')
    refinements=[]
    for request in trace['refinements']:
        cmd=next(p for p in requests if int(p['header'].split()[1])==request['id'])
        done=next(p for p in wire if p['kind']=='pcm_end' and p['request_id']==request['id'])
        refinements.append({**request,'wire_receipt_rtt_ms':done['received_ms']-cmd['received_ms'],
                            'retrieval_plus_recompute_ms':request['rtt_ms']+request['host_recompute_ms']})
    row.update(audit_status='pass' if not errors else 'mismatch',errors=errors,actions=dict(actions),
        latency=stats(delays),conservative_latency=stats(conservative),late_frames=sum(v>2000 for v in delays),
        conservative_late_frames=sum(v>2000 for v in conservative),dropped_batches=trace['summary']['dropped_batches'],
        queue_high_water=trace['summary']['queue_high_water'],queue_delay_ms=stats([p['host_queue_delay_ms'] for p in trace['feature_packets']]),
        ready_intervals_ms=stats(np.diff([p['ready_ms'] for p in feature])),arrival_intervals_ms=stats(np.diff([p['received_ms'] for p in feature])),
        first_ready_ms=feature[0]['ready_ms'],first_arrival_ms=feature[0]['received_ms']-origin,
        arrival_minus_ready_ms=stats([p['received_ms']-origin-p['ready_ms'] for p in feature]),
        ready_intervals=[b['ready_ms']-a['ready_ms'] for a,b in zip(feature,feature[1:])],
        arrival_intervals=[b['received_ms']-a['received_ms'] for a,b in zip(feature,feature[1:])],
        refinements=refinements,controller_ms=stats(trace['controller_ms']),
        compute_ms={kind:stats([v['duration_ms'] for v in trace['model_compute_ms'] if v['kind']==kind]) for kind in ('BiGRU','large CNN')},
        parity={'frames':len(trace['frames']),'max_observation_error':max_obs,'max_detector_error':max_scores,
                'max_controller_score_error':max_q,'controller_decisions':len(decisions) if network else 0},
        safety_fallbacks=sum('safety_fallback' in d for d in decisions))
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);model,mel,_=load_detector(ROOT/'cache/DESED_task',CHECKPOINT);model.requires_grad_(False)
    audio=AudioModels(model,mel);config=read(MODEL.with_suffix('.json'))
    fixtures={}
    for name in ('short','long','adaptive'):
        path=ROOT/f'output/hardware_integration/fixtures/{name}/pcm_fixture.h'
        if name=='adaptive' and not path.exists():continue
        text=path.read_text()
        fixtures[name]=(fixture_array(text,'expected_output'),np.array(fixture_array(text,'fixture_pcm'),dtype='<i2'))
    networks={name:FrozenNetwork(name) for name in ('V1-2000','V1.3')}
    rows=[]
    for folder in sorted((ROOT/'output/physical_runs').iterdir()):
        if not folder.is_dir():continue
        row=audit_run(folder,fixtures,audio,networks,config);rows.append(row)
        print(row['run'],row['audit_status'],row['errors'],flush=True)
    write(a.output/'summary.json',{'runs':rows,'status':'pass' if all(r['audit_status'] in ('pass','consistent failure') for r in rows) else 'mismatch',
        'scope':'Retrospective audit of saved hardware logs; no new physical session; no accuracy evaluation or protected recordings accessed',
        'counts':dict(Counter(r['saved_status'] for r in rows))})


if __name__=='__main__':main()
