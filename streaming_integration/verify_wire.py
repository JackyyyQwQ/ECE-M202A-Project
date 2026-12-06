"""Compare captured packet payloads to an existing generated firmware fixture."""
import argparse
import base64
import json
from pathlib import Path
import numpy as np
from . import ROOT
from pcm_usb_probe import fixture_array


def verify(rows,expected_features,expected_pcm):
    received=0;requests={};pcm_bytes=0;maximum_error=0;complete=set()
    for row in rows:
        kind=row['kind']
        payload=base64.b64decode(row.get('payload_base64',''),validate=True)
        if kind=='feature':
            assert row['first']==4096+(received//640)*5120
            actual=np.frombuffer(payload,dtype=np.int8).astype(np.int16)
            expected=np.asarray(expected_features[received:received+640],dtype=np.int16)
            assert len(actual)==len(expected)==640
            error=int(np.max(np.abs(actual-expected)));maximum_error=max(maximum_error,error)
            assert error<=1,'Compact output exceeds existing ±1 int8 reference tolerance'
            received+=640
        elif kind=='read_command':
            _,rid,first,count=row['header'].split();rid,first,count=map(int,(rid,first,count))
            assert rid not in requests and count==4096
            requests[rid]={'first':first,'count':count,'received':0};pcm_bytes+=row['wire_bytes']
        elif kind=='pcm_data':
            request=requests[row['request_id']];assert row['offset']==request['received']
            first=request['first']+row['offset'];count=row['count']
            assert payload==np.asarray(expected_pcm[first:first+count],dtype='<i2').tobytes()
            request['received']+=count;pcm_bytes+=row['wire_bytes']
        elif kind=='pcm_end':
            request=requests[row['request_id']];assert row['request_id'] not in complete
            if row['status']=='OK':assert request['received']==request['count']
            complete.add(row['request_id']);pcm_bytes+=row['wire_bytes']
    assert received==len(expected_features)
    assert complete==set(requests) and len(requests)<=1 and pcm_bytes<=9000
    return {'status':'pass','feature_payload_bytes':received,'maximum_int8_feature_error':maximum_error,
            'pcm_protocol_bytes':pcm_bytes,'requests':len(requests),'pcm_payload_matches_fixture':True}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('wire_log',type=Path)
    p.add_argument('--fixture',required=True,type=Path);a=p.parse_args()
    fixture=a.fixture.read_text();rows=[json.loads(line) for line in a.wire_log.read_text().splitlines()]
    print(json.dumps(verify(rows,fixture_array(fixture,'expected_output'),fixture_array(fixture,'fixture_pcm')),indent=2))


if __name__=='__main__':main()
