"""One binary-aware serial reader; packet timestamps precede policy processing."""
import base64
import json
import os
import queue
import threading
import time
from collections import Counter

from . import ROOT
from pcm_usb_probe import read_features, UsbReader


class MeteredUsbReader(UsbReader):
    """Count bytes actually read by the host, including truncated responses."""
    def __init__(self,reader,cancel):
        super().__init__(reader.fd)
        self.buffer=reader.buffer
        self.received_bytes=len(self.buffer)
        self.cancel=cancel
    def fill(self,deadline):
        # Bound shutdown without closing/reusing a descriptor under a live reader.
        while not self.cancel.is_set():
            before=len(self.buffer)
            try:return super().fill(min(deadline,time.monotonic()+.1))
            except TimeoutError:
                if time.monotonic()>=deadline:raise
            finally:self.received_bytes+=len(self.buffer)-before
        raise InterruptedError('Receiver closed')


class LiveClock:
    def now(self): return time.monotonic()*1000
    def compute(self, elapsed_ms): pass  # Wall clock already includes work.


class VirtualClock:
    def __init__(self): self.value=0.
    def now(self): return self.value
    def advance(self, value): self.value=max(self.value,float(value))
    def compute(self, elapsed_ms): self.value+=elapsed_ms


class PacketParser:
    """Strict sizes/IDs; binary payload is never interpreted as a text header."""
    def __init__(self, reader, clock, timeout=10):
        self.reader=reader;self.clock=clock;self.timeout=timeout
    def read(self):
        self.inflight=None
        deadline=time.monotonic()+self.timeout
        line=self.reader.line(deadline)
        p={'header':line.decode('ascii').rstrip(), 'wire_bytes':len(line)}
        self.inflight={'wire_bytes':len(line),'pcm':line.startswith((b'PCM DATA ',b'PCM END '))}
        if line.startswith(b'FEAT '):
            first,captured,ready,payload=read_features(self.reader,line,deadline)
            p.update(kind='feature',first=first,captured=captured,ready_ms=ready,payload=payload)
        elif line.startswith(b'PCM DATA '):
            fields=line.split()
            if len(fields)!=5:raise ValueError('Malformed PCM DATA')
            request_id,offset,count=map(int,fields[2:])
            if not (1<=request_id<=65535 and 0<=offset<4096 and 1<=count<=256 and offset+count<=4096):
                raise ValueError('Invalid PCM DATA interval')
            p.update(kind='pcm_data',request_id=request_id,offset=offset,count=count,payload=self.reader.take(count*2,deadline))
        elif line.startswith(b'PCM END '):
            fields=line.split()
            if len(fields)!=4:raise ValueError('Malformed PCM END')
            p.update(kind='pcm_end',request_id=int(fields[2]),status=fields[3].decode('ascii'))
        elif line==b'PCM STREAM\n':p['kind']='start'
        elif line.startswith(b'PCM STREAM_END '):
            if line not in (b'PCM STREAM_END PASS\n',b'PCM STREAM_END FAIL\n'):raise ValueError('Malformed stream terminator')
            p.update(kind='end',status=line.split()[2].decode())
        elif line.startswith(b'P13 TFLM model='):
            p.update(kind='model',model=line.split()[2].split(b'=')[1].decode())
        elif b'FAIL' in line or line.startswith(b'PCM READY '):
            raise ValueError('Board is not running a healthy stream: '+p['header'])
        else:p['kind']='preamble'
        p['wire_bytes']+=len(p.get('payload',b''));p['received_ms']=self.clock.now()
        self.inflight=None
        return p


class SerialTransport:
    def __init__(self,reader,timeout=10,wire_log=None):
        self.stop=threading.Event()
        self.reader=MeteredUsbReader(reader,self.stop);self.clock=LiveClock();self.parser=PacketParser(self.reader,self.clock,timeout)
        self.queue=queue.Queue(maxsize=512);self.wire_log=wire_log
        self.lock=threading.Lock();self.counters=Counter();self.high_water=0
        self.thread=threading.Thread(target=self._read,daemon=True);self.thread.start()
    def _log(self,p):
        if self.wire_log:
            row={k:v for k,v in p.items() if k!='payload'}
            if 'payload' in p:row['payload_base64']=base64.b64encode(p['payload']).decode()
            with self.lock:self.wire_log.write(json.dumps(row)+'\n');self.wire_log.flush()
    def _read(self):
        try:
            while not self.stop.is_set():
                packet=self.parser.read()
                if self.stop.is_set():return
                self._log(packet)
                self.counters[packet['kind']+'_bytes']+=packet['wire_bytes']
                self.queue.put_nowait(packet);self.high_water=max(self.high_water,self.queue.qsize())
                if packet['kind']=='end':
                    # A PCM reply may finish after EOF; keep reading until close.
                    pass
        except Exception as exc:
            if self.stop.is_set():return
            inflight=self.parser.inflight
            partial=(inflight['wire_bytes'] if inflight else 0)+len(self.reader.buffer)
            self.counters['rx_incomplete_bytes']=partial
            if inflight and inflight['pcm']:self.counters['pcm_incomplete_bytes']=partial
            self.error=exc
            try:self.queue.put_nowait({'kind':'error','error':repr(exc),'received_ms':self.clock.now()})
            except queue.Full:pass
    def get(self,deadline_ms):
        if hasattr(self,'error'):raise self.error
        try:return self.queue.get(timeout=max(0.,(deadline_ms-self.clock.now())/1000))
        except queue.Empty:return None
    def available(self):
        if hasattr(self,'error'):raise self.error
        return not self.queue.empty()
    def send_read(self,request_id,first,count):
        command=f'READ {request_id} {first} {count}\n'.encode()
        offset=0
        try:
            while offset<len(command):
                sent=os.write(self.reader.fd,command[offset:])
                if sent<=0:raise OSError('Incomplete READ write')
                offset+=sent;self.counters['tx_pcm_bytes']+=sent
        finally:
            self._log({'kind':'read_command' if offset==len(command) else 'partial_read_command',
                       'received_ms':self.clock.now(),'wire_bytes':offset,
                       'header':command[:offset].decode().strip()})
        return len(command)
    def wire_counts(self):
        counts=dict(self.counters)
        counts['rx_bytes']=self.reader.received_bytes
        parsed=sum(counts.get(k+'_bytes',0) for k in ('feature','pcm_data','pcm_end','start','end','model','preamble'))
        counts['rx_unparsed_bytes']=max(0,counts['rx_bytes']-parsed-counts.get('pcm_incomplete_bytes',0))
        return counts
    def close(self):
        self.stop.set();self.thread.join(timeout=.5)
        if self.thread.is_alive():raise RuntimeError('USB reader did not stop')


class PrerecordedTransport:
    """Desktop-only packet source. Future PCM/features are private to transport."""
    def __init__(self,pcm,batches,config,timing,headroom_ms=0):
        import numpy as np
        self.clock=VirtualClock();self.pcm=pcm;self.config=config;self.events=[];self.counters=Counter();self.high_water=0
        self.events.append({'kind':'model','model':config['firmware_model'],'received_ms':0.,'wire_bytes':0})
        self.events.append({'kind':'start','received_ms':0.,'wire_bytes':len('PCM STREAM\n')})
        for b,features in enumerate(batches):
            at=timing['first_arrival_ms']+b*timing['batch_interval_ms']+headroom_ms
            ready=round(at-6);captured=min(len(pcm),int(ready*16))
            payload=np.clip(np.rint(features.numpy()/config['output_scale']+config['output_zero_point']),-128,127).astype('int8').tobytes()
            first=4096+b*5120;header=f'FEAT {first} {captured} {ready} 640\n'
            self.events.append({'kind':'feature','first':first,'captured':captured,'ready_ms':ready,
                                'payload':payload,'received_ms':at,'wire_bytes':len(header)+len(payload)})
        self.events.append({'kind':'end','status':'PASS','received_ms':self.events[-1]['received_ms']+.01,
                            'wire_bytes':len('PCM STREAM_END PASS\n')})
        self.timing=timing
    def get(self,deadline_ms):
        if not self.events or self.events[0]['received_ms']>deadline_ms:
            self.clock.advance(deadline_ms);return None
        packet=self.events.pop(0);self.clock.advance(packet['received_ms'])
        self.counters[packet['kind']+'_bytes']+=packet['wire_bytes'];return packet
    def available(self):return bool(self.events and self.events[0]['received_ms']<=self.clock.now())
    def send_read(self,request_id,first,count):
        now=self.clock.now();captured=min(len(self.pcm),int(now*16))
        status='OVERWRITTEN' if first<captured-32000 else 'FUTURE' if first+count>captured else 'OK'
        command=f'READ {request_id} {first} {count}\n';self.counters['tx_pcm_bytes']+=len(command)
        at=now+max(1.,self.timing['refine_ms']/2)
        if status=='OK':
            for offset in range(0,count,256):
                payload=self.pcm[first+offset:first+offset+256].tobytes()
                self.events.append({'kind':'pcm_data','request_id':request_id,'offset':offset,'count':256,
                                    'payload':payload,'received_ms':at+offset/4096,'wire_bytes':len(f'PCM DATA {request_id} {offset} 256\n')+len(payload)})
        self.events.append({'kind':'pcm_end','request_id':request_id,'status':status,'received_ms':at+1.1,
                            'wire_bytes':len(f'PCM END {request_id} {status}\n')})
        self.events.sort(key=lambda p:p['received_ms']);return len(command)
    def close(self):pass
