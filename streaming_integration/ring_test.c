/* Native test against unchanged firmware ring code; no Zephyr dependency. */
#include "pcm_ring.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    int16_t storage[8],input[20],out[8];
    struct pcm_ring ring;
    struct pcm_transfer transfer;
    uint32_t offset,length;
    for (int i=0;i<20;i++) input[i]=(int16_t)i;
    pcm_ring_init(&ring,storage,8);
    assert(pcm_ring_check(&ring,0,1)==PCM_NOT_YET_RECORDED);
    pcm_ring_write(&ring,input,6);
    assert(pcm_ring_read(&ring,2,4,out)==PCM_OK);
    for (int i=0;i<4;i++) assert(out[i]==i+2);
    pcm_ring_write(&ring,input+6,6);
    assert(pcm_ring_oldest(&ring)==4);
    assert(pcm_ring_check(&ring,3,1)==PCM_OVERWRITTEN);
    assert(pcm_ring_read(&ring,5,7,out)==PCM_OK);
    for (int i=0;i<7;i++) assert(out[i]==i+5);
    assert(pcm_transfer_begin(&transfer,&ring,1,4,8)==PCM_OK);
    assert(pcm_transfer_next(&transfer,&ring,3,out,&offset,&length)==PCM_OK);
    assert(offset==0 && length==3 && out[0]==4 && out[2]==6);
    pcm_ring_write(&ring,input+12,4);
    assert(pcm_transfer_next(&transfer,&ring,3,out,&offset,&length)==PCM_OVERWRITTEN);
    assert(!transfer.active && length==0 && offset==3);
    assert(pcm_transfer_begin(&transfer,&ring,2,8,8)==PCM_OK);
    assert(pcm_transfer_next(&transfer,&ring,8,out,&offset,&length)==PCM_OK);
    assert(length==8 && offset==0 && !transfer.active);
    for (int i=0;i<8;i++) assert(out[i]==i+8);
    assert(pcm_ring_check(&ring,0,0)==PCM_INVALID);
    assert(pcm_ring_check(&ring,8,9)==PCM_INVALID);
    puts("PASS: native PCM ring wraparound, availability, chunk expiry and completed transfer");
    return 0;
}
