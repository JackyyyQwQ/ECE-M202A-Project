"""Independently reconstruct appended inputs and training-only scaler provenance."""
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from learned_controller_v2.config import OUT,read,write_json,sha,partitions,preservation_audit
from learned_controller_v2.tables import load_table
from learned_controller_v1.data import FrozenRuntime


def main():
    folder=OUT/'ablations/input190';protocol=read(folder/'protocol.json')
    assert protocol['source_sha256']==sha(ROOT/'scripts/controller_v2_input_ablation.py')
    assert protocol['fixed_primary_comparison_sha256']==sha(OUT/'validation_comparison.json')
    with np.load(folder/'scaler.npz') as data:
        mean,std=data['mean'],data['std']
    runtime=FrozenRuntime();fit=[];counts={};target_hashes={}
    for part,records in partitions().items():
        n=0
        for record in records:
            arrays,table=load_table(part,record)
            with runtime.clip(record) as clip:
                raw=torch.cat(clip.batches).numpy()[arrays['frame']].copy()
            expected=np.column_stack(((raw-mean)/std,((4096+arrays['frame']*1024)/16000/10).astype(np.float32))).astype(np.float32)
            with np.load(folder/'features'/part/(record['filename']+'.npz')) as z:
                assert np.array_equal(z['frame'],arrays['frame'])
                assert np.array_equal(z['appended'],expected)
            assert np.all(arrays['frame']<arrays['prefix'][:,0]*5)
            if part=='train':fit.append(raw[arrays['candidate_frame']])
            n+=len(arrays['g'])
            target=OUT/'targets_B'/part/(record['filename']+'.npz')
            target_hashes[str(target.relative_to(OUT))]=sha(target)
        counts[part]=n
    fit=np.concatenate(fit)
    assert np.array_equal(mean,fit.mean(0,dtype=np.float64).astype(np.float32))
    assert np.array_equal(std,np.maximum(fit.std(0,dtype=np.float64),1e-6).astype(np.float32))
    assert len(fit)==counts['train']==91695
    assert read(OUT/'targets_B/train/metadata.json')['continuation_checkpoint_sha256']==sha(OUT/'A/2026/best.pt')
    for name,setting in read(folder/'selected_settings.json').items():
        kind=name.split('-')[1];seed=name.split('seed')[1];path=folder/kind/seed/'best.pt'
        assert sha(path)==setting['checkpoint_sha256']
        saved=torch.load(path,map_location='cpu',weights_only=False)
        assert saved['model']['0.weight'].shape==(128,190)
        assert saved['model']['4.weight'].shape==((1 if kind=='A' else 2),128)
        assert saved['config']['scaler_sha256']==sha(folder/'scaler.npz')
        assert saved['config']['ablation_protocol_sha256']==sha(folder/'protocol.json')
    write_json(folder/'unchanged_primary_B_target_hashes.json',target_hashes)
    preservation_audit()
    write_json(folder/'final_artifact_audit.json',{'status':'pass','training_candidates_for_scaler':len(fit),
        'candidate_counts':counts,'all_appended_inputs_exactly_reconstructed_from_current_compact_features':True,
        'first_61_features_reused_unchanged':True,'scaler_recomputed_from_training_only':True,
        'elapsed_time_uses_fixed_10_second_divisor':True,'primary_comparisons_unchanged':True,
        'all_checkpoint_and_protocol_hashes_verified':True,'internal_test_audio_accessed':False})
    print('190-input artifact audit passed',counts)


if __name__=='__main__':main()
