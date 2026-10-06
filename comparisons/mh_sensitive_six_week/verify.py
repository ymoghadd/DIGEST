"""Independent integrity checks for the generated six-week benchmark."""
import json
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ('usual_care','low_fodmap_6w','bl_ncc3001_6w')


def main():
    diagnostics = json.loads((HERE/'dataset/oracle_diagnostics.json').read_text())
    total = changed = strict = 0
    for seed in (101,202,303):
        folder = HERE/f'dataset/seed_{seed}'
        manifest = json.loads((folder/'manifest.json').read_text())
        assert manifest['protocol_sha256'] == hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest()
        assert tuple(manifest['arms']) == ARMS
        assert len(manifest['patient_ids']) == 100
        all_ix = sum((v for v in manifest['splits'].values()), [])
        assert sorted(all_ix) == list(range(100))
        with np.load(folder/'observed.npz') as observed:
            assert observed['outcomes'].shape == (100,6,2)
            assert np.isfinite(observed['outcomes']).all()
            assert np.all((observed['outcomes']>=0)&(observed['outcomes']<=1))
            assert np.all((observed['assigned_arm']>=0)&(observed['assigned_arm']<3))
            assert observed['patient_ids'].tolist() == manifest['patient_ids']
        for split,ix in manifest['splits'].items():
            with np.load(folder/f'{split}_oracle.npz') as oracle:
                gi,mh = oracle['gi'],oracle['mh']
                direct,mediated = oracle['direct_mh'],oracle['mediated_mh']
                assert gi.shape == mh.shape == direct.shape == mediated.shape == (len(ix),3,42)
                assert np.isfinite(gi).all() and np.isfinite(mh).all()
                assert np.all((gi>=0)&(gi<=1)) and np.all((mh>=0)&(mh<=1))
                # Shared baseline plus the two explicitly separate MH paths.
                assert np.allclose(mh-mh[:,0:1], direct+mediated, atol=1e-12)
                score = (.6*gi+.4*mh).mean(axis=2)
                assert np.allclose(score,oracle['cumulative_utility'],atol=1e-12)
                assert np.allclose((.6*gi[:,:,-7:]+.4*mh[:,:,-7:]).mean(axis=2),
                                   oracle['final_week_utility'],atol=1e-12)
                gi_only = gi.mean(axis=2).argmin(axis=1)
                joint = score.argmin(axis=1)
                no_direct = (.6*gi+.4*(mh-direct)).mean(axis=2).argmin(axis=1)
                assert np.array_equal(no_direct,gi_only)
                changed_here = (joint!=gi_only)&(score[np.arange(len(ix)),gi_only]-score[np.arange(len(ix)),joint]>1e-6)
                gi_loss = gi.mean(axis=2)[np.arange(len(ix)),joint]-gi.mean(axis=2)[np.arange(len(ix)),gi_only]
                mh_gain = mh.mean(axis=2)[np.arange(len(ix)),gi_only]-mh.mean(axis=2)[np.arange(len(ix)),joint]
                strict_here = changed_here&(gi_loss>1e-6)&(mh_gain>1e-6)
                expected = diagnostics[str(seed)]['0.05'][split]['cumulative_42d']
                assert len(ix) == expected['decisions']
                assert int(changed_here.sum()) == expected['mh_changes_joint_count']
                assert int(strict_here.sum()) == expected['strict_gi_mh_tradeoffs_count']
                if split == 'train':
                    assert abs(float((gi[:,0,27]-gi[:,1,27]).mean())-51/500)<1e-10
                total += len(ix)
                changed += int(changed_here.sum())
                strict += int(strict_here.sum())
    assert (total,changed,strict)==(300,27,11)
    print(f'verified {total} patients; {changed} MH choice changes; {strict} strict tradeoffs')


if __name__=='__main__':
    main()
