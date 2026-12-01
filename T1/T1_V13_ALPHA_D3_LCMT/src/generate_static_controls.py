"""Additional explicitly named static baselines for H1/H3, no dynamic fitting."""
from common import *
import champion_generator as CG
from generate_experiments import packet
def main(window):
    assert window in ('H1','H3')
    folder=ROOT/'experiments'/window;assert (folder/'GENERATION_COMPLETE.json').exists()
    U=CG.source(window);rows=U['baseline_rows']
    packet(window,'ZERO_SOURCE_EXPRESSION',U['x'][rows].toarray().astype('f4'),rows,U,
        dict(expression='Unedited admitted origin cells',fixed_quota=True,maturity='NO_PAST_SUPERVISION'))
    top=core.canonical(load(V7/'experiments/selections'/window/'TOPK_W.npz')['rows'],U['ids'])
    np.testing.assert_array_equal(top,rows)
    save(folder/'FULL_TOPK_D3.alias.json',dict(candidate='FULL_TOPK_D3',alias='BASE',
        prediction_SHA=json.loads((folder/'BASE.json').read_text())['prediction_SHA'],
        status='EXACT_NATIVE_WINDOW_TOPK_BASELINE'))
    save(folder/'STATIC_CONTROL_SEAL.json',dict(created=now(),window=window,source_only=True,
        packet_SHA=sha(folder/'ZERO_SOURCE_EXPRESSION.npz'),alias_SHA=sha(folder/'FULL_TOPK_D3.alias.json'),
        reason='Named static ZERO/TOPK baselines in all applicable windows; no maturity parameter change',
        source=U['binding']))
if __name__=='__main__':
    command()
    with lock():main(sys.argv[1])
