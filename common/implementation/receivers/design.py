"""Pre-specified search over conditions for the fixed 3017 receiver."""
from itertools import combinations

FACTORS = ('projection', 'time_iq', 'spectrum', 'channel', 'll2', 'layout_rx',
           'symbol_rx', 'snr_rx', 'drift_rx', 'stats256', 'semantic512',
           'background515', 'prior64', 'proto_rx', 't')


def design():
    rows = {}
    def add(name, start, factors, group='primary'):
        rows[name] = dict(start=start, factors=sorted(factors), group=group)
    add('local', 'local', ['t'])
    add('local_no_t', 'local', [])
    for key in FACTORS[:-1]:
        add('local_' + key, 'local', [key, 't'])
    add('full_base', 'full', ['channel', 't'])
    add('all', 'full', FACTORS)
    for key in FACTORS:
        add('minus_' + key, 'full', set(FACTORS) - {key})
    # Fifteen distinct nonconstant columns of a size-16 binary orthogonal array.
    # For every two columns, 00, 01, 10 and 11 each appear four times.
    for run in range(16):
        picked = [key for col,key in enumerate(FACTORS, 1)
                  if bin(run & col).count('1') % 2 == 1]
        add('mix_%02d' % run, 'full', picked)
    for first, second in combinations(FACTORS, 2):
        states = [(first in rows['mix_%02d'%i]['factors'], second in rows['mix_%02d'%i]['factors']) for i in range(16)]
        assert len(set(states)) == 4 and all(states.count(state) == 4 for state in set(states))
    for name, extra in {
        'proj':['projection'], 'proj_fft':['projection','spectrum'],
        'proj_fft_bg':['projection','spectrum','background515'],
        'proj_fft_donor':['projection','spectrum','stats256','semantic512'],
        'proj_fft_proto':['projection','spectrum','proto_rx'],
    }.items():
        add(name, 'full', ['channel','t'] + extra)
    # Additional bandwidth, transmitter truth, out-of-vocabulary ID, and a clock
    # with no drift in this standard channel are kept out of receiver-only selection.
    for name, extra, group in [
        ('air',['layout_air'],'extra_frame'),('oracle',['symbol_oracle','snr_oracle'],'oracle'),
        ('id_clock',['tx_id_oov','index'],'control'),
        ('air_oracle',['layout_air','symbol_oracle','snr_oracle','tx_id_oov','index'],'oracle_extra_frame')]:
        add(name, 'full', set(FACTORS) | set(extra), group)
    return rows


PLAN = dict(arms=design(), seeds=[1701,2879], snr=[5,15,25], steps=108, batch=64,
            lr=.00035, samples=2, reverse_steps=8, fit=[40,41,42,43],
            screen=list(range(600,608)), confirm=list(range(620,628)),
            hardware_seed=19253017,image_seed=29153017,tx_start=7000,
            bands=[[1,2,4],[1,2,7]], fit_cap=.02, joint_risk_count=5,
            rule='Rank primary arms and GDP off/on on SCREEN by diffusion minus Gaussian joint count at matched 5/256 unknown per RX/seed/SNR; ties by frozen joint difference then name. Secondary frozen leader also locked; all arms visible on confirmation, no reselection for primary inference.',
            quality='3017 historically frozen MSE', comparison='Paired family-specific 108-step warm starts; historical fit once per family, seed, arm and SNR; original frozen gates and weights on confirmation.')
