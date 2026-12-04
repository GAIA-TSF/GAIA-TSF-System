import json
import pytest
from subsystems.dpr.scripts.diagnose_sbas_network import analyze, main


def test_isolated_date_and_bridge():
    rows = [{'date': '2020-01-01', 'baseline_m': 0},
            {'date': '2020-01-13', 'baseline_m': 20},
            {'date': '2020-01-25', 'baseline_m': 200}]
    r = analyze(rows, 36, 150)
    assert r['isolated_dates'] == ['2020-01-25']
    assert r['bridge_options'][0]['nearest_spatial_within_time_limit']['baseline_m'] == 180
    assert analyze(rows, 36, 180)['component_count'] == 1
    assert analyze(rows[:2], 36, 150)['component_count'] == 1


def test_pygmtsar_boundary_and_temporal_gap():
    rows = [{'date': '2020-01-01', 'baseline_m': 0}, {'date': '2020-01-13', 'baseline_m': 151}]
    assert analyze(rows, 12, 150)['component_count'] == 2
    rows[1]['baseline_m'] = 150.9
    assert analyze(rows, 12, 150)['component_count'] == 1
    r = analyze(rows, 11, 150)
    assert r['bridge_options'][0]['nearest_spatial_within_time_limit'] is None
    assert r['bridge_options'][0]['nearest_temporal_within_space_limit']['days'] == 12


def test_exports_and_trial(tmp_path):
    source = tmp_path / 'input.csv'
    source.write_text('date,baseline_m\n2020-01-01,0\n2020-01-13,20\n2020-01-25,200\n')
    output = tmp_path / 'report'
    main(['--baseline-csv', str(source), '--output-dir', str(output), '--exclude-dates', '2020-01-25'])
    report = json.loads((output / 'network_report.json').read_text())
    assert report['exclusion_trial']['component_count'] == 1
    for path in [output / 'sbas_network.png', output / 'acquisition_degree.png', output / 'exclusion_trial/sbas_network.png']:
        assert path.read_bytes().startswith(b'\x89PNG')
    with pytest.raises(ValueError, match='unique'):
        analyze([{'date': '2020-01-01', 'baseline_m': 0}]*2, 120, 150)
