import pytest

from rawglow.export_evidence import inspect_cpu_export_log


def diagnostic(modules):
    lines = ['pipe starting CPU [export]']
    for module in modules:
        lines.extend([f'process CPU [export] {module} 100 (0/0)',
                      f"[dev_pixelpipe] took 0.1 secs [export] processed `{module}' on CPU"])
    return '\n'.join([*lines, 'pipe finished CPU [export]',
                      '[export_job] exported to output.tif'])


@pytest.mark.parametrize('enabled', [False, True])
def test_complete_export_detects_execution_not_profile_availability(enabled):
    modules = ['rawprepare', *(['denoiseprofile'] if enabled else []), 'colorout']
    result = inspect_cpu_export_log(diagnostic(modules))
    assert result['status'] == 'complete_cpu_export'
    assert result['profiled_denoise_executed'] is enabled
    assert result['processed_modules'] == modules
    assert result['automatic_apply'] is False


@pytest.mark.parametrize('change', [
    lambda log: log.split('pipe finished')[0],
    lambda log: log + log,
    lambda log: log.replace('CPU', 'GPU'),
    lambda log: log.replace('processed', 'unsupported'),
    lambda log: log.replace('[export_job]', '[failed_job]'),
    lambda log: log.replace('rawprepare', 'unknown'),
    lambda log: log.replace('process CPU [export] colorout', 'process CPU [export] denoiseprofile'),
    lambda log: '',
])
def test_incomplete_or_unsupported_evidence_is_unknown(change):
    result = inspect_cpu_export_log(change(diagnostic(['rawprepare', 'colorout'])))
    assert result['status'] == 'unknown'
    assert result['profiled_denoise_executed'] is None


def test_mixed_device_denoise_is_not_misreported_as_absent():
    log = diagnostic(['rawprepare', 'denoiseprofile', 'colorout'])
    log = log.replace('process CPU [export] denoiseprofile',
                      'process GPU [export] denoiseprofile')
    log = log.replace("processed `denoiseprofile' on CPU",
                      "processed `denoiseprofile' on GPU")
    assert inspect_cpu_export_log(log)['profiled_denoise_executed'] is None
