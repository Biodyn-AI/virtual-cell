"""External guard parsers are syscall/file-only; no native package import."""
import importlib.util
from pathlib import Path
import pytest
import vhcell
ROOT=Path(vhcell.__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('rbc_guard_v2',ROOT/'scripts/launch_rbc_ma_reference_v2.py')
a=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(a)


def test_memavailable_parser_uses_bytes_not_total_memory(tmp_path):
    f=tmp_path/'meminfo';f.write_text('MemTotal: 99000000 kB\nMemAvailable: 7340032 kB\n')
    assert a.mem_available(f)==7*1024**3
    f.write_text('MemAvailable: bad kB\n')
    with pytest.raises(ValueError):a.mem_available(f)


def test_owned_rss_sums_distinct_process_resident_pages_and_tolerates_exit(tmp_path):
    for pid,pages in [(11,7),(12,9)]:
        p=tmp_path/str(pid);p.mkdir();(p/'statm').write_text('9999 '+str(pages)+' 0 0 0 0 0\n')
    assert a.aggregate_rss([11,12,11,13],proc=tmp_path,page_size=4096)==16*4096


def test_negative_rss_is_not_silently_accepted(tmp_path):
    p=tmp_path/'11';p.mkdir();(p/'statm').write_text('100 -1 0\n')
    with pytest.raises(ValueError):a.aggregate_rss([11],proc=tmp_path,page_size=4096)
