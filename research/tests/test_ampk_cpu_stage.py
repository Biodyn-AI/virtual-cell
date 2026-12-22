"""Synthetic data-only wheel checks; no candidate dependency is imported."""
import base64
import csv
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from stage_ampk_cpu_runtime import verify_record, validate_wheel_layout, require_protocol, DURABLE_STAGE_BYTES


class WheelIntegrity(unittest.TestCase):
    def test_durable_allowance_is_root_approved_128_kib(self):
        self.assertEqual(DURABLE_STAGE_BYTES,128*1024)

    def test_exact_schema_status_action_and_hash_are_required(self):
        plan={'schema':'ampk_cpu_data_only_stage_v1','status':'FROZEN_ROOT_REVIEWED',
              'action':'acquire_unpack_inventory_only'}
        require_protocol(plan,'abc','abc')
        for key,value in [('schema','stale_v0'),('status','DRAFT_ROOT_REVIEW_REQUIRED'),
                          ('action','import_packages')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                require_protocol({**plan,key:value},'abc','abc')
        with self.assertRaises(ValueError): require_protocol(plan,'changed','abc')

    def fixture(self, root):
        bodies = {'toy/__init__.py': b'x=1\n', 'toy-1.dist-info/LICENSE': b'MIT\n'}
        rows = []
        for name, body in bodies.items():
            file = root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(body)
            rows.append([name, 'sha256='+base64.urlsafe_b64encode(hashlib.sha256(body).digest()).rstrip(b'=').decode(), str(len(body))])
        record = 'toy-1.dist-info/RECORD'
        text = io.StringIO()
        csv.writer(text, lineterminator='\n').writerows(rows+[[record, '', '']])
        (root/record).write_text(text.getvalue())
        return bodies, record

    def test_every_file_and_record_self_are_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bodies, _ = self.fixture(root)
            proof = verify_record(root)
            self.assertEqual(proof['hashed_files'], len(bodies))
            self.assertEqual(len(proof['record_sha256']), 64)

    def test_tampered_missing_and_extra_files_fail(self):
        for mutation in ['tamper', 'missing', 'extra']:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.fixture(root)
                if mutation == 'tamper':
                    (root/'toy/__init__.py').write_bytes(b'x=2\n')
                elif mutation == 'missing':
                    (root/'toy/__init__.py').unlink()
                else:
                    (root/'extra').write_bytes(b'')
                with self.assertRaises(ValueError):
                    verify_record(root)

    def test_duplicate_blank_hash_escaping_and_bad_size_fail(self):
        for mutation in ['duplicate', 'blank', 'escape', 'size']:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                _, record = self.fixture(root)
                rows = list(csv.reader((root/record).read_text().splitlines()))
                if mutation == 'duplicate': rows.append(rows[0])
                elif mutation == 'blank': rows[0][1] = ''
                elif mutation == 'escape': rows[0][0] = '../outside'
                else: rows[0][2] = '0'
                text=io.StringIO();csv.writer(text).writerows(rows)
                (root/record).write_text(text.getvalue())
                with self.assertRaises(ValueError): verify_record(root)

    def test_startup_install_links_and_collisions_are_rejected_preextract(self):
        for name in ['startup.pth','toy-1.data/scripts/start','../outside']:
            with self.subTest(name=name):
                stream=io.BytesIO()
                with zipfile.ZipFile(stream,'w') as archive: archive.writestr(name,b'')
                with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as archive:
                    with self.assertRaises(ValueError): validate_wheel_layout(archive.infolist(),set())
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w') as archive: archive.writestr('existing',b'')
        with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as archive:
            with self.assertRaises(ValueError): validate_wheel_layout(archive.infolist(),{'existing'})

    def test_notice_paths_are_data_not_imports(self):
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w') as archive: archive.writestr('toy-1.dist-info/LICENSE',b'MIT')
        with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as archive:
            names=validate_wheel_layout(archive.infolist(),set())
            self.assertEqual(names,{'toy-1.dist-info/LICENSE'})

    def test_link_special_encrypted_and_repeated_entries_fail(self):
        for field, value in [('external_attr',0o120777<<16),
                             ('external_attr',0o010600<<16),('flag_bits',1)]:
            entry=zipfile.ZipInfo('safe')
            setattr(entry,field,value)
            with self.subTest(field=field,value=value), self.assertRaises(ValueError):
                validate_wheel_layout([entry],set())
        entry=zipfile.ZipInfo('safe')
        with self.assertRaises(ValueError): validate_wheel_layout([entry,entry],set())


if __name__ == '__main__': unittest.main()
