"""Source acquisition fixtures; downloaded code is never imported."""
import hashlib
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from acquire_ficos_notice_helpers import verify,NoRedirect,check_limits


class SourceControls(unittest.TestCase):
    def test_exact_bytes_and_two_hashes(self):
        b=b'notice';row={'bytes':len(b),'claimed_content_sha256':hashlib.sha256(b).hexdigest(),
            'git_blob_sha1':hashlib.sha1(b'blob 6\0'+b).hexdigest()}
        verify(b,row)
        for altered in [b'NOTICE',b'notice!']:
            with self.assertRaises(ValueError):verify(altered,row)

    def test_redirect_is_closed_not_followed(self):
        class Response:
            closed=False
            def close(self):self.closed=True
        response=Response()
        with self.assertRaises(ValueError):NoRedirect().http_error_302(None,response,302,'redirect',{})
        self.assertTrue(response.closed)

    def test_phase_and_shared_prefix_caps(self):
        check_limits(1000,1000,1000,2*1024**3,7*1024**3)
        for args in [(2*1024**2,1000,1000,2*1024**3,7*1024**3),
            (1000,1000,1024**3,2*1024**3,7*1024**3),
            (1000,1000,1000,1024**3,7*1024**3),(1000,1000,1000,2*1024**3,5*1024**3)]:
            with self.assertRaises(ValueError):check_limits(*args)


if __name__=='__main__':unittest.main()
