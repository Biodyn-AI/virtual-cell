"""A read-only archive byte window retaining original absolute file offsets.

ZIP64 end records can refer to absolute positions. Rebasing an HTTP suffix to
offset zero can therefore fail even when the complete directory is present.
Missing bytes raise an error; they are never represented by invented padding.
This class performs no network request or archive member extraction.
"""

import io
from numbers import Integral


class ArchiveWindow(io.RawIOBase):
    def __init__(self, payload, *, offset, total_size):
        super().__init__()
        if (not isinstance(payload, (bytes, bytearray))
                or any(isinstance(value, bool) or not isinstance(value, Integral)
                       for value in [offset, total_size])
                or offset < 0 or total_size < offset + len(payload)):
            raise ValueError('A byte window within an explicit integer file size is required')
        self._payload = bytes(payload)
        self._offset = int(offset)
        self._total_size = int(total_size)
        self._position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        self._checkClosed()
        return self._position

    def seek(self, offset, whence=0):
        self._checkClosed()
        if isinstance(offset, bool) or not isinstance(offset, Integral) or whence not in (0, 1, 2):
            raise ValueError('Integer seek offset and standard origin are required')
        position = (0, self._position, self._total_size)[whence] + int(offset)
        if position < 0:
            raise ValueError('Cannot seek to a negative absolute position')
        self._position = position
        return position

    def read(self, size=-1):
        self._checkClosed()
        if size is None:
            size = -1
        if isinstance(size, bool) or not isinstance(size, Integral):
            raise ValueError('Integer read size is required')
        if size == 0 or self._position >= self._total_size:
            return b''
        end = self._total_size if size < 0 else min(self._total_size, self._position + int(size))
        if self._position < self._offset or end > self._offset + len(self._payload):
            raise ValueError('Requested bytes are outside the retained archive window')
        content = self._payload[self._position-self._offset:end-self._offset]
        self._position = end
        return content
