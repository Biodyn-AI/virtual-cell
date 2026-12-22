"""Count technical file matches without retaining sample labels or ion intensities."""
from collections import Counter, defaultdict
from pathlib import PurePosixPath
import re


def summarize(rows, listing):
    # This archive's listing has one whitespace-delimited path at the end of each line.
    names = defaultdict(set)
    for line in listing.splitlines():
        if not line.strip():
            continue
        path = PurePosixPath(line.split()[-1])
        extension = path.suffix.lower()
        if extension not in ('.raw','.mzml'):
            continue
        if path.stem in names[extension]:
            raise ValueError('Ambiguous archive basename')
        names[extension].add(path.stem)
    paired = names['.raw'] & names['.mzml']
    counts = defaultdict(Counter)
    matches = people_rows = people_matches = 0
    observed = set()
    for row in rows:
        path = PurePosixPath(row['raw_data'])
        if path.suffix.lower()!='.raw' or path.stem in observed:
            raise ValueError('Expected a unique source file in each row')
        observed.add(path.stem)
        matched = path.stem in paired
        matches += matched
        fields = re.fullmatch(r'Factor:(in vivo|WIT [0-9]+mins) \| Sample source:(human|mouse) (kidney|ccRCC)',
                              row['factors'])
        if fields is None:
            raise ValueError('Unrecognized source or collection time')
        time,species,tissue = fields.groups()
        if species=='human':
            counts[time][tissue] += 1
            people_rows += 1
            people_matches += matched
    return dict(rows=len(rows),raw=len(names['.raw']),mzml=len(names['.mzml']),paired_files=len(paired),
                both=matches,human=people_rows,human_both=people_matches,
                human_counts={k:dict(v) for k,v in counts.items()})
