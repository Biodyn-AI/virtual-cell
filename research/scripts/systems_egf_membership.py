"""Study 848. One streaming process per series. Never decode assay fields."""
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
import sys
from urllib.request import build_opener, HTTPRedirectHandler, Request
import zlib


BASE = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses")
EARLIER = BASE / "2026-12-19-systems-egf-eligibility"
ROOT = BASE / "2026-12-19-systems-egf-membership"
EARLIER_SEAL = "24c532e916b3ed846d3cc9aaa6b12959a4c54327e10a61658e29155b6d785b20"
EARLIER_ISSUE = "a72b94b229b8ee68a4e7d4fa7f07df28ad29e90d5bfe5a47ba80e54e46a9049f"
PLAN = "b17873a5e47178b21e46c65bf1277d650aeaee2d19dafa6b6fce3393a82b5876"
URLS = {
    "Cleveland": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE73nnn/GSE73914/matrix/GSE73914_series_matrix.txt.gz",
    "Maryland": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE32nnn/GSE32975/matrix/GSE32975_series_matrix.txt.gz",
}


class Blocked(ValueError):
    """Only fixed local error descriptions can reach logs."""


def require(ok, reason):
    if not ok:
        raise Blocked(reason)


def unquote(token):
    return token[1:-1] if token.startswith(b'"') and token.endswith(b'"') else token


class Boundary:
    def __init__(self, spec, keys):
        self.spec, self.keys = spec, keys
        self.phase = "metadata"
        self.series_seen = False
        self.samples, self.header, self.probes = [], [], []
        self.seen = set()
        self.token, self.tokens = bytearray(), []
        self.tabs = 0
        self.discard = False

    def feed(self, window):
        # Once the first tab of an assay row is reached, the branch below
        # only recognizes delimiters. It never buffers even a single value.
        for byte in window:
            if byte != 9 and byte != 10:
                if not self.discard:
                    require(len(self.token) < 256, "Technical field too long")
                    self.token.append(byte)
                continue
            if not self.discard:
                token = bytes(self.token)
                self.token.clear()
                if byte == 10:
                    token = token.removesuffix(b"\r")
                if not self.tabs and byte == 9:
                    if self.phase == "body":
                        self.discard = True
                        require(unquote(token) in self.keys, "Outside platform")
                    elif self.phase == "metadata":
                        require(token.startswith((b"!Sample_", b"!Series_", b"!Platform_")), "Metadata prefix")
                        self.discard = token not in (b"!Series_geo_accession", b"!Sample_geo_accession")
                    else:
                        require(self.phase == "header" and unquote(token) == b"ID_REF", "Missing header")
                self.tokens.append(token)
            if byte == 9:
                self.tabs += 1
                require(self.discard or self.tabs <= len(self.spec["ids"]), "Extra technical fields")
            else:
                self.end_line()
                self.tabs, self.discard = 0, False
                self.tokens.clear()

    def end_line(self):
        first = self.tokens[0]
        if self.phase == "metadata":
            if first == b"!Series_geo_accession":
                require(not self.series_seen and self.tabs == 1 and
                        unquote(self.tokens[1]) == self.spec["series"].encode(), "Series accession")
                self.series_seen = True
            elif first == b"!Sample_geo_accession":
                samples = [unquote(t) for t in self.tokens[1:]]
                require(not self.samples and sorted(samples) == sorted(s.encode() for s in self.spec["ids"]),
                        "Sample accessions")
                self.samples = samples
            elif first == b"!series_matrix_table_begin":
                require(self.series_seen and self.samples and not self.tabs, "Incomplete metadata")
                self.phase = "header"
            else:
                require(first == b"" or first.startswith((b"!Sample_", b"!Series_", b"!Platform_")),
                        "Unexpected metadata line")
        elif self.phase == "header":
            require(unquote(first) == b"ID_REF" and [unquote(t) for t in self.tokens[1:]] == self.samples,
                    "Sample order or header")
            self.header = list(self.tokens)
            self.phase = "body"
        elif self.phase == "body":
            if first == b"!series_matrix_table_end" and not self.tabs:
                require(len(self.probes) == self.spec["rows"], "Declared row count")
                self.phase = "done"
                return
            require(self.tabs == len(self.samples) and self.discard, "Row width")
            key = unquote(first)
            require(key not in self.seen and len(self.probes) < self.spec["rows"], "Duplicate or extra ID")
            self.seen.add(key)
            self.probes.append(first)
        else:
            require(not self.tabs and not first, "Trailing content")

    def finish(self):
        if self.token or self.tabs:
            self.feed(b"\n")
        require(self.phase == "done", "Missing end marker")
        # Only technical keys already checked against fixed dictionaries reach this point.
        return dict(samples=[s.decode("ascii") for s in self.samples], header=b"\t".join(self.header).decode("ascii"),
                    probe_tokens=[p.decode("ascii") for p in self.probes])


def scan(response, url, spec, keys, chunk=8192):
    headers = response.headers
    lengths = headers.get_all("Content-Length", [])
    require(response.url == url and response.status == 200 and not headers.get_all("Location")
            and not headers.get_all("Content-Range") and headers.get_all("Content-Encoding", ["identity"]) == ["identity"]
            and len(lengths) == 1 and re.fullmatch(r"[1-9][0-9]{0,7}", lengths[0])
            and int(lengths[0]) <= 32 * 1024 ** 2 and len(headers.get_all("Last-Modified", [])) <= 1
            and len(headers.get_all("ETag", [])) <= 1, "Transport headers")
    reader = Boundary(spec, keys)
    checksum, decoder = sha256(), zlib.decompressobj(31)
    expected, received, expanded = int(lengths[0]), 0, 0
    try:
        while packet := response.read(chunk):
            received += len(packet)
            require(received <= expected, "Extra compressed data")
            checksum.update(packet)
            while packet:
                window = decoder.decompress(packet, chunk)
                require(not decoder.unused_data, "Trailing archive content")
                expanded += len(window)
                require(expanded <= 128 * 1024 ** 2, "Decompression limit")
                reader.feed(window)
                packet = decoder.unconsumed_tail
    except zlib.error:
        raise Blocked("Invalid gzip") from None
    require(received == expected and decoder.eof, "Incomplete compressed file")
    return dict(**reader.finish(), source=dict(url=url, size=received, sha256=checksum.hexdigest(),
                                              modified=headers.get("Last-Modified"), etag=headers.get("ETag")))


def intersection(common, maps, observed):
    require(maps.keys() == observed.keys() and len(maps) == 2, "Site mismatch")
    missing = []
    for site, probes in maps.items():
        require(set(probes.values()) == common, "Incomplete common mapping")
        missing.extend((i, site, key) for key, i in probes.items() if key not in observed[site])
    return common - {i for i, _, _ in missing}, sorted(missing)


def summary(axis, labels):
    known = {str(i) for i in range(1, 23)} | {"X", "Y", "MT"}
    seen = {labels[i] for i in axis} & known
    return dict(genes=len(axis), chromosomes=sorted(seen), eligible=len(axis) >= 10000 and len(seen) >= 20)


def verify(path, pin, reason):
    require(path.is_file() and not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == pin, reason)


def verify_manifest(manifest, pin):
    verify(manifest, pin, "Manifest digest")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Manifest route")
        verify(manifest.parent / name, expected, "Manifest member")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def registration(lock):
    verify_manifest(ROOT / "frozen.sha256", lock)
    verify(Path(__file__), digest(ROOT / "registration" / Path(__file__).name), "Reader stamp")
    verify(Path("docs/repeat_systems_egf_membership_plan.md"), PLAN, "Plan")
    verify_manifest(EARLIER / "SHA256SUMS", EARLIER_SEAL)
    verify(EARLIER / "issued/issued.json", EARLIER_ISSUE, "Study 846")
    prior = json.loads((EARLIER / "issued/issued.json").read_text())
    for name, pin in prior["pins"].items():
        verify(EARLIER / "issued" / name, pin, "Probe map")
    verify(BASE / "2026-12-18-systems-atlas/issued/metadata.npz", prior["references"]["metadata.npz"], "Atlas")
    verify(BASE / "2026-12-18-systems-cell/sources/hgnc_complete_set.txt",
           prior["references"]["hgnc_complete_set.txt"], "HGNC")
    return prior["sites"]


def platform_keys(spec):
    keys = set()
    with gzip.open(EARLIER / "metadata" / (spec["platform"] + ".annot.gz"), "rb") as stream:
        for line in stream:
            if line.strip() == b"!platform_table_begin":
                break
        require(next(stream).startswith(b"ID\t"), "Annotation header")
        for line in stream:
            if line.strip() == b"!platform_table_end":
                break
            keys.add(line.partition(b"\t")[0])
    require(len(keys) == spec["total_platform_ids"], "Platform ID count")
    return keys


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise Blocked("Redirection")


def save_site(folder, site, recording, spec, lock):
    tokens = recording["probe_tokens"]
    ids = folder / (site + ".ids")
    with ids.open("x", encoding="ascii") as stream:
        for token in tokens:
            print(token, file=stream)
    samples = recording["samples"]
    selected = {row["gsm"]: 1 + samples.index(row["gsm"]) for row in spec["included"]}
    return dict(study=848, site=site, lock=lock, prior=EARLIER_ISSUE, plan=PLAN,
                samples=samples, header=recording["header"], selected_columns=selected,
                matrix_keys=len(tokens), absent_platform_keys=spec["total_platform_ids"] - len(tokens),
                source=recording["source"], ids=digest(ids))


def acquire(site, spec, lock):
    folder, url = ROOT / "issued", URLS[site]
    require(not (folder / (site + ".ids")).exists() and not (folder / (site + ".json")).exists(), "Already issued")
    require(url.endswith("/" + spec["matrix"]), "Series filename")
    rows = {r["rows_declared"] for r in spec["included"]}
    require(len(rows) == 1, "Conflicting declarations")
    keys = platform_keys(spec)
    request = Request(url, headers={"Accept-Encoding": "identity"})
    with build_opener(NoRedirect()).open(request, timeout=120) as response:
        recording = scan(response, url, dict(spec, rows=rows.pop()), keys)
    return save_site(folder, site, recording, spec, lock)


def recover(folder, site, report, lock):
    require(report["site"] == site and report["lock"] == lock and report["plan"] == PLAN and
            report["prior"] == EARLIER_ISSUE and report["study"] == 848, "Mixed receipt")
    ids = folder / (site + ".ids")
    verify(ids, report["ids"], "Key digest")
    keys = {unquote(key).decode("ascii") for key in ids.read_bytes().splitlines()}
    require(len(keys) == report["matrix_keys"], "Key count")
    return keys


def designated(rows):
    probes = {}
    for row in rows:
        if row["common"] == "1":
            require(row["probe"] not in probes, "Duplicate assignment")
            probes[row["probe"]] = int(row["atlas_index"])
    return probes


def read_catalog(name):
    with (EARLIER / "issued" / name).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def align(lock, pins):
    folder = ROOT / "issued"
    reports, observed, maps = {}, {}, {}
    for site, pin in zip(URLS, pins, strict=True):
        receipt = folder / (site + ".json")
        verify(receipt, pin, "Site digest")
        reports[site] = json.loads(receipt.read_text())
        observed[site] = recover(folder, site, reports[site], lock)
        maps[site] = designated(read_catalog(site + ".tsv"))
    genes = read_catalog("common.tsv")
    labels = {int(r["atlas_index"]): r["chromosome"] for r in genes}
    retained, missing = intersection(set(labels), maps, observed)
    standard = retained & {int(r["atlas_index"]) for r in genes if r["also_standard"] == "1"}
    with (folder / "missing.tsv").open("x") as stream:
        print("atlas_index", "site", "absent_probe", sep="\t", file=stream)
        for row in missing:
            print(*row, sep="\t", file=stream)
    with (folder / "common.tsv").open("x") as stream:
        print(*genes[0], sep="\t", file=stream)
        for row in genes:
            if int(row["atlas_index"]) in retained:
                print(*row.values(), sep="\t", file=stream)
    n_probes = {}
    for site, probes in maps.items():
        with (folder / (site + ".tsv")).open("x") as stream:
            print("probe", "atlas_index", sep="\t", file=stream)
            for key, i in probes.items():
                if i in retained:
                    print(key, i, sep="\t", file=stream)
        n_probes[site] = sum(i in retained for i in probes.values())
    return dict(study=848, plan=PLAN, code=digest(Path(__file__)), prior=EARLIER_ISSUE, lock=lock, sites=reports,
                receipts=dict(zip(URLS, pins)), measurements_authorized=False, probes=n_probes,
                starting_genes=len(labels), excluded_genes=len(labels) - len(retained),
                missing_by_site=Counter(site for _, site, _ in missing), axis=summary(retained, labels),
                standard=summary(standard, labels),
                pins={p.name: digest(p) for p in sorted(folder.glob("*.tsv"))})


def main(operation, lock, *pins):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    sites = registration(lock)
    if operation in URLS:
        require(not pins, "Unexpected input")
        report = acquire(operation, sites[operation], lock)
    elif operation == "issued":
        require(len(pins) == 2, "Need both receipts")
        report = align(lock, pins)
    else:
        raise Blocked("Unknown operation")
    output = ROOT / "issued" / (operation + ".json")
    with output.open("x") as stream:
        print(json.dumps(report, indent=2), file=stream)
    print("Saved", operation, digest(output))


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Blocked as error:
        sys.exit("Stopped: " + str(error))
    except Exception as error:
        # Never expose bytes, errors from a remote host or a traceback.
        sys.exit("Stopped: " + type(error).__name__)
