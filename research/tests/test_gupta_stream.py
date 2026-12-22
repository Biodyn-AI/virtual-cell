from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from stream_gupta_libraries import pipe_pairs


class StreamedTransportTests(unittest.TestCase):
    def test_consumer_can_read_first_mate_before_opening_second_file(self):
        # kallisto primes one reader before it opens the other. A serial FIFO open would block.
        pairs=2000
        raw=b"".join(f"@R.{i}/{m}\nACGT\n+\nIIII\n".encode() for i in range(1,pairs+1) for m in (1,2))
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            program=("import sys; a=open(sys.argv[1],'rb'); head=a.read(4096); "
                     "b=open(sys.argv[2],'rb'); from concurrent.futures import ThreadPoolExecutor; "
                     "pool=ThreadPoolExecutor(2); first=pool.submit(a.read); right=b.read(); left=head+first.result(); "
                     "assert left.count(b'@R.')==right.count(b'@R.')==2000")
            self.assertEqual(pipe_pairs(BytesIO(raw),"R",folder,[sys.executable,"-c",program]),pairs)

    def test_failed_consumer_releases_the_writers(self):
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaises(RuntimeError):
                pipe_pairs(BytesIO(b""),"R",Path(name),[sys.executable,"-c","raise SystemExit(4)"])


class KallistoTransportTests(unittest.TestCase):
    def test_binary_produces_same_abundance_from_pipes_and_compressed_files(self):
        import gzip
        import json
        import os
        import random
        import subprocess
        from quantify_gupta_full_libraries import checksum, split_pairs

        binary = os.environ.get("GUPTA_TEST_KALLISTO")
        if not binary:
            self.skipTest("Run with GUPTA_TEST_KALLISTO to exercise the pinned scientific binary")
        rng = random.Random(42)
        with tempfile.TemporaryDirectory(dir=os.environ.get("GUPTA_TEST_SCRATCH")) as name:
            folder=Path(name)
            ref={g:"".join(rng.choice("ACGT") for _ in range(900)) for g in ("a","b")}
            (folder/"r.fa").write_text("".join(">"+g+"\n"+s+"\n" for g,s in ref.items()))
            subprocess.run([binary,"index","-i",folder/"r.idx",folder/"r.fa"],check=True,
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,cwd=folder)
            raw=BytesIO()
            pairs=60_000
            for i in range(1,pairs+1):
                seq=ref["b" if i%3 else "a"]
                pos=rng.randrange(600)
                forward=seq[pos:pos+70]
                reverse=seq[pos+120:pos+190].translate(str.maketrans("ACGT","TGCA"))[::-1]
                for mate,read in ((1,reverse),(2,forward)):
                    raw.write(f"@R.{i}/{mate}\n{read}\n+\n".encode()+b"I"*70+b"\n")
            raw.seek(0)
            mates=[folder/"left.fq.gz",folder/"right.fq.gz"]
            with gzip.open(mates[0],"wb") as left,gzip.open(mates[1],"wb") as right:
                split_pairs(raw,(left,right),"R")
            args=[binary,"quant","-i",folder/"r.idx","--rf-stranded","--plaintext","-t","2"]
            subprocess.run([*args,"-o",folder/"baseline",*mates],check=True,
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            raw.seek(0)
            self.assertEqual(pipe_pairs(raw,"R",folder,[*args,"-o",folder/"stream"]),pairs)
            for label in ("baseline","stream"):
                qc=json.loads((folder/label/"run_info.json").read_text())
                self.assertEqual(qc["n_pseudoaligned"],pairs)
            self.assertEqual(checksum(folder/"baseline/abundance.tsv"),checksum(folder/"stream/abundance.tsv"))


class TransportComparisonTests(unittest.TestCase):
    def test_rejects_mapping_loss_even_if_reported_gene_amounts_agree(self):
        from stream_gupta_libraries import equivalent_transport
        left={"sra_sha256":"a","index_sha256":"b","paired_spots":4,"abundance_sha256":"x",
              "run_info":{"n_processed":4,"n_pseudoaligned":3,"n_unique":2}}
        right={**left,"run_info":{**left["run_info"],"n_pseudoaligned":2}}
        self.assertFalse(equivalent_transport(left,right))
        self.assertTrue(equivalent_transport(left,left))
