"""Count all original prefilter TrackMate detections for the Chapel Hill control in acquisition order."""

import argparse
import json
import sys
import urllib.request
import xml.etree.ElementTree as ET


def frames(stream, requested):
    encountered = set()
    active = None
    identifiers = set()
    for event, item in ET.iterparse(stream, events=("start", "end")):
        if item.tag == "SpotsInFrame" and event == "start":
            active = int(item.attrib["frame"])
            if active > max(requested):
                break
            identifiers.clear()
        elif item.tag == "Spot" and event == "end" and active in requested:
            identifier = item.attrib["ID"]
            if identifier in identifiers:
                raise ValueError("Duplicated original Spot ID")
            identifiers.add(identifier)
            item.clear()
        elif item.tag == "SpotsInFrame" and event == "end":
            if active in requested:
                encountered.add(active)
                yield active, len(identifiers)
            active = None
            item.clear()
            if encountered == requested:
                return
        elif event == "end":
            item.clear()
    if encountered != requested:
        raise ValueError("Missing complete original TrackMate frame")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("url")
    cli.add_argument("phase", choices=("early", "released"))
    opts = cli.parse_args()
    clocks = range(25) if opts.phase == "early" else [36]
    with urllib.request.urlopen(
        opts.url + "?source_review=" + opts.phase, timeout=120
    ) as raw:
        for index, count in frames(raw, {6 * h for h in clocks}):
            print(
                json.dumps({"hour": index // 6, "original_detections": count}),
                flush=True,
            )
            print("verified source-clock", index // 6, file=sys.stderr, flush=True)
