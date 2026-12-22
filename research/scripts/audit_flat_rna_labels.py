"""Assess effective-turnover conclusions after omitting each developmental biological label."""
import argparse
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

from fit_flat_rna_precursor import EARLY, checked, effective_turnover
from native_rna_coverage import write
from vhcell.erk_rna_response import transcription_map


def paired_omissions(precursor,mature,native):
    if set(precursor)!=set(mature) or set(precursor)!={'A','B','C'}:
        raise ValueError('Expected matched reductions for each of three source labels')
    fits = {label:effective_turnover(EARLY,precursor[label],mature[label],native) for label in sorted(precursor)}
    passed = [label for label,fit in fits.items() if fit['eligible']]
    return dict(eligible_omissions=passed,eligible_across_all_omissions=len(passed)==len(fits),omissions=fits)


def run(args):
    fit = checked(args.fit,args.fit_sha)
    precursor = checked(args.precursor,fit['precursor_sha256'])
    mature = checked(args.mature,args.mature_sha)
    if sha256(args.parent.read_bytes()).hexdigest()!=fit['parent_sha256'] or mature['minutes']!=EARLY:
        raise ValueError('Unexpected native parent or developmental time grid')
    mapping = transcription_map(ET.parse(args.parent),fit['rate_multipliers'])
    reports = {g:paired_omissions(precursor['genes'][g]['leave_one_label_out'],
                                  mature['genes'][g]['leave_one_label_out'],mapping[g][2]*60)
               for g in fit['rate_multipliers']}
    return dict(series='GSE24391',status='post-fit sensitivity; fixed primary and secondary models',
                primary_fit_sha256=args.fit_sha,mature_sha256=args.mature_sha,precursor_sha256=fit['precursor_sha256'],
                genes=reports)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit',type=Path,required=True)
    p.add_argument('--fit-sha',required=True)
    p.add_argument('--precursor',type=Path,required=True)
    p.add_argument('--mature',type=Path,required=True)
    p.add_argument('--mature-sha',required=True)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    write(args.output,run(args))
