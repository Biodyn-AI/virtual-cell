"""Expose explicit GenBank processing labels; never infer a tail from letters."""
import re


def processing_features(text):
    if 'FEATURES' not in text or '\nORIGIN' not in text:
        raise ValueError('Complete GenBank feature section required')
    section=text.split('FEATURES',1)[1].split('\nORIGIN',1)[0]
    blocks=[];current=None
    for line in section.splitlines():
        match=re.match(r'^     (\S+)\s+(.+)$',line)
        if match:
            current={'type':match[1],'location':match[2].strip(),'text':[]};blocks.append(current)
        elif current is not None:current['text'].append(line)
    result=[]
    for block in blocks:
        qualifier=re.findall(r'/regulatory_class="([^"]+)"','\n'.join(block['text']))
        if block['type']=='polyA_site':result.append({key:block[key] for key in ['type','location']})
        elif block['type']=='regulatory' and qualifier==['polyA_signal_sequence']:
            result.append({'type':block['type'],'location':block['location'],'regulatory_class':qualifier[0]})
    return result
