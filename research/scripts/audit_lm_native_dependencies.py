"""Read Ubuntu package metadata only; never acquire or install payloads.

This is a dependency-plan checker, not an apt transaction simulator. Recommends
and Suggests are excluded; all selected Depends and Pre-Depends are followed.
Existing installed packages/providers are preferred, including alternatives.
Unresolved virtual names or version conflicts remain explicit blockers.
"""
import argparse
import html
import json
import re
import subprocess


def control(text):
    records, row, previous = [], {}, None
    for line in text.splitlines()+['']:
        if not line:
            if row: records.append(row)
            row, previous = {}, None
        elif line[0].isspace():
            if previous is None: raise ValueError('Continuation without field')
            row[previous] += ' '+line.strip()
        else:
            key, separator, value = line.partition(':')
            if not separator or key in row: raise ValueError('Invalid or duplicate control field')
            row[key] = value.strip(); previous = key
    return records


def dependencies(text):
    groups = []
    for group in text.split(',') if text else []:
        alternatives = []
        for term in group.split('|'):
            match = re.fullmatch(r'\s*([a-z0-9][a-z0-9+.-]*)(?::(?:any|native|amd64))?(?:\s*\((<<|<=|=|>=|>>)\s+([^()]+)\))?\s*', term)
            if match is None: raise ValueError('Unsupported binary dependency syntax: '+term)
            alternatives.append((match[1], match[2] or '', (match[3] or '').strip()))
        groups.append(alternatives)
    return groups


def compare_versions(actual, relation, required):
    if not relation: return True
    completed = subprocess.run(['dpkg', '--compare-versions', actual, relation, required], check=False)
    if completed.returncode not in {0, 1}: raise ValueError('dpkg comparison failed')
    return completed.returncode == 0


def installed_match(term, installed, compare):
    name, relation, version = term
    if name in installed and (not relation or compare(installed[name]['Version'], relation, version)):
        return name, installed[name]['Version'], None
    for package, row in installed.items():
        for group in dependencies(row.get('Provides', '')):
            for provided, provided_relation, provided_version in group:
                if provided == name and (not relation or provided_relation == '=' and compare(provided_version, relation, version)):
                    return package, row['Version'], name
    return None


def closure(roots, installed, candidate, compare):
    report = {'private_packages': {}, 'installed_packages': {}, 'edges': [], 'unresolved': []}
    queue = [(name, 'private') for name in roots]
    while queue:
        name, location = queue.pop(0)
        target = report['installed_packages' if location == 'installed' else 'private_packages']
        if name in target: continue
        row = installed[name] if location == 'installed' else candidate(name)
        if row is None:
            report['unresolved'].append({'parent': None, 'dependency': name}); continue
        target[name] = row
        for field in ['Pre-Depends', 'Depends']:
            for alternatives in dependencies(row.get(field, '')):
                chosen = None
                for term in alternatives:
                    matched = installed_match(term, installed, compare)
                    if matched:
                        chosen = matched[0], 'installed', matched[2]; break
                if chosen is None:
                    for dependency, relation, version in alternatives:
                        possible = candidate(dependency)
                        if possible is not None and (not relation or compare(possible['Version'], relation, version)):
                            chosen = dependency, 'private', None; break
                if chosen is None:
                    report['unresolved'].append({'parent': name, 'field': field, 'alternatives': alternatives}); continue
                package, where, provided_name = chosen
                report['edges'].append({'parent': name, 'field': field, 'alternatives': alternatives,
                    'selected_package': package, 'location': where, 'provided_name': provided_name})
                queue.append((package, where))
    return report


def encode_report(report):
    encoded = (json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n').encode()
    if len(encoded) > 48*1024: raise ValueError('Compact metadata limit exceeded before write')
    return encoded


def plain_html(text):
    return ' '.join(html.unescape(re.sub('<[^>]+>', ' ', text)).split())


def publisher_detail(text):
    heading = re.search(r'<h1>Package: ([^<]+?) \(([^)]+)\)', text)
    copyright_links = re.findall(r'href="(https://changelogs.ubuntu.com/[^\"]+/copyright)"', text)
    if heading is None or len(set(copyright_links)) != 1:
        raise ValueError('Exact official package heading/copyright reference required')
    clauses = []
    for section in re.findall(r'<ul class="uldep">(.*?)</ul>', text, re.S):
        for definition in re.findall(r'<dt>(.*?)</dt>', section, re.S):
            term = plain_html(definition)
            if term.startswith('dep:'):
                parsed = dependencies(term[4:].strip())
                if len(parsed) != 1: raise ValueError('One dependency per publisher definition expected')
                clauses.append(parsed[0])
            elif term.startswith('or '):
                if not clauses: raise ValueError('Alternative without dependency')
                parsed = dependencies(term[3:])
                if len(parsed) != 1: raise ValueError('One alternative per publisher definition expected')
                clauses[-1].extend(parsed[0])
            else: raise ValueError('Unknown publisher dependency marker')
    return {'package': html.unescape(heading[1]), 'version': html.unescape(heading[2]),
            'dependencies': clauses, 'copyright_url': html.unescape(copyright_links[0])}


def publisher_download(text, filename):
    plain = plain_html(text)
    size = re.search(r'Exact Size ([0-9,]+) Byte', plain)
    digest = re.search(r'SHA256 checksum ([0-9a-f]{64})(?![0-9a-f])', plain)
    if filename not in html.unescape(text) or size is None or digest is None:
        raise ValueError('Exact official filename, size and SHA256 required')
    return int(size[1].replace(',', '')), digest[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    command = ['dpkg-query', '-W', '-f=Package: ${Package}\nVersion: ${Version}\nArchitecture: ${Architecture}\nStatus: ${db:Status-Abbrev}\nProvides: ${Provides}\nDepends: ${Depends}\nPre-Depends: ${Pre-Depends}\n\n']
    installed = {r['Package']: r for r in control(subprocess.check_output(command, text=True)) if r.get('Status') == 'ii'}
    cached = {}
    def candidate(name):
        if name not in cached:
            completed = subprocess.run(['apt-cache', 'show', '--no-all-versions', name], capture_output=True, text=True, check=False)
            rows = control(completed.stdout)
            matches = [r for r in rows if r.get('Package') == name and r.get('Architecture') in {'amd64', 'all'}]
            if len(matches) > 1: raise ValueError('Multiple apt candidates: '+name)
            cached[name] = matches[0] if matches else None
        return cached[name]
    report = closure(['libhdf5-dev', 'libprotobuf-dev', 'protobuf-compiler', 'swig'], installed, candidate, compare_versions)
    # Keep declared fields, rather than package descriptions/changelogs. Actual
    # payload expansion, ELF loading and relocatability are not established.
    keep = {'Package', 'Version', 'Architecture', 'Source', 'Depends', 'Pre-Depends', 'Provides',
            'Installed-Size', 'Filename', 'Size', 'SHA256', 'Status'}
    for key in ['private_packages', 'installed_packages']:
        report[key] = {name: {k:v for k,v in row.items() if k in keep and v} for name,row in report[key].items()}
    # Full original Depends/Pre-Depends remain in package rows; avoid storing
    # their same clauses again on every resolved graph edge.
    report['edge_columns'] = ['parent', 'field', 'selected_package', 'location', 'provided_name']
    report['edges'] = [[edge[key] for key in report['edge_columns']] for edge in report['edges']]
    report['package_payloads_acquired'] = 0
    report['package_installs_or_builds'] = 0
    with open(args.output, 'xb') as stream: stream.write(encode_report(report))
    print(json.dumps({'private_count': len(report['private_packages']), 'installed_count': len(report['installed_packages']),
        'unresolved_count': len(report['unresolved']), 'output': args.output}))


if __name__ == '__main__': main()
