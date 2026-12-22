"""Small, exact-rational CLI adapter for isolated synthetic LP verification.

This is not a humanME/qMINOS adapter. It handles bounded-size MAX problems,
preserves supplied binary64 numbers exactly, and independently certifies only
optimal results. The CLI does not export infeasibility or unbounded-ray proofs.
"""

from fractions import Fraction
import hashlib
import json
import math
from numbers import Integral
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess


TOOL_RECEIPT_SHA256 = '1fcf52ef10c55c0b57907345b16cd1007393be2d3866203632edfca063dcc2ee'


def _fraction(value):
    if isinstance(value, bool):
        raise ValueError('Boolean coefficients are not supported')
    if isinstance(value, Fraction):
        exact = value
    elif isinstance(value, Integral):
        exact = Fraction(int(value))
    elif isinstance(value, float) and math.isfinite(value):
        exact = Fraction(*value.as_integer_ratio())
    else:
        raise ValueError('Use finite binary64 floats, integers or explicit Fractions')
    if abs(exact) > 10**100 or max(exact.numerator.bit_length(),exact.denominator.bit_length()) > 4096:
        raise ValueError('Coefficient outside the declared small-adapter numeric domain')
    return exact


def canonical_program(matrix, rhs, objective, bounds, senses):
    """Canonical MAX(c*x), row senses L/E/G, with explicit variable bounds."""
    rows = tuple(tuple(_fraction(x) for x in row) for row in matrix)
    target = tuple(_fraction(x) for x in rhs)
    costs = tuple(_fraction(x) for x in objective)
    limits = tuple(tuple(None if x is None else _fraction(x) for x in pair) for pair in bounds)
    senses = tuple(senses)
    if (not 1 <= len(rows) <= 100 or not 1 <= len(costs) <= 100
            or any(len(row) != len(costs) for row in rows)
            or len(target) != len(rows) or len(senses) != len(rows)
            or len(limits) != len(costs) or any(len(pair) != 2 for pair in limits)
            or any(s not in ['L','E','G'] for s in senses)
            or any(lo is not None and hi is not None and lo > hi for lo,hi in limits)):
        raise ValueError('Complete small LP dimensions, senses and ordered bounds required')
    return {'matrix':rows,'rhs':target,'objective':costs,'bounds':limits,'senses':senses}


def format_lp(problem):
    """Write rational tokens, never rounded MPS/decimal representations."""
    problem = canonical_program(problem['matrix'],problem['rhs'],problem['objective'],
                                problem['bounds'],problem['senses'])
    def expression(coefficients):
        return ' '.join(('-' if value < 0 else '+')+' '+str(abs(value))+' x'+str(i)
                        for i,value in enumerate(coefficients))
    lines = ['Maximize',' obj: '+expression(problem['objective']),'Subject To']
    for i,(row,rhs,sense) in enumerate(zip(problem['matrix'],problem['rhs'],problem['senses'])):
        lines.append(' r'+str(i)+': '+expression(row)+' '+{'L':'<=','E':'=','G':'>='}[sense]+' '+str(rhs))
    lines.append('Bounds')
    for i,(lower,upper) in enumerate(problem['bounds']):
        name = 'x'+str(i)
        if lower is None and upper is None:
            lines.append(' '+name+' free')
        elif lower is None:
            lines.append(' -inf <= '+name+' <= '+str(upper))
        elif upper is None:
            lines.append(' '+str(lower)+' <= '+name)
        else:
            lines.append(' '+str(lower)+' <= '+name+' <= '+str(upper))
    return '\n'.join(lines+['End',''])


def parse_solution(text, columns, rows):
    """Parse the pinned esolver/QSexact_print_sol sparse rational format."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] not in ['status = OPTIMAL','status = INFEASIBLE','status = UNBOUNDED']:
        raise ValueError('Unknown, missing or unsupported solver status')
    status = lines[0].split()[-1].lower()
    if status != 'optimal':
        if len(lines) != 1:
            raise ValueError('Contradictory or unexpected non-optimal solution payload')
        return {'status':status,'primal':None,'certified_optimal':False}
    if len(lines) < 7 or lines[1] != 'status OPTIMAL':
        raise ValueError('Missing independent native optimal-status header')
    headers = ['VARS:','REDUCED COST:','PI:','SLACK:']
    sections = {name:{} for name in headers}
    section, next_header, objective = None, 0, None
    for line in lines[2:]:
        if line.startswith('Value = '):
            if objective is not None or section is not None:
                raise ValueError('Duplicate or misplaced objective')
            try:
                objective = _fraction(Fraction(line[8:]))
            except (ValueError, ZeroDivisionError) as error:
                raise ValueError('Invalid rational objective') from error
        elif line in headers:
            if next_header >= len(headers) or line != headers[next_header]:
                raise ValueError('Missing, repeated or out-of-order solution section')
            section, next_header = line, next_header+1
        else:
            match = re.fullmatch(r'([xr][0-9]+) = (\S+)',line)
            if section is None or match is None:
                raise ValueError('Unexpected native solution record')
            name, value = match.groups()
            index = int(name[1:])
            prefix, count = ('x',columns) if section in headers[:2] else ('r',rows)
            if name != prefix+str(index) or index >= count or name in sections[section]:
                raise ValueError('Unknown or duplicate solution coordinate')
            try:
                sections[section][name] = _fraction(Fraction(value))
            except (ValueError, ZeroDivisionError) as error:
                raise ValueError('Invalid exact rational solution coordinate') from error
    if objective is None or next_header != len(headers):
        raise ValueError('Incomplete optimal payload')
    def vector(section, prefix, count):
        # The pinned source intentionally omits exact zeros from each section.
        return tuple(sections[section].get(prefix+str(i),Fraction(0)) for i in range(count))
    return {'status':status,'primal':vector('VARS:','x',columns),
            'reduced_cost':vector('REDUCED COST:','x',columns),
            'prices':vector('PI:','r',rows),'reported_slack':vector('SLACK:','r',rows),
            'objective':objective,'certified_optimal':False}


def certify_optimal(problem, solution):
    """Exact primal feasibility plus a matching weak-dual upper bound for MAX."""
    problem = canonical_program(problem['matrix'],problem['rhs'],problem['objective'],
                                problem['bounds'],problem['senses'])
    if solution['status'] != 'optimal':
        raise ValueError('Only optimal payloads expose a certificate')
    primal, prices = [tuple(_fraction(x) for x in solution[name]) for name in ['primal','prices']]
    if len(primal) != len(problem['objective']) or len(prices) != len(problem['rhs']):
        raise ValueError('Certificate dimensions mismatch')
    for value,(lower,upper) in zip(primal,problem['bounds']):
        if (lower is not None and value < lower) or (upper is not None and value > upper):
            raise ValueError('Exact primal bound violation')
    for row,rhs,sense,price in zip(problem['matrix'],problem['rhs'],problem['senses'],prices):
        lhs = sum(a*x for a,x in zip(row,primal))
        if ((sense == 'L' and (lhs > rhs or price < 0))
                or (sense == 'G' and (lhs < rhs or price > 0))
                or (sense == 'E' and lhs != rhs)):
            raise ValueError('Exact row feasibility or dual-sign failure')
    residual = tuple(c-sum(row[j]*y for row,y in zip(problem['matrix'],prices))
                     for j,c in enumerate(problem['objective']))
    if residual != tuple(_fraction(x) for x in solution['reduced_cost']):
        raise ValueError('Reduced costs do not equal exact c-A.T*y')
    upper_bound = sum(b*y for b,y in zip(problem['rhs'],prices))
    for value,(lower,upper) in zip(residual,problem['bounds']):
        if value:
            selected = upper if value > 0 else lower
            if selected is None:
                raise ValueError('No finite dual upper bound in an unbounded variable direction')
            upper_bound += value*selected
    objective = sum(c*x for c,x in zip(problem['objective'],primal))
    if objective != _fraction(solution['objective']) or upper_bound != objective:
        raise ValueError('Exact objective or primal-dual gap failure')
    return {'certified_optimal':True,'primal_objective':objective,
            'dual_upper_bound':upper_bound,'exact_gap':Fraction(0)}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _authenticate_tool(tool):
    receipt = tool/'installation_receipt.json'
    if _digest(receipt) != TOOL_RECEIPT_SHA256:
        raise ValueError('Reviewed isolated tool receipt changed')
    record = json.loads(receipt.read_text())
    if any(_digest(tool/name) != checksum for name,checksum in record['file_SHA256'].items()):
        raise ValueError('An authenticated tool file changed')


def solve_exact(problem, tool_directory, output_directory):
    """Run the pinned CLI on a small fresh directory and retain all evidence."""
    problem = canonical_program(problem['matrix'],problem['rhs'],problem['objective'],
                                problem['bounds'],problem['senses'])
    tool, output = Path(tool_directory).resolve(), Path(output_directory).resolve()
    _authenticate_tool(tool)
    lp_text = format_lp(problem)
    operator_text = json.dumps(problem,default=str,indent=2)+'\n'
    if len(lp_text.encode())+len(operator_text.encode()) > 16384:
        raise ValueError('Serialized microfixture exceeds16KiB')
    project = Path(__file__).resolve().parents[2]
    projected = sum(p.stat().st_size for p in project.rglob('*') if p.is_file())+131072
    if projected+4*1024**2 >= 1024**3 or shutil.disk_usage(project).free-131072 <= 1024**3:
        raise RuntimeError('Microfixture/reservation/free-disk budget failed')
    output.mkdir(parents=True,exist_ok=False)
    (output/'problem.lp').write_text(lp_text)
    (output/'operator.json').write_text(operator_text)
    environment = dict(os.environ,LD_LIBRARY_PATH=str(tool/'usr/lib/x86_64-linux-gnu'),LC_ALL='C')
    def limits():
        resource.setrlimit(resource.RLIMIT_FSIZE,(32768,32768))
        resource.setrlimit(resource.RLIMIT_CPU,(5,5))
    with (output/'stdout.log').open('w') as stdout, (output/'stderr.log').open('w') as stderr:
        run = subprocess.run([str(tool/'usr/bin/esolver'),'-L','-O','solution.sol','problem.lp'],
            cwd=output,env=environment,stdout=stdout,stderr=stderr,timeout=10,preexec_fn=limits)
    _authenticate_tool(tool)
    (output/'exit.json').write_text(json.dumps({'returncode':run.returncode})+'\n')
    if run.returncode != 0:
        raise RuntimeError('Native exact solver failed; retained stdout/stderr are authoritative')
    parsed = parse_solution((output/'solution.sol').read_text(),len(problem['objective']),len(problem['rhs']))
    parsed['certificate'] = certify_optimal(problem,parsed) if parsed['status'] == 'optimal' else None
    parsed['certified_optimal'] = parsed['certificate'] is not None
    record = {'status':parsed['status'],'certificate':parsed['certificate'],
              'independent_infeasibility_or_ray_certificate':False,
              'tool_receipt_SHA256':TOOL_RECEIPT_SHA256,'adapter_SHA256':_digest(Path(__file__)),
              'file_SHA256':{p.name:_digest(p) for p in output.iterdir() if p.is_file()}}
    (output/'adapter_receipt.json').write_text(json.dumps(record,default=str,indent=2)+'\n')
    return parsed
