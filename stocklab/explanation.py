"""Structural number firewall: the LLM can select/order approved prose only.
It cannot return free text or numbers. A deterministic renderer substitutes
ONLY tokens from the already validated plan. Unknown/duplicate choices fail
closed. This deliberately restricts stylistic freedom to make the rule testable.
"""
import json
import re
from .llm import strict_json


def explanation_prompt(plan):
    # Every numeric display string originates in finished plan fields, never in
    # provider output. Financial values stay exact; no model-side arithmetic.
    facts={'cash_initial':plan['cash_initial'],'cash_final':plan['cash_final'],
           'fee_total':plan['fee_total'],'trade_count':str(len(plan['orders']))}
    options={
      'summary_direct':'The plan contains {{trade_count}} trades and starts with ${{cash_initial}} in cash.',
      'summary_alt':'Starting cash is ${{cash_initial}}, and the completed plan contains {{trade_count}} trades.',
      'fees_direct':'The total trading fee is ${{fee_total}}.',
      'fees_alt':'Trading costs total ${{fee_total}}.',
      'cash_direct':'Cash remaining after the trades is ${{cash_final}}.',
      'cash_alt':'The resulting portfolio leaves ${{cash_final}} unspent.',
    }
    required=[{'summary_direct','summary_alt'},{'fees_direct','fees_alt'},{'cash_direct','cash_alt'}]
    # Each actual trade has a pair of approved phrasings; quantities and ticker
    # strings are inserted later, so even numeric tickers cannot be invented.
    for i,order in enumerate(plan['orders']):
        key='trade_'+letters(i)
        for field in ('ticker','shares','price','fee'):
            facts[key+'_'+field]=str(order[field])
        verb='Sell' if order['side']=='SELL' else 'Buy'
        options[key+'_direct']=f'{verb} {{{{{key}_shares}}}} shares of {{{{{key}_ticker}}}} at ${{{{{key}_price}}}} per share, with a fee of ${{{{{key}_fee}}}}.'
        options[key+'_alt']=f'The {order["side"].lower()} order for {{{{{key}_ticker}}}} is {{{{{key}_shares}}}} shares at ${{{{{key}_price}}}} each; its fee is ${{{{{key}_fee}}}}.'
        required.append({key+'_direct',key+'_alt'})
    system=('Write a clear paragraph explaining this FINISHED plan by selecting approved sentence IDs. '
            'Return exactly {"sentences": [IDs]}. Choose exactly one ID from each required group. '
            'Order summary first, trade groups in their supplied order, then fees and cash. '
            'Do not generate numbers, calculations, new facts, free text, or new sentences. '
            'The application substitutes all placeholders from verified facts after validation.')
    payload={'finished_plan':plan,'verified_facts':facts,'approved_sentences':options,
             'required_groups':[sorted(group) for group in required]}
    return system,json.dumps(payload,indent=2),facts,options,required


def letters(n):
    result=''
    while True:
        n,r=divmod(n,26); result=chr(97+r)+result
        if not n: return result
        n-=1


def render_response(raw,facts,options,groups):
    obj=strict_json(raw)
    if not isinstance(obj,dict) or set(obj)!={'sentences'} or not isinstance(obj['sentences'],list):
        raise ValueError('Expected only sentence IDs.')
    ids=obj['sentences']
    if not all(isinstance(x,str) for x in ids) or len(ids)!=len(groups) or len(set(ids))!=len(ids):
        raise ValueError('Invalid sentence selections.')
    if any(x not in options for x in ids) or any(sum(x in g for x in ids)!=1 for g in groups):
        raise ValueError('Unknown or missing approved sentence.')
    # Protect execution order even if the model reorders the returned array.
    sequence=[groups[0]]+groups[3:]+[groups[1],groups[2]]
    ordered=[next(x for x in ids if x in g) for g in sequence]
    text=' '.join(options[x] for x in ordered)
    return re.sub(r'\{\{([a-z_]+)\}\}',lambda m:facts[m[1]],text)


def explain_plan(plan,enabled,provider):
    if not enabled:
        return {'text':'Explanation skipped: LLM is off.','system':'','prompt':'','warning':'','status':'off'}
    system,prompt,facts,options,groups=explanation_prompt(plan)
    try:
        text=render_response(provider.complete(system,prompt),facts,options,groups)
        return {'text':text,'system':system,'prompt':prompt,'warning':'','status':'llm_constrained_prose'}
    except Exception as exc:
        return {'text':'Explanation unavailable; review the verified trade plan.', 'system':system,'prompt':prompt,
                'warning':f'Explanation skipped after API/validation failure ({type(exc).__name__}).','status':'fallback'}
