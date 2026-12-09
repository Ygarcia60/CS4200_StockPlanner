"""The ONLY network/API boundary. All callers pass words or a finished plan.
Provider: any OpenAI-compatible /chat/completions endpoint with JSON mode.
No dependency on an LLM SDK, no hard-coded key, no calls when disabled.
"""
from dataclasses import dataclass
import json
import os
import urllib.request
from urllib.parse import urlparse


class LLMError(Exception): pass


def strict_json(raw):
    if not isinstance(raw,str) or len(raw)>64000: raise ValueError('Invalid response size/type.')
    def pairs(items):
        result={}
        for key,value in items:
            if key in result: raise ValueError('Duplicate JSON key.')
            result[key]=value
        return result
    def constant(value): raise ValueError('Nonstandard JSON numeric constant.')
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=constant)


@dataclass
class LLMSettings:
    base_url:str=''
    model:str=''
    api_key:str=''
    timeout:float=15.0

    @classmethod
    def from_env(cls):
        return cls(os.getenv('LLM_BASE_URL','https://api.openai.com/v1'),
                   os.getenv('LLM_MODEL',''),os.getenv('LLM_API_KEY',''))


class JSONProvider:
    """Implement complete(system: str, prompt: str)->str to swap providers."""
    def __init__(self,settings): self.settings=settings

    def complete(self,system,prompt):
        s=self.settings
        u=urlparse(s.base_url)
        if u.username or u.password or u.query or u.fragment: raise LLMError('Use a base URL without credentials/query parameters.')
        if u.scheme!='https' and not (u.scheme=='http' and u.hostname in ('localhost','127.0.0.1','::1')):
            raise LLMError('LLM endpoint must use HTTPS (local endpoints may use HTTP).')
        if not s.model: raise LLMError('LLM_MODEL is not configured.')
        if not s.api_key and u.hostname not in ('localhost','127.0.0.1','::1'):
            raise LLMError('LLM_API_KEY is not configured.')
        payload={'model':s.model,'messages':[{'role':'system','content':system},{'role':'user','content':prompt}],
                 'response_format':{'type':'json_object'},'temperature':0,'max_tokens':1200}
        headers={'Content-Type':'application/json'}
        if s.api_key: headers['Authorization']='Bearer '+s.api_key
        request=urllib.request.Request(s.base_url.rstrip('/')+'/chat/completions',
              data=json.dumps(payload).encode(),headers=headers,method='POST')
        try:
            with urllib.request.urlopen(request,timeout=s.timeout) as response:
                body=response.read(131073)
            if len(body)>131072: raise LLMError('LLM response exceeded the size limit.')
            content=json.loads(body)['choices'][0]['message']['content']
            if not isinstance(content,str): raise LLMError('LLM returned no text JSON.')
            return content
        except LLMError: raise
        except Exception as exc:
            # Do not expose provider error bodies, headers, URLs, or keys.
            raise LLMError(f'LLM request failed ({type(exc).__name__}); no provider content used.') from None
