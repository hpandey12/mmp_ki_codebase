from typing import List, Dict, Any, Optional, Sequence, Union
import dataclasses

@dataclasses.dataclass
class ExperimentDecodingArguments(object):
    experiment_name: str = None
    xlsx_path: str = None
    num_instructions_to_generate: int = None
    num_prompt_instructions: int = 4
    num_machine_generated_prompts: int = 2
    request_batch_size: int = 3
    request_batch_response: int = 5
    num_cpus: int = 8
    model: str = 'gpt-4o-mini'
    temperature: float = 0.7
    top_p: float = 1
    n: int = 1 # the number of chat completion choices to generate for each input message
    max_completion_tokens: int = 4096  # hard-code to maximize the length. the requests will be automatically adjusted

@dataclasses.dataclass
class OpenAIDecodingArguments(object):
    model: str = 'gpt-4o-mini'
    max_completion_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 1.0
    n: int = 1 # the number of chat completion choices to generate for each input message
    stream: bool = False
    stop: Optional[Sequence[str]] = None
    logprobs: Optional[int] = None

@dataclasses.dataclass
class OpenSourceDecodingArguments(object):
    model: str = 'gpt2'
    max_new_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 1.0
    n: int = 1 # the number of chat completion choices to generate for each input message
    do_sample: bool = True
    
outputs = pipeline(prompt, max_new_tokens=256, do_sample=True, temperature=0.7, top_k=50, top_p=0.95)
print(outputs[0]["generated_text"])